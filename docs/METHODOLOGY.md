# Methodology

This benchmark measures **hybrid recall** — retrieving the right memories by fusing vector
similarity, full-text relevance, and graph proximity into one ranked result — and reports
both its **quality** (recall vs an exact oracle) and its **cost** (latency, throughput,
build time, memory, disk). It is deliberately simple and fully reproducible.

## The task

A *workload* is a synthetic agentic-memory knowledge graph:

- **Entities** — typed nodes (Person / Concept / Event / Org), each with a label, a short
  text summary, and an embedding.
- **Edges** — typed directed relations between entities (the graph structure). ~70% are
  intra-cluster, ~30% cross-cluster, giving navigable community structure.
- **Chunks** — the recall corpus: short "memory" documents, each with text, an embedding,
  and links to ≥1 entity (provenance).
- **Queries** — each is `(text, embedding, seed_entity)`.

A single **recall query** asks for the top-`k` chunks under **Reciprocal Rank Fusion (RRF)**
of three component rankings:

1. **vector** — cosine kNN of the query embedding against chunk embeddings,
2. **full-text** — BM25 of the query terms against chunk text,
3. **graph** — chunks within `graph_hops` of `seed_entity`, ranked by minimum hop distance.

Each component is truncated to `pool_n` candidates before fusion (the same depth engines
are asked to fetch). RRF uses `score(d) = Σ 1/(rrf_k + rank_i(d))`, `rrf_k = 60`.

## Why synthetic, and why it's realistic

Embeddings are **text-derived**: an item's vector is the (L2-normalized) sum of a fixed
per-word random vector over its tokens plus a per-cluster bias. Because real embeddings are
a function of text, this reproduces the regime hybrid recall is built for —

- **vector and full-text are correlated** (they agree on lexically-related chunks), while
- **graph proximity is correlated-but-distinct** (it surfaces memories the content signals
  miss).

No single signal dominates, so fusion changes the answer — and an engine *missing* a signal
loses real recall. A synthetic vocabulary of pseudo-words (no English morphology) keeps
tokenization/stemming near-no-ops, so recall differences reflect **index fidelity**, not
tokenizer disagreements. Everything is seeded, so the same inputs are produced on every
machine. A `--real-embeddings` mode (sentence-transformers) is available for sensitivity
checks; the headline numbers use synthetic embeddings for reproducibility.

## Ground truth and recall

The oracle is pure NumPy/Python (`hybrid_recall/workload/groundtruth.py`):

- exact full-scan cosine kNN (no ANN approximation),
- exact Okapi BM25 (`k1 = 1.5`, `b = 0.75`),
- exact k-hop BFS proximity,

fused with the **same** canonical RRF the engines use. `recall@k = |engine_topk ∩
truth_topk| / k`. Recall is measured against this oracle, never against another engine.

**Full-text ties.** In the synthetic corpus every chunk has the same number of tokens and
a term almost never repeats within a chunk, so a BM25 score depends only on which query
terms match and many chunks share a score (about one in five of an exact top 100 sits on
the cut-off score at the `small` scale). Any chunk tied at a cut-off is a correct answer.
The oracle lists ties in document order, which happens to be SQLite's rowid order, so
scoring against that list alone cost every other engine about four points of recall for
its tie order. Each engine is therefore scored against the exact ranking **with ties in
its own order**: chunks are ordered by exact BM25 score, and among equal scores the ones
the engine returned come first. An engine still loses recall for returning a lower-scored
chunk in place of a higher-scored one. The fused truth is built from that ranking, and the
report also gives fused recall against the oracle's fixed tie order (`recall_at_k_strict`
in the results file), the only figure reported before December 2026. Graph ties are not
affected: every adapter sorts by (hop, chunk id), as the oracle does.

**Vector index parameters.** Approximate indexes are compared at matching build widths.
mnestic's HNSW index is built with `m: 16, ef_construction: 128`, DuckDB's VSS defaults.
Results before December 2026 built mnestic at 64, which lowered its vector recall at the
`medium` scale; `MNESTIC_EF_CONSTRUCTION=64` reproduces them. Each adapter's parameters
are printed in the report's per-signal table.

**Full-text corpus totals.** BM25 needs the corpus's document count and average length.
Without persisted totals, mnestic recomputes them by scanning every posting whenever a
search overlaps a write to the same index, so its full-text latency under concurrent
writes grows with the corpus. MindGraph turns persisted totals on in production, and the
adapter does the same when the installed wheel offers `enable_persisted_fts_stats()`
(the per-signal table shows `fts_persisted_totals`). `MNESTIC_FTS_PERSISTED=0` runs
without them.

## Fair fusion

Every engine that fuses in application code uses the **identical** `rrf_fuse()` function, so
recall reflects each engine's *retrieval fidelity* (ANN recall, BM25 scoring, graph
traversal) — not differences in fusion math. Engines fetch `pool_n` candidates per signal
they support; an engine that lacks a signal (e.g. LanceDB has no graph) contributes no
ranking for it and loses the recall that signal would have provided. That is the point, and
it is recorded via the capability matrix (`graph`, `fusion_locus`, `engines_needed`).

`native_hybrid` is reported separately, with its actual signal count and recall
against the shared oracle. The current Mnestic adapter includes vector, FTS and
a graph leg in one call. Other adapters may supply only two signals. The May 31
results already scored native recall; the earlier wording here saying otherwise
was stale. Native and decomposed paths can have different candidate/tie semantics,
so latency must always be read alongside recall. The 0.19 paired protocol is in
[0.19-CAMPAIGN.md](0.19-CAMPAIGN.md).

## What is measured

recall@k · latency p50/p95/p99 · QPS (single-thread; concurrent where the client is
thread-safe) · index build time · ingest rows/s · peak RSS (build + query) · on-disk size ·
fusion locus (native vs app-side) · round-trips per fused query · graph-assisted flag.

## Architecture axes (where integration matters)

Raw recall/latency is a drag race specialized single-purpose engines tend to win. But an
agentic memory is written *continuously*, queried immediately, and must keep all three
signals consistent. So we also measure the axes a vector-only or multi-system stack
struggles with:

- **Read-your-writes / freshness.** After the base build, we hold out a set of new memories
  (each a chunk + embedding linked to an existing entity, with a probe query equal to its
  own text and embedding, seeded at that entity). For each, the adapter `upsert`s the memory
  the way an agent would at runtime, then *immediately* issues the probe. We record the
  fraction found **per signal** (vector / full-text / graph) and in the **fused** top-k. A
  signal whose index is a build-time snapshot (rather than maintained on write) cannot find
  the new memory — and the missing signal can drag it out of the fused result entirely.
- **Filtered vector search.** Agent memory queries are often type-restricted ("the nearest
  *decisions*"). Every chunk has a kind derived from its id (`chunk_kind`: one in 50 is
  `article`, about 2%), so the workload files and base ground truth are unchanged. For the
  first 200 queries, each engine returns the top-k `article` chunks nearest the query
  vector, by every strategy it offers (`filter_strategies`): post-filtering a global ANN
  prefix, a search-time filter at several `ef`, a partial index over the kind, an exact
  scan, SQL `WHERE`, LanceDB pre/post-filter. Recall is against an exact NumPy top-k over
  the `article` chunks only. A post-filter fails when the global prefix holds few matches;
  a search-time filter that prunes the `ef`-wide pool cannot see past `ef`. The exact
  strategies of SQLite and mnestic both read the kind's rows through a secondary index on
  `kind`, created in `prepare_filtered`; DuckDB scans its `kind` column, and LanceDB filters
  with its own prefilter.
- **Incremental upsert latency** — the per-memory write + index-maintenance cost. Every
  transactional engine writes a memory (the chunk and its entity links) in **one
  transaction**, so each upsert pays for exactly one commit.
- **Durability tiers.** Write latency depends on whether a commit waits for `fsync`, so
  every engine is asked to run at one tier (`run --durability`, `BENCH_DURABILITY`;
  default `power`):
  - `power`: a committed write survives an OS crash or power loss. mnestic
    `set_durable_writes(True)`; SQLite `journal_mode=WAL, synchronous=FULL`; DuckDB fsyncs
    its WAL on every commit by design.
  - `process`: a committed write survives a process crash only. mnestic
    `set_durable_writes(False)` (RocksDB writes its WAL without fsync); SQLite
    `journal_mode=WAL, synchronous=NORMAL`. DuckDB has no setting to skip the fsync and
    stays at `power`.

  LanceDB has no durability setting and does not document whether a local write is
  fsynced; it runs at its default in both tiers. The report's *Durability as run* table
  records what each engine actually did. Results before December 2026 ran mnestic without
  fsync and SQLite in rollback-journal mode with `synchronous=FULL`.
- **Mixed reads and writes.** The phases above write and read in turn. Agent memory does
  both at once, and an engine that defers index work trades write latency for query
  latency or freshness, which only shows when they overlap. The last phase writes new
  memories at a fixed rate (`--mixed-rate`, default 20 per second, for `--mixed-seconds`,
  default 30) on one thread while a second thread runs fused queries back to back on its
  own connection. It reports the write rate achieved, write latency, query latency next to
  the same queries run alone, and read-your-writes, probed on the writing connection right
  after every tenth write. Each written memory is a near copy of a random corpus chunk: its
  text plus one unique token, its entity links, and its vector with a little noise, so the
  probe ranks it first in every signal that has indexed it. Recall is not scored in this
  phase, because the new memories change the exact answers.
- **Capability flags** — `transactional` (chunk + edges + indexes commit atomically),
  `time-travel` (query memory as-of a past point), `incremental index`, and
  `systems needed` (how many separate stores a real deployment of that engine requires for
  all three signals — 1 for the integrated engines, more for vector-only ones).

These reframe the comparison from "fastest single-signal lookup" to "can this be one
consistent, live agentic-memory substrate" — the question mnestic is actually built to win.

## Lifecycle axis (`hybrid-recall lifecycle`)

A store that answers warm reads well can still fail a long-lived agent. The lifecycle axis
([`hybrid_recall/lifecycle.py`](../hybrid_recall/lifecycle.py)) runs each engine through
four phases, **each in its own subprocess** so RSS is attributable to one engine and reopen
is a genuinely new process:

1. **Load**: ingest + build; vector recall@k vs the exact oracle on 200 queries.
2. **Churn**: re-embed 10% of memories into a different cluster's neighbourhood (the hard
   case for a graph index) and delete 5%, one write call each, timed. A rejected write is
   counted by its error code and the run continues; the oracle keeps the old state for it,
   and the harness checks that a rejected update did not lose its row. Then recall@k vs an
   exact oracle **recomputed over the post-churn corpus**, plus the stale-hit rate (queries
   whose top-k still contains a deleted memory).
3. **Reopen**: a fresh process opens the closed store; open time, first-query latency,
   steady latency, recall (must match post-churn), RSS, and whether deleted memories
   resurfaced. Process-cold, not OS-page-cache-cold.
4. **Crash**: a writer acknowledges single-memory writes, appending each id to an fsync'd
   file *after* the engine call returns, and is SIGKILLed at a random moment (the kill window
   starts at the first acknowledged write). A fresh process reopens the store and counts
   acknowledged writes that are missing. Repeated three times. This tests process-crash
   durability, not power loss. Both engines run fully synchronous commits here (mnestic's
   SQLite backend is `synchronous=FULL`; Relate's default durability mode is `full`).

RSS is reported as a delta over the worker's baseline before the engine opens.

## Labelled quality axis (`hybrid-recall quality`)

The synthetic workload measures *fidelity* to an exact oracle, not relevance. The quality
axis ([`hybrid_recall/quality.py`](../hybrid_recall/quality.py)) loads BEIR SciFact (5,183
abstracts, 300 test queries with human relevance judgments; the archive is pinned by
SHA-256), embeds it locally with fastembed `BAAI/bge-small-en-v1.5`, and runs every engine
through its own adapter: vector leg, BM25 leg, canonical app-side RRF, and native fusion
when offered. It reports nDCG@10 and Recall@100 against the qrels, alongside exact
references (NumPy cosine; the harness's textbook BM25 over the same tokens), so an engine's
approximation loss is separated from the retrieval method's ceiling.

## Reproduce it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[embedded,plots]"
# mnestic wheel: build from the mnestic repo's cozo-lib-python with maturin, e.g.
#   (cd ../mnestic/cozo-lib-python && maturin develop --release)

hybrid-recall gen  --scale small
hybrid-recall run  --scale small --engines mnestic,sqlite,duckdb,lancedb --report --plots
```

Scales (`configs/scales.yaml`): `tiny` (CI smoke), `small` (reference), `medium`, `large`.
Numbers are **hardware-specific**; the reference run's environment is recorded in
`RESULTS.md`. Re-run on your own hardware to compare.

**Published numbers come from the `reference-run` workflow** (Actions → reference-run →
Run workflow), not from a developer machine. It installs a pinned mnestic release from
PyPI next to the other embedded engines on a GitHub-hosted `ubuntu-24.04` runner, runs them
back to back in one job, and uploads the results, the rendered `RESULTS.md` and a
`runner.txt` with the CPU and package versions. A maintainer commits the artifact. Hosted
runners are shared VMs, so compare engines within one run rather than across runs.

### RocksDB backend + real embeddings (latency validation)

The reference run above uses the default SQLite-backed mnestic wheel and text-derived
synthetic embeddings (recall-valid by construction). To validate **latency on the backend
`mindgraph-rs` actually runs** (RocksDB) with realistic dense float32 vectors, build the
wheel with the RocksDB feature, generate a `--real-embeddings` workload, and select the
backend via `MNESTIC_BACKEND`:

```bash
pip install -e ".[real-embeddings]"
(cd ../mnestic/cozo-lib-python && maturin develop --release --features compact,storage-rocksdb)

hybrid-recall gen --scale small --real-embeddings
MNESTIC_BACKEND=rocksdb hybrid-recall run --scale small --engines mnestic,sqlite,duckdb,lancedb --report
```

A captured run is committed at `results/sample/small-rocksdb-real.json`. **Read its recall as
a caveat, not a result**: the workload text is synthetic vocabulary, so a real
sentence-transformer cannot embed it meaningfully and the vector signal collapses — see the
recall caveat in [COMPARISON.md](COMPARISON.md). The valid takeaway from that run is latency
and index-build cost on the production backend.

## Honest limitations

- **Synthetic data** approximates, but is not, a real corpus. The `--real-embeddings` mode
  and larger scales are provided to probe sensitivity.
- **Full-text scoring varies by engine.** The oracle uses textbook Okapi BM25; engines that
  implement standard BM25 (SQLite FTS5, DuckDB) align most closely. We make the lexical
  signal discriminative so that the *set* of relevant chunks is robust across reasonable
  BM25 implementations, but small ranking differences remain.
- **ANN vs exact.** sqlite-vec does an exact brute-force scan (perfect vector recall, linear
  cost); HNSW-based engines trade a little recall for speed. Both behaviors are visible in
  the results.
- We **maintain mnestic.** The methodology is open and the harness runs on your machine; if
  any engine is configured unfairly, please open a PR.
