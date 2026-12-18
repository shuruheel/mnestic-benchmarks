# Engine Comparison

How each engine expresses **hybrid recall** (vector + full-text + graph), what it does
natively, and where it can't. For live numbers on your hardware see
[RESULTS.md](RESULTS.md); for how those numbers are produced see
[METHODOLOGY.md](METHODOLOGY.md).

## Capability matrix

| Engine | Vector | Full-text | Graph traversal | Native vec+FTS fusion | Fusion locus | Systems for all 3 signals | Embedded | Status |
|---|---|---|---|---|---|---|---|---|
| **mnestic** | ✅ HNSW | ✅ | ✅ Datalog | ✅ `hybrid_search` | native | **1** | ✅ | active fork of CozoDB |
| SQLite (sqlite-vec + FTS5) | ✅ exact scan | ✅ BM25 | ⚠️ recursive CTE | ❌ | app-side | 1 | ✅ | active (sqlite-vec pre-1.0) |
| DuckDB (VSS + FTS) | ✅ HNSW¹ | ✅ BM25 | ⚠️ recursive CTE | ❌ | app-side | 1 | ✅ | active |
| Kuzu | ✅ HNSW | ✅ BM25 | ✅ Cypher | ❌ | app-side | 1 | ✅ | **archived Oct 2025** ² |
| LanceDB | ✅ | ✅ | ❌ | ✅ RRF reranker | native (vec+FTS) | 2 | ✅ | active |
| Relate | ✅ exact scan⁴ | ✅ | ✅ Cypher | ✅ `COMBINE … WRRF` (preview) | native (vec+FTS) | **1** | ✅ | experimental (Neo4j Labs) |
| Neo4j | ✅ index | ✅ Lucene | ✅ Cypher | ❌ | app-side | 1 | ❌ server | active (phase 2) |
| Qdrant | ✅ | ⚠️ sparse only³ | ❌ | ❌ | app-side | 3 | ❌ server | active (phase 2) |
| ArcadeDB | ✅ HNSW | ✅ Lucene | ✅ | ❌ | app-side | 1 | ❌ server | active (phase 2, scaffold) |

¹ DuckDB's HNSW index only persists with `SET hnsw_enable_experimental_persistence = true`,
which carries a documented risk of index corruption on unclean shutdown.
² See "Kuzu" below — its extension distribution is offline, so v0.10.0 cannot install its
vector/FTS extensions on a clean machine in 2026.
³ Qdrant offers full-text *filtering* and BM25 via sparse vectors, but no BM25 ranking out
of the box and no graph traversal; this pass wires its vector signal only.
⁴ Relate's vector index is scanned exactly at query time (no ANN graph), and the whole graph
is held in RAM; durability is a fsync'd WAL plus snapshots.

## The headline

Three signals, fused, is the task. Three things separate the field:

1. **Does the engine have a graph at all?** A pure vector store (LanceDB, Qdrant) cannot
   contribute the graph-proximity signal, and on this workload that signal is
   correlated-but-distinct from vector/full-text — so dropping it removes recall that the
   other two signals cannot recover. In the reference run this is the single largest effect
   (the graph-less engines land far below the engines that have all three). This is exactly
   why graph-augmented retrieval exists.

2. **How many systems, and how much glue?** mnestic and Relate serve all three signals
   from **one embedded store** *and* fuse vector+full-text in a **single call** (mnestic's
   `hybrid_search`, which can also fuse a graph leg; Relate's preview `COMBINE … USING
   WRRF`). SQLite, DuckDB, and Kuzu also keep all
   three in one process but fuse in application code (three queries + a Python RRF). LanceDB
   fuses vector+FTS natively but needs a *second* system for graph; Qdrant needs separate
   systems for full-text and graph.

3. **Can it absorb a memory and recall it immediately?** Agentic memory is written
   continuously, so *read-your-writes* matters as much as batch recall. The architecture-axes
   table in [RESULTS.md](RESULTS.md) measures it: mnestic, SQLite and LanceDB find a
   just-upserted memory on every signal they support, but **DuckDB's full-text index is a
   build-time snapshot** — a new memory is **unsearchable by keyword (FTS read-your-writes =
   0%)** until the index is rebuilt. How badly that hurts depends on the query: when vector
   and graph can carry it the fused result still lands the memory, but any keyword-led recall
   of recent memories silently misses. A drag race on a static corpus hides this entirely.

## Per-engine notes

### mnestic
A maintained fork of CozoDB (MPL-2.0), tuned as a substrate for agentic memory. One
embedded engine provides an HNSW vector index, an FTS index, and full Datalog graph
traversal, plus `hybrid_search` for single-call RRF over vector+FTS (and optionally a graph
leg). It comfortably beats the graph-less vector engines on fused recall. Relate is the other
engine here with all three signals and native fusion in one embedded store; see its note and
[HEAD-TO-HEAD.md](HEAD-TO-HEAD.md).

Where it stands, measured honestly against the exact oracle on `mnestic 0.21.0` (RocksDB backend, `ef_construction=128`, persisted BM25 corpus totals enabled, `durability=power`; full tables and run IDs in [RESULTS.md](RESULTS.md)):

1. **Recall across all three signals:** At 40,000 chunks (`small`, intact median run `50319404651`), decomposed fused recall@10 is **1.000** (`0.967` strict fixed-tie order) and single-call 3-signal native fusion recall@10 is **0.999**. At 400,000 chunks (`medium`, intact median run `50326651044`), decomposed fused recall@10 is **0.973** (`0.947` strict) and single-call 3-signal native fusion recall@10 is **0.963**, matching DuckDB (**0.966**) and far ahead of graph-less LanceDB (**0.314** at 400k, **0.505** at 40k).
2. **Query latency and scaling:** Single-call 3-signal `hybrid_search` runs in **8.37 ms p50** at 40k and **22.89 ms p50** at 400k; decomposed 3-query RRF runs in **9.74 ms p50** at 40k and **38.77 ms p50** at 400k (vs SQLite **28.96 ms** → **261.08 ms** as `sqlite-vec`'s brute-force scan scales linearly, and DuckDB **49.73 ms** → **114.03 ms**). For ~2% selective type-restricted vector search, a partial HNSW index answers in **2.27 ms p50** (`0.999` recall@10) at 40k and **4.58 ms p50** (`1.000` recall@10) at 400k.
3. **Concurrent writes and freshness:** Under 20 concurrent writes/s, persisted BM25 totals keep fused query p99 at **13.31 ms** (40k) and **57.07 ms** (400k) with **100%** fused, full-text, and graph read-your-writes (**100%** standalone approximate HNSW vector RYW at 40k; **98%**, 59/60 probes, at 400k), whereas DuckDB's snapshot FTS index has **0%** keyword read-your-writes and LanceDB's mixed query p99 rises to **131.86 ms** at 400k.
4. **Where mnestic loses:** Maintaining disk-resident HNSW layers and persisted BM25 postings synchronously inside one `power`-durable RocksDB `fsync` transaction makes single-row upsert slower (**5.31 ms p50** at 40k; **20.23 ms p50** at 400k) than SQLite (**0.52 / 0.84 ms**, no ANN index), LanceDB (**2.18 / 2.19 ms**, engine default without documented local fsync), and DuckDB (**3.59 / 4.02 ms**, no incremental FTS update). Standalone vector p50 (**4.00 / 16.77 ms**) also trails LanceDB (**2.18 / 3.72 ms**) and DuckDB (**3.09 / 5.66 ms**), and two-hop indexed SQL B-tree BFS lookups on SQLite (**1.71 / 2.82 ms**) beat Datalog (**3.01 / 3.81 ms**).

### SQLite (sqlite-vec + FTS5)
All three signals in a single file. **sqlite-vec does an exact brute-force KNN scan** — so
vector recall is perfect, but query latency grows linearly with the corpus (great at small
scale, less so at large). FTS5 implements textbook Okapi BM25. Graph is expressible only via
recursive CTEs. No native fusion. `sqlite-vec` is pre-1.0. Note: many CPython builds ship
without loadable-extension support, so the adapter uses `apsw`.

### DuckDB (VSS + FTS)
Analytical engine with an `vss` HNSW index and an `fts` BM25 index. Strong recall and
ingest. Caveat: **HNSW persistence is experimental** (`hnsw_enable_experimental_persistence`)
with a documented corruption risk on crash. Graph via recursive CTEs; app-side fusion.
Second caveat the freshness axis exposes: its **FTS index is a build-time snapshot** — a
newly-inserted memory is unsearchable by keyword until the index is rebuilt (read-your-writes
full-text = 0%). Vector and graph still find it, so fused recall of a fresh memory mostly
survives at this scale, but keyword-led recall of recent memories silently misses. Fine for
static corpora, a real problem for continuously-written agent memory.

### Kuzu
An embedded property-graph DB with Cypher, an HNSW vector index, and FTS — on paper an
excellent fit. **But Kuzu was archived in October 2025, and its extension host
(`extension.kuzudb.com`) is offline (NXDOMAIN as of 2026).** Vector and FTS ship as
runtime-downloaded extensions, so on a clean machine `INSTALL vector` / `INSTALL fts` fail
and Kuzu cannot do vector or full-text search at all. The benchmark records this as a
did-not-complete with that reason — a concrete illustration of the operational risk of
building on an archived database. The actively-maintained continuation is the **RyuGraph**
fork; wiring it in is future work.

### LanceDB
A fast embedded multimodal retrieval engine with native vector + full-text and a built-in
**RRF reranker** (single-call hybrid). It has **no graph traversal**, so it cannot
contribute the graph signal — its fused recall is capped well below the all-three engines,
and a real graph-augmented memory built on LanceDB needs a separate graph store. Its
vector/FTS latency is excellent.

### Relate
Neo4j Labs' embedded property-graph engine in Rust (`pip install relate-db`, Apache-2.0),
explicitly an *experimental* Labs project outside Neo4j's supported products. It serves all
three signals in one embedded store through Cypher: a vector index, a full-text index, and
native traversal, with Neo4j's `SEARCH` clause and a preview `COMBINE … USING WRRF` fusion.
Architecture shapes its numbers: the live graph is held in RAM (no paging or spill), and
both search indexes are evaluated by scanning their population at query time. Its vector leg
is therefore exact (it matches the oracle) and filtered vector search is complete, with
latency that grows linearly with the corpus. Its graph leg uses the same two-query Cypher
shape as the Kuzu adapter. The concurrent-QPS phase is skipped (`relate.threadsafety == 1`).
Measured against mnestic on retrieval, churn, reopen, crash durability and memory in
[HEAD-TO-HEAD.md](HEAD-TO-HEAD.md).

### Neo4j *(phase 2)*
Graph-native server with a 5.x vector index and a Lucene full-text index — all three signals
on one server, app-side fusion. Adapter implemented; run it via `docker/docker-compose.yml`
and `pip install -e ".[server]"`.

### Qdrant *(phase 2)*
A dedicated vector engine. No graph traversal; BM25 only via sparse vectors. We wire the
vector signal only and declare the rest unavailable — honestly reflecting that a Qdrant
agentic memory needs separate systems for full-text ranking and graph.

### ArcadeDB *(phase 2, scaffold)*
A multi-model server (graph + HNSW vector + Lucene FTS) over HTTP. Capabilities and
docker-compose are provided; the query methods are a scaffold left for phase 2 — we don't
ship adapter code we haven't run against a live server.

## Fairness statement

This benchmark is authored by the maintainers of mnestic. Every effort is made to configure
each engine the way a competent user would, to use the same fusion for all app-side engines,
and to score everything against an engine-independent exact oracle. The methodology is open
and the harness runs on your machine. **If you think an engine is configured unfairly, open
a PR** — that is the whole point of making it public and reproducible.
