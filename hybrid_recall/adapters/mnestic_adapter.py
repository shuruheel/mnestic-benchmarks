"""mnestic adapter — a maintained fork of CozoDB (relational-graph-vector + Datalog).

mnestic is the only engine here that natively serves all three signals *in one embedded
store*: HNSW vector search, FTS full-text, and Datalog graph traversal — plus a single
`hybrid_search` call that fuses vector+FTS with RRF inside the engine.

For the scored recall comparison we use the three component queries and the canonical RRF
(like every other engine, for fairness). `native_hybrid` additionally exercises the
single-call `hybrid_search` so its latency/ergonomics can be reported separately.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from ..workload.schema import Workload, WorkloadMeta, chunk_kind
from .base import (
    Adapter,
    BuildStats,
    Capabilities,
    IngestStats,
    QuerySpec,
    dir_size_bytes,
    durability_tier,
)

_BATCH = 2000


def _mnestic_version(module) -> str:
    """Installed distribution version; the extension module has no __version__."""
    try:
        from importlib.metadata import version  # noqa: PLC0415

        return version("mnestic")
    except Exception:  # noqa: BLE001
        return getattr(module, "__version__", "") or ""


class MnesticAdapter(Adapter):
    name = "mnestic"
    _ef_construction = 128  # overridden in setup() from MNESTIC_EF_CONSTRUCTION
    thread_safe = True  # CozoDbPy releases the GIL on run_script
    capabilities = Capabilities(
        vector=True,
        fts=True,
        graph=True,
        native_fusion=True,
        fusion_locus="native",
        engines_needed=1,
        embedded=True,
        transactional=True,
        time_travel=True,   # `@` validity / as-of queries
        incremental_index=True,  # per-row :put maintains HNSW + FTS live
        notes="Single embedded engine for vector + full-text + Datalog graph; "
        "hybrid_search() fuses vector+FTS in one call; time-travel via Validity.",
    )

    def setup(self, meta: WorkloadMeta, workdir: Path) -> None:
        import mnestic  # noqa: PLC0415

        self.meta = meta
        self.dim = meta.dim
        self._dir = workdir
        # Backend is selectable via MNESTIC_BACKEND (default: sqlite). The RocksDB backend is
        # the one mindgraph-rs actually runs on, so latency claims that gate the bridge-level
        # perf items (#4 batched index put, #7 HNSW multi_get) must be re-measured on it.
        # RocksDB wants a *directory* path; sqlite wants a *file*.
        backend = os.environ.get("MNESTIC_BACKEND", "sqlite").lower()
        if backend == "rocksdb":
            path = str(workdir / "store.rocksdb")
        else:
            path = str(workdir / "store.db")
        self._backend = backend
        # HNSW build width. 128 matches DuckDB's VSS default, the other HNSW engine here,
        # so the two indexes are built alike. Results before 2026-12 used 64, which cost
        # mnestic vector recall at larger scales (0.86-0.88 against 0.95 at 400k chunks);
        # MNESTIC_EF_CONSTRUCTION=64 reproduces them.
        self._ef_construction = int(os.environ.get("MNESTIC_EF_CONSTRUCTION", "128"))
        self.index_params = {
            "m": 16,
            "ef_construction": self._ef_construction,
            "ef_search": "max(64, pool_n)",
        }
        self._db = mnestic.CozoDbPy(backend, path, "{}")
        # Durability tier: fsync each committing transaction ("power") or not ("process").
        # On RocksDB the default is no fsync; on SQLite the default is synchronous=FULL.
        durable = durability_tier() == "power"
        self._db.set_durable_writes(durable)
        self.durability_setting = (
            f"set_durable_writes({durable}) on {backend}"
            + (": fsync on commit" if durable else ": WAL written, no fsync")
        )
        self.durability_survives = "power loss" if durable else "process crash"
        # Persisted BM25 corpus totals (opt-in; RocksDB only). Without them a full-text
        # search that overlaps a write rescans every posting to recompute the totals, so
        # its cost under concurrent writes grows with the corpus. MindGraph turns them on
        # in production. The binding exposes them from 0.21; older wheels run without.
        self._fts_persisted = "not available in this build"
        if os.environ.get("MNESTIC_FTS_PERSISTED", "1") != "0" and hasattr(
            self._db, "enable_persisted_fts_stats"
        ):
            self._fts_persisted = self._db.enable_persisted_fts_stats()
        elif os.environ.get("MNESTIC_FTS_PERSISTED", "1") == "0":
            self._fts_persisted = "off"
        self.index_params["fts_persisted_totals"] = (
            "on" if self._fts_persisted in ("reset", "trusted") else self._fts_persisted
        )
        try:
            base = _mnestic_version(mnestic)
        except Exception:  # noqa: BLE001
            base = ""
        self.version = f"{base}({backend})" if base else f"({backend})"
        self._run(
            f":create chunk {{ cid: String => text: String, emb: <F32; {self.dim}>, "
            f"kind: String default 'note' }}"
        )
        self._run(":create edge { src: String, dst: String }")
        self._run(":create mention { cid: String, eid: String }")

    def _run(self, q: str, params: dict | None = None, immutable: bool = False):
        return self._db.run_script(q, params or {}, immutable)

    def ingest(self, wl: Workload) -> IngestStats:
        t0 = time.perf_counter()
        rows = 0
        # chunks
        emb = wl.chunk_emb
        batch = []
        put = "?[cid,text,emb,kind] <- $r :put chunk {cid=>text,emb,kind}"
        for c in wl.chunks:
            batch.append([c.id, c.text, [float(x) for x in emb[c.vec_idx]], chunk_kind(c.id)])
            if len(batch) >= _BATCH:
                self._run(put, {"r": batch})
                rows += len(batch)
                batch = []
        if batch:
            self._run(put, {"r": batch})
            rows += len(batch)
        # edges
        self._put_pairs("?[src,dst] <- $r :put edge {src,dst}", [[e.src, e.dst] for e in wl.edges])
        rows += len(wl.edges)
        # mentions (chunk -> entity)
        mentions = [[c.id, eid] for c in wl.chunks for eid in c.entity_ids]
        self._put_pairs("?[cid,eid] <- $r :put mention {cid,eid}", mentions)
        rows += len(mentions)
        return IngestStats(rows=rows, seconds=time.perf_counter() - t0)

    def _put_pairs(self, script: str, pairs: list[list[str]]) -> None:
        for i in range(0, len(pairs), _BATCH):
            self._run(script, {"r": pairs[i : i + _BATCH]})

    def build_indexes(self) -> BuildStats:
        t0 = time.perf_counter()
        self._run(
            f"::hnsw create chunk:vec {{ dim: {self.dim}, m: 16, dtype: F32, "
            f"fields: [emb], distance: Cosine, ef_construction: {self._ef_construction} }}"
        )
        # Lowercase only (no stemming/stopwords): the corpus is a synthetic vocabulary, so
        # we keep tokenization aligned with the oracle's plain whitespace tokenization.
        self._run("::fts create chunk:fts { extractor: text, tokenizer: Simple, filters: [Lowercase] }")
        if self._fts_persisted in ("reset", "trusted"):
            self._db.seed_fts_stats()
        # Reverse-lookup indexes, the counterparts of the sqlite/duckdb adapters' b-tree
        # indexes on edges(dst) and mentions(eid). Without them the undirected graph leg's
        # reverse hop and the entity->chunk join scan the whole relation per lookup
        # (229 ms -> 4 ms p50 per graph leg at small scale, identical results).
        self._run("::index create edge:by_dst {dst, src}")
        self._run("::index create mention:by_eid {eid, cid}")
        secs = time.perf_counter() - t0
        return BuildStats(seconds=secs, disk_bytes=dir_size_bytes(self._dir))

    # --- component retrievals -------------------------------------------
    def search_vector(self, spec: QuerySpec) -> list[str]:
        ef = max(64, spec.pool_n)
        r = self._run(
            "?[cid, dist] := ~chunk:vec{cid | query: q, k: $k, ef: $ef, bind_distance: dist}, "
            "q = vec($qv) :order dist :limit $k",
            {"qv": [float(x) for x in spec.vector], "k": spec.pool_n, "ef": ef},
            True,
        )
        return [row[0] for row in r["rows"]]

    # Filtered vector axis. post_filter is the consumer pattern this axis was
    # built to test (a global ANN prefix, then the type check); search_filter_ef*
    # prunes the ef-wide candidate pool inside the index search, so it cannot see
    # past ef; partial_index is an HNSW index over that kind only; exact_scan is
    # an exact cosine scan of the kind's rows, found through a secondary index on kind.
    filter_strategies = (
        "post_filter",
        "search_filter_ef100",
        "search_filter_ef400",
        "search_filter_ef1600",
        "partial_index",
        "exact_scan",
    )

    def prepare_filtered(self, kind: str) -> None:
        # Secondary index on kind, the counterpart of SQLite's idx_chunks_kind; the
        # exact_scan strategy reads the kind's rows through it instead of scanning the
        # whole relation (104.8 -> 5.5 ms at 40k chunks, identical results).
        self._run("::index create chunk:by_kind {kind, cid}")
        self._run(
            f"::hnsw create chunk:vec_{kind} {{ dim: {self.dim}, m: 16, dtype: F32, "
            f"fields: [emb], distance: Cosine, ef_construction: {self._ef_construction}, "
            f"filter: kind == '{kind}' }}"
        )

    def search_vector_filtered(self, spec: QuerySpec, kind: str, strategy: str) -> list[str]:
        params = {"qv": [float(x) for x in spec.vector], "kind": kind, "k": spec.k}
        if strategy == "post_filter":
            params.update(pool=spec.pool_n, ef=max(64, spec.pool_n))
            script = (
                "?[cid, dist] := ~chunk:vec{cid, kind | query: q, k: $pool, ef: $ef, "
                "bind_distance: dist}, kind == $kind, q = vec($qv) :order dist :limit $k"
            )
        elif strategy.startswith("search_filter_ef"):
            params["ef"] = int(strategy.removeprefix("search_filter_ef"))
            script = (
                "?[cid, dist] := ~chunk:vec{cid, kind | query: q, k: $k, ef: $ef, "
                "filter: kind == $kind, bind_distance: dist}, q = vec($qv) :order dist :limit $k"
            )
        elif strategy == "partial_index":
            script = (
                f"?[cid, dist] := ~chunk:vec_{kind}{{cid | query: q, k: $k, ef: 64, "
                "bind_distance: dist}, q = vec($qv) :order dist :limit $k"
            )
        elif strategy == "exact_scan":
            script = (
                "?[cid, dist] := *chunk:by_kind{kind: $kind, cid}, *chunk{cid, emb}, "
                "dist = cos_dist(emb, vec($qv)) :order dist :limit $k"
            )
        else:
            raise ValueError(strategy)
        return [row[0] for row in self._run(script, params, True)["rows"]]

    def search_fts(self, spec: QuerySpec) -> list[str]:
        # Single multi-term disjunctive BM25 query. mnestic's FTS now sums per-term BM25
        # contributions for an `a OR b` query (BM25 is the default scorer, fork 0.8.x), so
        # one call returns the proper full-BM25 top-k — no per-term decomposition or
        # over-fetch (the earlier workaround was needed only when `OR` took the max score).
        q = " OR ".join(dict.fromkeys(spec.text.split()))
        r = self._run(
            "?[cid, score] := ~chunk:fts{cid | query: $q, k: $k, bind_score: score} "
            ":order -score :limit $k",
            {"q": q, "k": spec.pool_n},
            True,
        )
        return [row[0] for row in r["rows"]]

    def search_graph(self, spec: QuerySpec) -> list[str]:
        # k-hop entities with min hop distance in ONE recursive Datalog query (undirected),
        # then one query for the chunks of those entities. Two engine round-trips total —
        # far cheaper than level-by-level BFS, and reproduces the oracle's (hop, cid) order.
        rules = ["h1[eid] := *edge{src: $s, dst: eid}", "h1[eid] := *edge{src: eid, dst: $s}"]
        for d in range(2, spec.hops + 1):
            rules.append(f"h{d}[eid] := h{d - 1}[m], *edge{{src: m, dst: eid}}")
            rules.append(f"h{d}[eid] := h{d - 1}[m], *edge{{src: eid, dst: m}}")
        for d in range(1, spec.hops + 1):
            rules.append(f"?[eid, hop] := h{d}[eid], hop = {d}")
        r = self._run("\n".join(rules), {"s": spec.seed_entity}, True)
        emap: dict[str, int] = {spec.seed_entity: 0}
        for eid, hop in r["rows"]:
            if eid not in emap or hop < emap[eid]:
                emap[eid] = int(hop)
        c = self._run(
            "ent[eid, hop] <- $rows\n?[cid, min(hop)] := ent[eid, hop], *mention{cid, eid}",
            {"rows": [[e, h] for e, h in emap.items()]},
            True,
        )
        ranked = sorted(((row[0], int(row[1])) for row in c["rows"]), key=lambda kv: (kv[1], kv[0]))
        return [cid for cid, _ in ranked[: spec.pool_n]]

    def native_hybrid(self, spec: QuerySpec) -> list[str] | None:
        # Native 3-way fusion in ONE call: vector + FTS + undirected k-hop entity
        # traversal mapped through `mention` to chunk ids, RRF-fused inside the engine.
        res = self._db.hybrid_search(
            {
                "relation": "chunk",
                "id_col": "cid",
                "vector_index": "vec",
                "query_vector": [float(x) for x in spec.vector],
                "vector_k": spec.pool_n,
                "ef": max(64, spec.pool_n),
                "fts_index": "fts",
                "query_text": " OR ".join(dict.fromkeys(spec.text.split())),
                "fts_k": spec.pool_n,
                "graph_legs": [
                    {
                        "label": "graph",
                        "edge_relation": "edge",
                        "from_col": "src",
                        "to_col": "dst",
                        "seeds": [spec.seed_entity],
                        "max_hops": spec.hops,
                        "undirected": True,
                        "target_relation": "mention",
                        "target_node_col": "eid",
                        "target_id_col": "cid",
                        "limit": spec.pool_n,
                    }
                ],
                "rrf_k": spec.rrf_k,
                "limit": spec.k,
            }
        )
        return [row[0] for row in res["rows"]][: spec.k]

    def upsert_memory(self, cid: str, text: str, vector, entity_ids: list[str]) -> None:
        # One script, so the chunk and its mentions commit in one transaction, as the
        # other transactional engines write them.
        script = "{?[cid, text, emb, kind] <- $r :put chunk {cid => text, emb, kind}}"
        params: dict = {"r": [[cid, text, [float(x) for x in vector], chunk_kind(cid)]]}
        if entity_ids:
            script += "{?[cid, eid] <- $m :put mention {cid, eid}}"
            params["m"] = [[cid, eid] for eid in entity_ids]
        self._run(script, params)

    # --- lifecycle axis --------------------------------------------------
    def reopen(self, meta: WorkloadMeta, workdir: Path) -> None:
        import mnestic  # noqa: PLC0415

        backend = os.environ.get("MNESTIC_BACKEND", "sqlite").lower()
        path = workdir / ("store.rocksdb" if backend == "rocksdb" else "store.db")
        if not path.exists():
            raise FileNotFoundError(path)
        self.meta = meta
        self.dim = meta.dim
        self._dir = workdir
        self._backend = backend
        self._db = mnestic.CozoDbPy(backend, str(path), "{}")
        base = _mnestic_version(mnestic)
        self.version = f"{base}({backend})" if base else f"({backend})"

    def update_memory(self, cid: str, text: str, vector) -> None:
        self._run(
            "?[cid, text, emb, kind] <- $r :put chunk {cid => text, emb, kind}",
            {"r": [[cid, text, [float(x) for x in vector], chunk_kind(cid)]]},
        )

    def delete_memory(self, cid: str) -> None:
        # One atomic script: drop the chunk's graph links (found through its mentions, so
        # every lookup is keyed), its mentions, then the chunk with its index entries.
        self._run(
            "{?[src, dst] := *mention{cid: $cid, eid: src}, dst = $cid :rm link {src, dst}}"
            "{?[cid, eid] := *mention{cid: $cid, eid}, cid = $cid :rm mention {cid, eid}}"
            "{?[cid] <- [[$cid]] :rm chunk {cid}}",
            {"cid": cid},
        )

    def has_memory(self, cid: str) -> bool:
        rows = self._run("?[cid] := *chunk{cid: $cid}, cid = $cid", {"cid": cid}, True)["rows"]
        return bool(rows)

    def teardown(self) -> None:
        try:
            self._db.close()
        except Exception:  # noqa: BLE001
            pass
