"""LanceDB adapter — native vector + full-text + single-call hybrid (RRF reranker).

LanceDB fuses vector and full-text natively in one call (default `RRFReranker`), which we
report under the native-fusion highlight. But it has **no graph traversal** — so it cannot
contribute the graph signal at all. That gap shows up honestly as lost recall here, and in
practice means a separate graph store is needed for graph-augmented memory.
"""

from __future__ import annotations

import copy
import os
import time
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("LANCE_LOG", "error")  # quiet the Rust-side autoprojection warnings

import lancedb  # noqa: E402
import pyarrow as pa  # noqa: E402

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

_BATCH = 10000


class LanceDBAdapter(Adapter):
    name = "lancedb"
    index_params = {"vector": "create_index defaults (IVF-PQ), default nprobes, no refine"}
    thread_safe = False
    capabilities = Capabilities(
        vector=True,
        fts=True,
        graph=False,
        native_fusion=True,
        fusion_locus="native",
        engines_needed=2,  # needs a separate graph store for the graph signal
        embedded=True,
        transactional=False,   # no multi-table atomic write (single table; no graph)
        time_travel=False,     # has dataset-version snapshots, not record-level validity
        incremental_index=True,  # measured: new rows are searchable on both signals at once
        notes="Native vector + full-text with a built-in RRF reranker (single-call hybrid). "
        "No graph traversal — the graph signal is unavailable. New rows are immediately "
        "searchable (vector + FTS); has version-level snapshots but not record-level time-travel.",
    )

    def setup(self, meta: WorkloadMeta, workdir: Path) -> None:
        self.meta = meta
        self.dim = meta.dim
        self._dir = workdir
        self.version = lancedb.__version__
        self._db = lancedb.connect(str(workdir))
        self._schema = pa.schema(
            [
                pa.field("cid", pa.string()),
                pa.field("text", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.dim)),
                pa.field("kind", pa.string()),
            ]
        )
        self._tbl = self._db.create_table("chunks", schema=self._schema)
        # Lance commits each add as a new dataset version; whether a local write is fsynced
        # is not documented, and there is no setting for it.
        self.durability_setting = "engine default; fsync on local disk not documented, no setting" + (
            f" ({durability_tier()} tier requested)"
        )
        self.durability_survives = "unknown"

    def ingest(self, wl: Workload) -> IngestStats:
        t0 = time.perf_counter()
        emb = wl.chunk_emb
        rows = 0
        batch = []
        for c in wl.chunks:
            batch.append(
                {
                    "cid": c.id,
                    "text": c.text,
                    "vector": [float(x) for x in emb[c.vec_idx]],
                    "kind": chunk_kind(c.id),
                }
            )
            if len(batch) >= _BATCH:
                self._tbl.add(batch)
                rows += len(batch)
                batch = []
        if batch:
            self._tbl.add(batch)
            rows += len(batch)
        return IngestStats(rows=rows, seconds=time.perf_counter() - t0)

    def build_indexes(self) -> BuildStats:
        t0 = time.perf_counter()
        self._tbl.create_fts_index("text", use_tantivy=False, replace=True)
        # ANN index needs enough rows to train; fall back to exact (flat) search otherwise.
        try:
            self._tbl.create_index(metric="cosine", vector_column_name="vector")
        except Exception:  # noqa: BLE001
            pass
        return BuildStats(seconds=time.perf_counter() - t0, disk_bytes=dir_size_bytes(self._dir))

    # --- component retrievals -------------------------------------------
    def search_vector(self, spec: QuerySpec) -> list[str]:
        rows = (
            self._tbl.search([float(x) for x in spec.vector], vector_column_name="vector")
            .metric("cosine")
            .limit(spec.pool_n)
            .select(["cid"])
            .to_list()
        )
        return [r["cid"] for r in rows]

    # Filtered vector axis: LanceDB's where() before the ANN search (prefilter)
    # or on its results (postfilter).
    filter_strategies = ("prefilter", "postfilter")

    def search_vector_filtered(self, spec: QuerySpec, kind: str, strategy: str) -> list[str]:
        rows = (
            self._tbl.search([float(x) for x in spec.vector], vector_column_name="vector")
            .metric("cosine")
            .where(f"kind = '{kind}'", prefilter=strategy == "prefilter")
            .limit(spec.k)
            .select(["cid"])
            .to_list()
        )
        return [r["cid"] for r in rows]

    def search_fts(self, spec: QuerySpec) -> list[str]:
        rows = (
            self._tbl.search(spec.text, query_type="fts")
            .limit(spec.pool_n)
            .select(["cid"])
            .to_list()
        )
        return [r["cid"] for r in rows]

    def open_reader(self) -> "LanceDBAdapter":
        # A second handle that checks for new table versions on every read, so it sees
        # rows the writer added.
        reader = copy.copy(self)
        db = lancedb.connect(str(self._dir), read_consistency_interval=timedelta(0))
        reader._db = db
        reader._tbl = db.open_table("chunks")
        return reader

    def upsert_memory(self, cid: str, text: str, vector, entity_ids: list[str]) -> None:
        # entity_ids ignored — LanceDB has no graph. Vector is searchable immediately;
        # the FTS index covers only rows present at build time (freshness will show this).
        self._tbl.add(
            [{"cid": cid, "text": text, "vector": [float(x) for x in vector], "kind": chunk_kind(cid)}]
        )

    def native_hybrid(self, spec: QuerySpec) -> list[str] | None:
        rows = (
            self._tbl.search(query_type="hybrid", vector_column_name="vector")
            .vector([float(x) for x in spec.vector])
            .text(spec.text)
            .limit(spec.k)
            .select(["cid"])
            .to_list()
        )
        return [r["cid"] for r in rows][: spec.k]
