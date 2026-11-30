"""Adapter contract.

Each engine implements up to three *native* component retrievals over the chunk corpus:

    search_vector(spec)  -> ranked chunk ids by vector similarity
    search_fts(spec)     -> ranked chunk ids by full-text / BM25
    search_graph(spec)   -> ranked chunk ids by k-hop graph proximity to the seed entity

The base class fuses whatever the engine supports with the **canonical RRF**
(hybrid_recall.fusion.rrf_fuse) — identical math for every engine — so recall@k reflects
each engine's *retrieval fidelity*, not differences in fusion. An engine that cannot do a
signal (e.g. LanceDB has no graph) simply contributes no ranking for it; that gap shows up
honestly as lost recall and is recorded via `capabilities`.

`native_hybrid(spec)` is an OPTIONAL fast path some engines provide (mnestic's
`hybrid_search`, LanceDB's RRF reranker) that fuses vector+FTS in a single engine call. It
is measured and reported separately as a latency/ergonomics highlight — it is NOT used for
the scored recall comparison, to keep that comparison fair.
"""

from __future__ import annotations

import abc
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..fusion import rrf_fuse
from ..workload.schema import Workload, WorkloadMeta


# Durability every engine is asked to run at (BENCH_DURABILITY, `run --durability`).
#   power   : a committed write survives an OS crash or power loss (fsync on commit)
#   process : a committed write survives a process crash only (no fsync on commit)
# An engine that cannot run at the requested tier records what it actually does in
# `durability_setting`, and the report shows it.
DURABILITY_TIERS = ("power", "process")


def durability_tier() -> str:
    tier = os.environ.get("BENCH_DURABILITY", "power").lower()
    if tier not in DURABILITY_TIERS:
        raise ValueError(f"BENCH_DURABILITY must be one of {DURABILITY_TIERS}, got {tier!r}")
    return tier


@dataclass
class Capabilities:
    vector: bool
    fts: bool
    graph: bool
    native_fusion: bool          # can it fuse vector+FTS in a single engine call?
    fusion_locus: str            # "native" | "app-side"
    engines_needed: int          # distinct systems a real deployment needs for all 3 signals
    embedded: bool               # in-process, no server?
    transactional: bool = False  # writes (chunk + edges + indexes) commit atomically
    time_travel: bool = False    # query memory as-of a past point in time
    incremental_index: bool = False  # claims all indexes update on write (no rebuild)
    notes: str = ""


@dataclass
class IngestStats:
    rows: int
    seconds: float

    @property
    def rows_per_sec(self) -> float:
        return self.rows / self.seconds if self.seconds > 0 else 0.0


@dataclass
class BuildStats:
    seconds: float
    disk_bytes: int


@dataclass
class QuerySpec:
    text: str
    vector: np.ndarray
    seed_entity: str
    k: int
    pool_n: int
    hops: int
    rrf_k: float


@dataclass
class QueryResult:
    ids: list[str]
    round_trips: int = 0
    components: dict[str, list[str]] = field(default_factory=dict)
    # wall time per signal and for the app-side fusion, in ms
    leg_ms: dict[str, float] = field(default_factory=dict)


class Adapter(abc.ABC):
    name: str = "base"
    capabilities: Capabilities

    def __init__(self) -> None:
        self.version: str = "unknown"
        self.meta: WorkloadMeta | None = None
        # what the engine does on commit at the requested tier, set in setup()
        self.durability_setting: str = "engine default (not configured)"
        self.durability_survives: str = "unknown"  # "power loss" | "process crash" | "unknown"

    # --- concurrent reads (mixed read/write phase) -------------------------
    def open_reader(self) -> "Adapter":
        """A handle that can run queries on another thread while this one writes.
        Thread-safe adapters return themselves; others open a second connection."""
        if getattr(self, "thread_safe", False):
            return self
        raise NotImplementedError

    def close_reader(self, reader: "Adapter") -> None:  # noqa: B027  (optional)
        pass

    # --- lifecycle (override) -------------------------------------------
    @abc.abstractmethod
    def setup(self, meta: WorkloadMeta, workdir: Path) -> None: ...

    @abc.abstractmethod
    def ingest(self, wl: Workload) -> IngestStats: ...

    @abc.abstractmethod
    def build_indexes(self) -> BuildStats: ...

    def teardown(self) -> None:  # noqa: B027  (optional)
        pass

    def upsert_memory(self, cid: str, text: str, vector, entity_ids: list[str]) -> None:
        """Insert a single new memory (chunk + its embedding + links to existing entities)
        the way an agent writes one at runtime. Used by the read-your-writes / freshness
        axis. Override per engine; default signals "not supported"."""
        raise NotImplementedError

    # --- lifecycle axis (optional; see hybrid_recall/lifecycle.py) ---------
    # An engine opts in by implementing all four. `reopen` opens a store that a previous
    # process populated (no schema creation); the rest mutate or probe one memory.
    def reopen(self, meta: WorkloadMeta, workdir: Path) -> None:
        raise NotImplementedError

    def update_memory(self, cid: str, text: str, vector) -> None:
        raise NotImplementedError

    def delete_memory(self, cid: str) -> None:
        raise NotImplementedError

    def has_memory(self, cid: str) -> bool:
        raise NotImplementedError

    # --- native component retrievals (override what the engine supports) -
    def search_vector(self, spec: QuerySpec) -> list[str]:
        raise NotImplementedError

    def search_fts(self, spec: QuerySpec) -> list[str]:
        raise NotImplementedError

    def search_graph(self, spec: QuerySpec) -> list[str]:
        raise NotImplementedError

    def native_hybrid(self, spec: QuerySpec) -> list[str] | None:
        """Optional single-call vector+FTS fusion. Return None if unsupported."""
        return None

    # --- filtered vector axis (optional) ----------------------------------
    # Strategies this engine offers for "top-k nearest chunks of one kind"
    # (chunk_kind). Each is measured separately, so a post-filter, a search-time
    # filter, a partial index and an exact scan are compared on one workload.
    filter_strategies: tuple[str, ...] = ()

    def prepare_filtered(self, kind: str) -> None:  # noqa: B027  (optional)
        """One-off setup for the filtered axis (e.g. a partial index), timed
        separately from the base build."""

    def search_vector_filtered(self, spec: QuerySpec, kind: str, strategy: str) -> list[str]:
        raise NotImplementedError

    # --- fused query (shared; do not override) --------------------------
    def query(self, spec: QuerySpec) -> QueryResult:
        rankings: list[list[str]] = []
        components: dict[str, list[str]] = {}
        round_trips = 0
        leg_ms: dict[str, float] = {}
        for signal, enabled, search in (
            ("vector", self.capabilities.vector, self.search_vector),
            ("fts", self.capabilities.fts, self.search_fts),
            ("graph", self.capabilities.graph, self.search_graph),
        ):
            if not enabled:
                continue
            t0 = time.perf_counter()
            ranking = search(spec)
            leg_ms[signal] = (time.perf_counter() - t0) * 1000.0
            components[signal] = ranking
            rankings.append(ranking)
            round_trips += 1
        t0 = time.perf_counter()
        fused = rrf_fuse(rankings, k=spec.k, rrf_k=spec.rrf_k)
        leg_ms["fusion"] = (time.perf_counter() - t0) * 1000.0
        return QueryResult(
            ids=fused, round_trips=round_trips, components=components, leg_ms=leg_ms
        )


def dir_size_bytes(path: Path) -> int:
    """Recursive on-disk size in bytes (file or directory)."""
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total
