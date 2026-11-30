"""Adapter smoke tests — each runs only if its engine package is importable."""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import pytest

from hybrid_recall.adapters import EMBEDDED, load_adapter
from hybrid_recall.runner import run_engine
from hybrid_recall.workload import generate as g
from hybrid_recall.workload.groundtruth import compute_component_truth, fuse_component_truth

TINY = dict(
    entities=300, edges=1500, chunks=1200, dim=48, queries=60, graph_hops=2, k=10, clusters=12
)

# engine -> (import name, expected-good wiring? recall floor for an all-signal engine)
_IMPORT = {
    "mnestic": "mnestic",
    "sqlite": "apsw",
    "duckdb": "duckdb",
    "lancedb": "lancedb",
    "kuzu": "kuzu",
    "relate": "relate",
}


def _have(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


@pytest.fixture(scope="module")
def workload_and_gt():
    wl = g.generate("tiny", seed=7, **TINY)
    components = compute_component_truth(wl)
    return wl, fuse_component_truth(wl, components), components


@pytest.mark.parametrize("engine", EMBEDDED)
def test_adapter_runs(engine, workload_and_gt):
    mod = _IMPORT[engine]
    if not _have(mod):
        pytest.skip(f"{engine}: {mod} not installed")
    wl, gt, components = workload_and_gt
    with tempfile.TemporaryDirectory() as d:
        res = run_engine(
            engine,
            wl,
            gt,
            Path(d),
            concurrency=2,
            component_truth=components,
            mixed_rate=20.0,
            mixed_seconds=1.0,
        )
    if engine == "kuzu" and not res.ok:
        pytest.skip(f"kuzu unavailable (expected — archived): {res.error[:80]}")
    assert res.ok, f"{engine} failed: {res.error}"
    assert 0.0 <= res.recall_at_k <= 1.0
    caps = load_adapter(engine).capabilities
    if caps.vector and caps.fts and caps.graph:
        # an engine with all three signals should reconstruct most of the fused top-k
        assert res.recall_at_k > 0.6, f"{engine} recall too low: {res.recall_at_k}"
    if not caps.graph:
        # missing the graph signal must cost recall vs the 3-signal oracle
        assert res.recall_at_k < 0.8
    # tie-consistent scoring never lowers recall against the oracle's fixed tie order
    assert res.recall_tie_consistent == caps.fts
    assert res.recall_at_k >= res.recall_at_k_strict - 1e-9
    # per-signal recall is recorded for exactly the signals the engine serves
    served = {s for s, on in (("vector", caps.vector), ("fts", caps.fts), ("graph", caps.graph)) if on}
    assert set(res.leg_recall) == served
    for sig in served:
        assert 0.0 <= res.leg_recall[sig]["at_k"] <= 1.0
        assert 0.0 <= res.leg_recall[sig]["at_pool"] <= 1.0
    if caps.graph:
        # graph proximity is exact in every engine that has it: same BFS, same tie order
        assert res.leg_recall["graph"]["at_pool"] > 0.99
    # exact filtered strategies are exact
    for strategy in ("exact_scan", "exact_where"):
        if strategy in res.filtered:
            assert res.filtered[strategy]["recall"] == 1.0, (strategy, res.filtered[strategy])
    # durability is recorded at the requested tier
    assert res.durability["requested"] == "power"
    assert res.durability["setting"]
    # the mixed phase ran: writes landed while another thread queried
    mixed = res.mixed
    assert mixed["writes"] == 20 and mixed["queries"] > 0
    assert mixed["probes"] == 2
    assert set(mixed["query_leg_ms"]) >= {"vector", "fusion"}
    if caps.vector:
        assert mixed["ryw_vector"] == 1.0


@pytest.mark.parametrize("engine", ["mnestic", "sqlite"])
def test_process_tier_is_recorded(engine, workload_and_gt, monkeypatch):
    if not _have(_IMPORT[engine]):
        pytest.skip(f"{engine}: {_IMPORT[engine]} not installed")
    monkeypatch.setenv("BENCH_DURABILITY", "process")
    wl, gt, components = workload_and_gt
    with tempfile.TemporaryDirectory() as d:
        res = run_engine(engine, wl, gt, Path(d), concurrency=1, mixed_rate=0)
    assert res.ok, res.error
    assert res.durability == {
        "requested": "process",
        "setting": res.durability["setting"],
        "survives": "process crash",
    }
    assert res.mixed == {}
