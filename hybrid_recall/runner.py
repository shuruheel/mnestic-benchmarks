"""Benchmark orchestration: run each engine through ingest -> build -> query and collect
quality + cost metrics against the shared exact ground truth."""

from __future__ import annotations

import json
import platform
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .adapters import load_adapter
from .adapters.base import Adapter, QuerySpec
from .fusion import rrf_fuse
from .metrics import PeakRSS, percentiles, recall_at_k, time_call
from .workload.groundtruth import ExactBM25Scorer, tie_consistent_ranking
from .workload.schema import FILTER_KIND, Workload, chunk_kind

WARMUP = 50            # warm disk-resident caches (e.g. mnestic's HNSW) before timing
DEFAULT_CONCURRENCY = 8
SAMPLE = 300           # query sample for the concurrent-QPS and native-fusion phases


@dataclass
class EngineResult:
    engine: str
    version: str
    scale: str
    capabilities: dict
    ok: bool
    error: str = ""
    # quality
    recall_at_k: float = 0.0
    recall_k: int = 0
    # the same recall against the oracle's own tie order (the only figure before
    # tie-consistent scoring); equal to recall_at_k when recall_tie_consistent is False
    recall_at_k_strict: float = 0.0
    recall_tie_consistent: bool = False
    # ingest / build
    ingest_rows: int = 0
    ingest_seconds: float = 0.0
    ingest_rows_per_sec: float = 0.0
    build_seconds: float = 0.0
    disk_mb: float = 0.0
    build_peak_rss_mb: float = 0.0
    # query
    latency_ms: dict = field(default_factory=dict)
    mean_latency_ms: float = 0.0
    qps_serial: float = 0.0
    qps_concurrent: float = 0.0
    concurrency: int = 0
    query_peak_rss_mb: float = 0.0
    avg_round_trips: float = 0.0
    # where the fused query's time goes: p50/p95 per signal and for fusion
    leg_latency_ms: dict = field(default_factory=dict)
    # recall of each signal's own ranking against the exact ranking for that signal:
    # signal -> {"at_k": top-k overlap, "at_pool": overlap over the whole candidate pool}
    leg_recall: dict = field(default_factory=dict)
    # index parameters the adapter used, where it declares them (for like-for-like checks)
    index_params: dict = field(default_factory=dict)
    n_queries: int = 0
    # native single-call fusion highlight, if the engine offers one
    native_fusion_latency_ms: dict = field(default_factory=dict)
    native_fusion_recall: float | None = None
    native_fusion_signals: int = 0   # how many signals the native call fuses (2 = vec+FTS, 3 = +graph)
    # architecture axes — read-your-writes / freshness (incremental memory write)
    n_incremental: int = 0
    incremental_upsert_ms: dict = field(default_factory=dict)
    freshness_vector: float | None = None   # fraction of just-written memories found via vector
    freshness_fts: float | None = None       # ... via full-text
    freshness_graph: float | None = None     # ... via graph
    freshness_fused: float | None = None     # ... in the fused top-k
    # filtered vector axis: top-k of one rare chunk kind, per strategy
    filtered_kind_rows: int = 0
    filtered_prepare_seconds: float = 0.0
    filtered: dict = field(default_factory=dict)  # strategy -> {recall, latency_ms}


def _specs(wl: Workload) -> list[QuerySpec]:
    m = wl.meta
    return [
        QuerySpec(
            text=q.text,
            vector=wl.query_emb[q.vec_idx],
            seed_entity=q.seed_entity,
            k=m.k,
            pool_n=m.pool_n,
            hops=m.graph_hops,
            rrf_k=m.rrf_k,
        )
        for q in wl.queries
    ]


def _incremental_phase(adapter: Adapter, wl: Workload, m, res: "EngineResult") -> None:
    """Upsert each held-out memory, then probe with a query equal to its own text+vector
    seeded at its linked entity; record upsert latency + per-signal freshness."""
    inc = wl.inc_chunks
    if not inc:
        return
    caps = adapter.capabilities
    # probe support; engines that can't upsert (server scaffolds) just skip this axis
    try:
        first = inc[0]
        adapter.upsert_memory(first.id, first.text, wl.inc_chunk_emb[0], first.entity_ids)
    except NotImplementedError:
        return
    upsert_ms: list[float] = []
    hits = {"vector": 0, "fts": 0, "graph": 0, "fused": 0}
    # the first memory is already written above; probe it, then do the rest
    for i, chunk in enumerate(inc):
        spec = QuerySpec(
            text=wl.inc_queries[i].text,
            vector=wl.inc_query_emb[i],
            seed_entity=wl.inc_queries[i].seed_entity,
            k=m.k,
            pool_n=m.pool_n,
            hops=m.graph_hops,
            rrf_k=m.rrf_k,
        )
        if i > 0:
            _, dt = time_call(
                adapter.upsert_memory, chunk.id, chunk.text, wl.inc_chunk_emb[i], chunk.entity_ids
            )
            upsert_ms.append(dt * 1000.0)
        out = adapter.query(spec)
        for sig in ("vector", "fts", "graph"):
            if chunk.id in out.components.get(sig, []):
                hits[sig] += 1
        if chunk.id in out.ids:
            hits["fused"] += 1
    n = len(inc)
    res.n_incremental = n
    res.incremental_upsert_ms = percentiles(upsert_ms)
    res.freshness_vector = hits["vector"] / n if caps.vector else None
    res.freshness_fts = hits["fts"] / n if caps.fts else None
    res.freshness_graph = hits["graph"] / n if caps.graph else None
    res.freshness_fused = hits["fused"] / n


FILTER_QUERIES = 200


def filtered_ground_truth(wl: Workload, specs: list[QuerySpec], kind: str, k: int) -> list[list[str]]:
    """Exact cosine top-k among chunks of `kind`, per query (NumPy oracle)."""
    rows = [c for c in wl.chunks if chunk_kind(c.id) == kind]
    if not rows:
        return [[] for _ in specs]
    mat = wl.chunk_emb[[c.vec_idx for c in rows]].astype(np.float64)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    out = []
    for s in specs:
        q = np.asarray(s.vector, dtype=np.float64)
        q /= np.linalg.norm(q) + 1e-12
        order = np.argsort(-(mat @ q), kind="stable")[:k]
        out.append([rows[i].id for i in order])
    return out


def _filtered_phase(adapter: Adapter, wl: Workload, specs: list[QuerySpec], res: "EngineResult") -> None:
    strategies = adapter.filter_strategies
    if not strategies:
        return
    k = wl.meta.k
    sample = specs[:FILTER_QUERIES]
    truth = filtered_ground_truth(wl, sample, FILTER_KIND, k)
    res.filtered_kind_rows = sum(1 for c in wl.chunks if chunk_kind(c.id) == FILTER_KIND)
    _, res.filtered_prepare_seconds = time_call(adapter.prepare_filtered, FILTER_KIND)
    for strategy in strategies:
        for s in sample[:WARMUP]:
            adapter.search_vector_filtered(s, FILTER_KIND, strategy)
        latencies, recalls = [], []
        for s, gt in zip(sample, truth):
            out, dt = time_call(adapter.search_vector_filtered, s, FILTER_KIND, strategy)
            latencies.append(dt * 1000.0)
            recalls.append(recall_at_k(out[:k], gt, k))
        res.filtered[strategy] = {
            "recall": statistics.mean(recalls) if recalls else 0.0,
            "latency_ms": percentiles(latencies),
        }


def run_engine(
    name: str,
    wl: Workload,
    ground_truth: dict[str, list[str]],
    workdir: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_queries: int | None = None,
    component_truth: dict | None = None,
) -> EngineResult:
    m = wl.meta
    cls = load_adapter(name)
    adapter: Adapter = cls()
    res = EngineResult(
        engine=name,
        version="",
        scale=m.name,
        capabilities=asdict(adapter.capabilities),
        ok=False,
        recall_k=m.k,
        n_queries=m.n_queries,
    )
    edir = workdir / name
    if edir.exists():  # start each engine from a clean store (idempotent re-runs)
        shutil.rmtree(edir, ignore_errors=True)
    edir.mkdir(parents=True, exist_ok=True)
    try:
        adapter.setup(m, edir)
        res.version = adapter.version
        res.capabilities = asdict(adapter.capabilities)
        res.index_params = dict(getattr(adapter, "index_params", {}) or {})

        ing, _ = time_call(adapter.ingest, wl)
        res.ingest_rows = ing.rows
        res.ingest_seconds = ing.seconds
        res.ingest_rows_per_sec = ing.rows_per_sec

        with PeakRSS() as rss:
            build = adapter.build_indexes()
        res.build_seconds = build.seconds
        res.disk_mb = build.disk_bytes / (1024 * 1024)
        res.build_peak_rss_mb = rss.peak_mb

        specs = _specs(wl)
        qids = [q.id for q in wl.queries]
        # optionally cap the measured set (the serial pass is the costly part on slow engines);
        # percentiles/recall over a few hundred queries are statistically solid.
        if max_queries:
            specs = specs[:max_queries]
            qids = qids[:max_queries]
        res.n_queries = len(specs)

        # warmup (also surfaces errors before timing)
        for s in specs[:WARMUP]:
            adapter.query(s)

        # serial latency + recall
        latencies: list[float] = []
        recalls: list[float] = []
        round_trips: list[int] = []
        legs: dict[str, list[float]] = {}
        leg_hits: dict[str, dict[str, list[float]]] = {}
        recalls_strict: list[float] = []
        # BM25 ties: score each engine against the exact ranking with ties broken its own
        # way, so only a lower-scored document returned for a higher-scored one costs
        # recall. Needs the IDF table `gen` stores; older workloads fall back to the
        # oracle's tie order.
        scorer = None
        if component_truth and component_truth.get("fts_idf"):
            scorer = ExactBM25Scorer(wl, component_truth["fts_idf"], component_truth.get("fts_avgdl", 0.0))
        fused_truth: dict[str, list[str]] = {}
        with PeakRSS() as rss:
            for qid, s in zip(qids, specs):
                out, dt = time_call(adapter.query, s)
                latencies.append(dt * 1000.0)
                round_trips.append(out.round_trips)
                for leg, ms in out.leg_ms.items():
                    legs.setdefault(leg, []).append(ms)
                exact_legs = {
                    sig: component_truth[sig][qid]
                    for sig in ("vector", "fts", "graph")
                    if component_truth and qid in component_truth.get(sig, {})
                }
                truth = ground_truth[qid]
                if scorer and "fts" in out.components and len(exact_legs) == 3:
                    exact_legs["fts"] = tie_consistent_ranking(
                        exact_legs["fts"],
                        out.components["fts"],
                        lambda cid, _q=qid: scorer.score(_q, cid),
                        m.pool_n,
                    )
                    truth = rrf_fuse(
                        [exact_legs["vector"], exact_legs["fts"], exact_legs["graph"]],
                        k=m.k,
                        rrf_k=m.rrf_k,
                    )
                    fused_truth[qid] = truth
                recalls.append(recall_at_k(out.ids, truth, m.k))
                recalls_strict.append(recall_at_k(out.ids, ground_truth[qid], m.k))
                for sig, ranking in out.components.items():
                    exact = exact_legs.get(sig)
                    if exact is None:
                        continue
                    hits = leg_hits.setdefault(sig, {"at_k": [], "at_pool": []})
                    hits["at_k"].append(recall_at_k(ranking, exact, m.k))
                    hits["at_pool"].append(recall_at_k(ranking, exact, m.pool_n))
        res.recall_at_k_strict = statistics.mean(recalls_strict) if recalls_strict else 0.0
        res.recall_tie_consistent = bool(fused_truth)
        res.leg_recall = {
            sig: {name: statistics.mean(v) for name, v in hits.items() if v}
            for sig, hits in leg_hits.items()
        }
        res.query_peak_rss_mb = rss.peak_mb
        res.recall_at_k = statistics.mean(recalls) if recalls else 0.0
        res.latency_ms = percentiles(latencies)
        res.mean_latency_ms = statistics.mean(latencies) if latencies else 0.0
        res.avg_round_trips = statistics.mean(round_trips) if round_trips else 0.0
        res.leg_latency_ms = {leg: percentiles(v) for leg, v in legs.items()}
        res.qps_serial = (len(latencies) / (sum(latencies) / 1000.0)) if latencies else 0.0

        # concurrent throughput on a sample (only where the adapter declares thread-safety)
        if getattr(adapter, "thread_safe", False) and concurrency > 1:
            sample = specs[:SAMPLE]
            res.concurrency = concurrency
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                list(ex.map(adapter.query, sample))
            elapsed = time.perf_counter() - t0
            res.qps_concurrent = len(sample) / elapsed if elapsed > 0 else 0.0

        # native single-call fusion highlight: one engine call that fuses the signals
        # internally. Measured for both latency AND recall (vs the same oracle) — for an
        # engine whose native call fuses all three signals (mnestic's graph leg, Bet 1a),
        # this shows it matches the decomposed path's recall in a fraction of the latency.
        probe = adapter.native_hybrid(specs[0])
        if probe is not None:
            caps = adapter.capabilities
            res.native_fusion_signals = 3 if (caps.vector and caps.fts and caps.graph) else 2
            nat_latencies, nat_recalls = [], []
            for qid, s in zip(qids[:SAMPLE], specs[:SAMPLE]):
                out, dt = time_call(adapter.native_hybrid, s)
                nat_latencies.append(dt * 1000.0)
                # the native call's full-text order is not visible; the decomposed query's
                # tie order for the same query is the engine's own, so reuse its truth
                nat_recalls.append(recall_at_k(out, fused_truth.get(qid, ground_truth[qid]), m.k))
            res.native_fusion_latency_ms = percentiles(nat_latencies)
            res.native_fusion_recall = statistics.mean(nat_recalls) if nat_recalls else None

        # architecture axis: read-your-writes / freshness. Upsert each held-out memory the
        # way an agent writes one at runtime, then immediately probe — per signal. A signal
        # whose index didn't update synchronously can't find the brand-new memory.
        # filtered vector axis runs before the incremental writes so they cannot
        # change its corpus.
        _filtered_phase(adapter, wl, specs, res)
        _incremental_phase(adapter, wl, m, res)

        res.ok = True
    except Exception as exc:  # noqa: BLE001  (record, don't crash the suite)
        res.error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            adapter.teardown()
        except Exception:  # noqa: BLE001
            pass
    return res


def run_suite(
    wl: Workload,
    ground_truth: dict[str, list[str]],
    engines: list[str],
    workdir: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_queries: int | None = None,
    component_truth: dict | None = None,
) -> dict:
    results = []
    for name in engines:
        print(f"  [{name}] running ...", flush=True)
        r = run_engine(name, wl, ground_truth, workdir, concurrency, max_queries, component_truth)
        status = "ok" if r.ok else f"FAILED ({r.error})"
        extra = f"recall@{r.recall_k}={r.recall_at_k:.3f} p50={r.latency_ms.get('p50', 0):.2f}ms" if r.ok else ""
        print(f"  [{name}] {status} {extra}", flush=True)
        results.append(asdict(r))
    return {
        "meta": asdict(wl.meta),
        "environment": _environment(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }


def _environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }


def write_results(payload: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = payload["meta"]["name"]
    stamp = payload["generated_at"].replace(":", "").replace("-", "")
    path = out_dir / f"{scale}-{stamp}.json"
    path.write_text(json.dumps(payload, indent=2))
    # also update a stable "latest-<scale>.json" pointer
    (out_dir / f"latest-{scale}.json").write_text(json.dumps(payload, indent=2))
    return path
