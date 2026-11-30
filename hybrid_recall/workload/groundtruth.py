"""Exact ground truth for the hybrid-recall task.

For each query we compute three *exact* component rankings over the chunk corpus and fuse
them with the canonical RRF (see hybrid_recall.fusion):

  1. vector  : exact cosine similarity (full scan, no ANN approximation)
  2. bm25    : exact Okapi BM25 (k1=1.5, b=0.75) over whitespace-tokenized chunk text
  3. graph   : k-hop BFS proximity from the query's seed entity, chunks ranked by the
               minimum hop distance of any linking entity (ties broken by chunk id)

BM25 ties are common on this corpus (documents have equal length and terms rarely repeat),
and an engine may return any of the documents tied at a cut-off. The oracle breaks ties by
document index, which is only one valid order, so scoring is done against the exact
ranking with ties broken the engine's own way (see `tie_consistent_ranking`): an engine
loses recall only for returning a lower-scored document in place of a higher-scored one.

Each component is truncated to `pool_n` candidates *before* fusion — the same candidate
depth engines are asked to fetch — so recall@k is achievable and fair. The fused top-k is
the ground-truth answer set; recall@k = |engine_topk ∩ truth| / k.

This module is pure NumPy/Python and is the single source of truth the engines are scored
against. It is intentionally simple and slow-but-correct.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable, Sequence

import numpy as np

from ..fusion import rrf_fuse
from .schema import Workload

BM25_K1 = 1.5
BM25_B = 0.75


class _BM25Index:
    """Minimal exact Okapi BM25 over the chunk corpus."""

    def __init__(self, docs: list[str]):
        self.n = len(docs)
        self.doc_tokens: list[list[str]] = [d.split() for d in docs]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        # postings: term -> list[(doc_idx, tf)]
        postings: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for i, toks in enumerate(self.doc_tokens):
            for t in toks:
                postings[t][i] += 1
        self.postings = {t: list(d.items()) for t, d in postings.items()}
        self.idf = {
            t: math.log(1.0 + (self.n - len(pl) + 0.5) / (len(pl) + 0.5))
            for t, pl in self.postings.items()
        }

    def top(self, query_terms: list[str], pool_n: int) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(query_terms):
            pl = self.postings.get(t)
            if not pl:
                continue
            idf = self.idf[t]
            for doc, tf in pl:
                denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * self.doc_len[doc] / self.avgdl)
                scores[doc] += idf * (tf * (BM25_K1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [doc for doc, _ in ranked[:pool_n]]


class ExactBM25Scorer:
    """Exact oracle BM25 score of one (query, chunk) pair, computed on demand.

    The run step needs scores only for the documents an engine returned, so it rebuilds
    them from the per-query IDF table and the average document length that `gen` stored,
    instead of rebuilding the whole inverted index.
    """

    def __init__(self, wl: Workload, idf: dict[str, dict[str, float]], avgdl: float):
        wl.ensure_index()
        self._chunks = wl._chunk_by_id
        self._idf = idf
        self._avgdl = avgdl or 1.0
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, qid: str, cid: str) -> float:
        key = (qid, cid)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        chunk = self._chunks.get(cid)
        total = 0.0
        if chunk is not None:
            toks = chunk.text.split()
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * len(toks) / self._avgdl)
            parts = []
            for term, idf in sorted(self._idf.get(qid, {}).items()):
                tf = toks.count(term)
                if tf:
                    parts.append(idf * (tf * (BM25_K1 + 1.0)) / (tf + norm))
            total = math.fsum(parts)
        # Rounded so that equal scores compare equal whatever the summation order.
        total = round(total, 9)
        self._cache[key] = total
        return total


def tie_consistent_ranking(
    exact: Sequence[str],
    engine: Sequence[str],
    score: Callable[[str], float],
    pool_n: int,
) -> list[str]:
    """The exact top-`pool_n` ranking, with ties broken the way `engine` broke them.

    `exact` is the oracle's ranking (ties by document index) and `engine` the ranking an
    engine returned. Documents are ordered by exact score; among documents with the same
    score, the ones the engine returned come first, in the engine's order. If the engine
    is exact up to tie order the result equals its ranking; a lower-scored document it
    returned in place of a higher-scored one still falls outside the result.
    """
    pos_engine = {doc: i for i, doc in enumerate(engine)}
    pos_exact = {doc: i for i, doc in enumerate(exact)}
    far = len(pos_engine) + len(pos_exact)
    candidates = list(dict.fromkeys([*exact, *engine]))
    candidates.sort(
        key=lambda d: (-score(d), pos_engine.get(d, far), pos_exact.get(d, far), d)
    )
    return candidates[:pool_n]


def exact_vector_topn(query_vec: np.ndarray, chunk_emb: np.ndarray, pool_n: int) -> list[int]:
    """Exact cosine top-n. Embeddings are L2-normalized so dot == cosine."""
    sims = chunk_emb @ query_vec
    n = min(pool_n, sims.shape[0])
    part = np.argpartition(-sims, n - 1)[:n]
    return list(part[np.argsort(-sims[part])])


def khop_entities(adjacency: dict[str, list[str]], seed: str, hops: int) -> dict[str, int]:
    """BFS: entity id -> minimum hop distance from seed (0..hops)."""
    dist: dict[str, int] = {seed: 0}
    q: deque[str] = deque([seed])
    while q:
        cur = q.popleft()
        d = dist[cur]
        if d >= hops:
            continue
        for nb in adjacency.get(cur, ()):  # noqa: SIM118
            if nb not in dist:
                dist[nb] = d + 1
                q.append(nb)
    return dist


def graph_proximity_topn(
    wl: Workload, seed: str, hops: int, pool_n: int
) -> list[str]:
    """Chunks within `hops` of seed, ranked by min hop distance (then chunk id)."""
    dist = khop_entities(wl.adjacency, seed, hops)
    cbe = wl.chunks_by_entity
    chunk_hop: dict[str, int] = {}
    for ent, d in dist.items():
        for cid in cbe.get(ent, ()):  # noqa: SIM118
            if d < chunk_hop.get(cid, math.inf):
                chunk_hop[cid] = d
    ranked = sorted(chunk_hop.items(), key=lambda kv: (kv[1], kv[0]))
    return [cid for cid, _ in ranked[:pool_n]]


def compute_component_truth(wl: Workload) -> dict:
    """signal -> query id -> the exact top-`pool_n` chunk ids for that signal alone.

    Also carries what `ExactBM25Scorer` needs to score a document the oracle did not
    list: `fts_idf` (query id -> term -> IDF) and `fts_avgdl`.

    These are the three rankings the fused truth is built from. Scoring an engine's
    per-signal ranking against them shows which signal loses recall, which the fused
    number cannot: an approximate vector index, a tokenizer mismatch and a graph bug
    all lower the same fused figure.
    """
    wl.ensure_index()
    m = wl.meta
    bm25 = _BM25Index([c.text for c in wl.chunks])
    chunk_id_by_idx = [c.id for c in wl.chunks]
    truth: dict = {"vector": {}, "fts": {}, "graph": {}, "fts_idf": {}, "fts_avgdl": bm25.avgdl}
    for q in wl.queries:
        qv = wl.query_emb[q.vec_idx]
        truth["vector"][q.id] = [
            chunk_id_by_idx[i] for i in exact_vector_topn(qv, wl.chunk_emb, m.pool_n)
        ]
        terms = q.text.split()
        truth["fts"][q.id] = [chunk_id_by_idx[i] for i in bm25.top(terms, m.pool_n)]
        truth["fts_idf"][q.id] = {t: bm25.idf[t] for t in set(terms) if t in bm25.idf}
        truth["graph"][q.id] = graph_proximity_topn(wl, q.seed_entity, m.graph_hops, m.pool_n)
    return truth


def fuse_component_truth(wl: Workload, components: dict) -> dict[str, list[str]]:
    """query id -> ordered top-k chunk ids (the exact fused answer)."""
    m = wl.meta
    return {
        q.id: rrf_fuse(
            [components["vector"][q.id], components["fts"][q.id], components["graph"][q.id]],
            k=m.k,
            rrf_k=m.rrf_k,
        )
        for q in wl.queries
    }


def compute_ground_truth(wl: Workload) -> dict[str, list[str]]:
    """query id -> ordered top-k chunk ids (the exact fused answer)."""
    return fuse_component_truth(wl, compute_component_truth(wl))
