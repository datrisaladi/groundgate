"""Public API: index a corpus, self-calibrate, then answer or abstain."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conformal import conformal_threshold
from .prefix import lazy_threshold, partial_deletion_threshold
from .pseudo import make_pseudo_query
from .retrieval import BM25Index, drop_docs


@dataclass
class Decision:
    answer: bool
    score: float
    threshold: float
    doc_ids: list = field(default_factory=list)


class GroundGate:
    """BM25 retrieval with an answer/abstain gate on the IDF-normalised top-1 score."""

    def __init__(self, docs, titles=None):
        if len(docs) < 3:
            raise ValueError("need at least 3 documents")
        self.docs = list(docs)
        self.titles = list(titles) if titles is not None else [""] * len(docs)
        if len(self.titles) != len(self.docs):
            raise ValueError("provide exactly one title per document")
        self.judgements = 0
        self.index = BM25Index([f"{t} {d}" for t, d in zip(self.titles, self.docs)])
        self.threshold = float("inf")  # abstain on everything until calibrated

    def _score(self, queries, delete=None, depth=10):
        ids, sc = self.index.search(queries, depth=depth)
        if delete is not None:
            sc = np.array([drop_docs(i, s, [d], 1)[1] for i, s, d in zip(ids, sc, delete)])
        return ids, sc[:, 0] / self.index.query_norm(queries)

    def calibrate(self, unsupported_queries, alpha=0.1):
        """Calibrate on real queries known to have no support in the corpus."""
        self.threshold = conformal_threshold(self._score(list(unsupported_queries))[1], alpha)
        self.judgements = 0
        return self.threshold

    def calibrate_from_queries(self, queries, alpha=0.1, judge=None, depth=None, budget=None):
        """Calibrate on ordinary target queries (recommended). Controls the false-answer rate
        for the same kind of queries once their supporting documents are gone.

        Without a judge no labels are needed, but at most a share alpha of queries is answered.
        judge(query, doc_index) -> bool says whether a result is relevant; if unsure, say no.
        By default it is asked only where the answer can change the threshold, at most `budget`
        times. With depth=J it is asked about the first J results of every query instead.
        """
        queries = list(queries)
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if depth is not None and budget is not None:
            raise ValueError("choose depth or budget, not both")
        if judge is None and (depth is not None or budget is not None):
            raise ValueError("depth and budget need a judge function")
        if depth is not None and (type(depth) is not int or depth < 0):
            raise ValueError("depth must be a non-negative integer")
        ids, sc = self.index.search(queries, depth=max(100, (depth or 0) + 1))
        rankings, norms = list(zip(ids, sc)), self.index.query_norm(queries)
        used = 0

        def check(q, d):
            nonlocal used
            used += 1
            return bool(judge(q, d))

        rel = [(lambda d, q=q: check(q, d)) for q in queries]
        if judge is not None and depth is None:
            self.threshold, self.judgements = lazy_threshold(rankings, rel, alpha, norms=norms, budget=budget)
        else:
            self.threshold = partial_deletion_threshold(rankings, rel, alpha, depth or 0, norms=norms)
            self.judgements = used
        return self.threshold

    def self_calibrate(self, alpha=0.1, n=300, kind="sentence", query_words=10, seed=0):
        """Label-free heuristic. It has NO coverage guarantee on real queries."""
        rng = np.random.default_rng(seed)
        src = rng.choice(len(self.docs), size=min(n, len(self.docs)), replace=False)
        vocab = self.index.vec.vocabulary_
        idf = lambda w: float(self.index.idf[vocab[w]]) if w in vocab else 0.0  # noqa: E731
        qs = [make_pseudo_query(self.titles[d], self.docs[d], kind, query_words, rng, idf)
              for d in src]
        self.threshold = conformal_threshold(self._score(qs, delete=src)[1], alpha)
        self.judgements = 0
        return self.threshold

    def decide(self, query, k=5):
        return self.decide_many([query], k)[0]

    def decide_many(self, queries, k=5):
        """Score queries together against the same calibrated index, in input order."""
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if isinstance(queries, str):
            raise TypeError("use decide for a single string")
        queries = list(queries)
        if not queries:
            return []
        ids, scores = self._score(queries, depth=k)
        return [Decision(float(s) > self.threshold, float(s), self.threshold, row.tolist())
                for row, s in zip(ids, scores)]
