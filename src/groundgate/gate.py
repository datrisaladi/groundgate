"""Public API: index a corpus, self-calibrate, then answer or abstain."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conformal import conformal_threshold
from .prefix import partial_deletion_threshold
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
        self.titles = list(titles) if titles else [""] * len(docs)
        self.index = BM25Index([f"{t} {d}" for t, d in zip(self.titles, self.docs)])
        self.threshold = float("inf")  # abstain on everything until calibrated

    def _score(self, queries, delete=None):
        ids, sc = self.index.search(queries, depth=min(10, len(self.docs)))
        if delete is not None:
            sc = np.array([drop_docs(i, s, [d], 1)[1] for i, s, d in zip(ids, sc, delete)])
        return ids, sc[:, 0] / self.index.query_norm(queries)

    def calibrate(self, unsupported_queries, alpha=0.1):
        """Calibrate on real queries known to have no support in the corpus (preferred)."""
        self.threshold = conformal_threshold(self._score(list(unsupported_queries))[1], alpha)
        return self.threshold

    def calibrate_from_queries(self, queries, alpha=0.1, judge=None, depth=0):
        """Calibrate on ordinary target queries. Controls the false-answer rate for the same
        kind of queries once their supporting documents are gone.

        depth=0 needs no labels. With depth=J, judge(query, doc_index) -> bool is asked about
        at most the first J results of each query, which gives a less cautious threshold.
        """
        queries = list(queries)
        if depth and judge is None:
            raise ValueError("depth > 0 needs a judge function")
        ids, sc = self.index.search(queries, depth=min(depth + 1, len(self.docs)))
        rel = [(lambda d, q=q: bool(judge(q, d))) for q in queries]
        self.threshold = partial_deletion_threshold(
            list(zip(ids, sc)), rel, alpha, depth, norms=self.index.query_norm(queries))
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
        return self.threshold

    def decide(self, query, k=5):
        ids, score = self._score([query])
        s = float(score[0])
        return Decision(s > self.threshold, s, self.threshold, [int(i) for i in ids[0][:k]])
