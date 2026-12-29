"""Sparse BM25 and TF-IDF cosine retrieval on scipy matrices."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer


class _SparseIndex:
    """Shared plumbing: subclasses set self.W, a term-by-document weight matrix."""

    def __init__(self, texts):
        self.vec = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b\w\w+\b",
                                   dtype=np.float32)
        tf = self.vec.fit_transform(texts).tocsr()
        self.n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.W = self._weights(tf).T.tocsr()

    def _weights(self, tf):
        raise NotImplementedError

    def _query_matrix(self, queries):
        return self.vec.transform(queries).tocsr()

    def search(self, queries, depth=100, batch=64):
        """Return (doc_ids, scores), both (n_queries, depth), sorted by falling score.

        Ties break on document position. Slots with no matching term score 0.
        """
        if depth < 1 or batch < 1:
            raise ValueError("depth and batch must be positive")
        depth = min(depth, self.n_docs)
        Q = self._query_matrix(queries)
        ids = np.zeros((Q.shape[0], depth), dtype=np.int32)
        scores = np.zeros((Q.shape[0], depth), dtype=np.float32)
        for s in range(0, Q.shape[0], batch):
            dense = (Q[s:s + batch] @ self.W).toarray()
            for i, row in enumerate(dense):
                # Partition alone can select arbitrary members of a tie at the cutoff.
                cutoff = np.partition(row, len(row) - depth)[len(row) - depth]
                above = np.flatnonzero(row > cutoff)
                tied = np.flatnonzero(row == cutoff)[:depth - len(above)]
                part = np.concatenate((above, tied))
                order = part[np.lexsort((part, -row[part]))]
                ids[s + i], scores[s + i] = order, row[order]
        return ids, scores

    def query_norm(self, queries):
        """Sum of IDF over distinct query terms. Terms the corpus has never seen count at
        the maximum IDF, so a query made mostly of unknown words gets a low score."""
        analyse, vocab, top = self.vec.build_analyzer(), self.vec.vocabulary_, float(self.idf.max())
        return np.array([max(sum(float(self.idf[vocab[t]]) if t in vocab else top
                                 for t in sorted(set(analyse(q)))), 1e-6) for q in queries])


class BM25Index(_SparseIndex):
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        super().__init__(texts)

    def _weights(self, tf):
        length = np.asarray(tf.sum(1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * length / max(length.mean(), 1e-9))
        out = tf.copy()
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        out.data = (tf.data * (self.k1 + 1) / (tf.data + norm[rows])
                    * self.idf[tf.indices]).astype(np.float32)
        return out


class TfidfIndex(_SparseIndex):
    @staticmethod
    def _l2(m):
        n = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
        return (sp.diags(1 / np.maximum(n, 1e-9).astype(np.float32)) @ m).tocsr()

    def _tfidf(self, tf):
        m = tf.copy()
        m.data = (1 + np.log(m.data)) * self.idf[m.indices]
        return self._l2(m)

    def _weights(self, tf):
        return self._tfidf(tf)

    def _query_matrix(self, queries):
        return self._tfidf(self.vec.transform(queries).tocsr())


def drop_docs(ids, scores, remove, keep):
    """Delete the documents in `remove` from one ranking and return its first `keep` rows."""
    mask = ~np.isin(ids, list(remove)) if len(remove) else np.ones(len(ids), bool)
    i, s = ids[mask][:keep], scores[mask][:keep]
    if len(i) < keep:
        raise ValueError("ranking too shallow: search deeper before deleting documents")
    return i, s
