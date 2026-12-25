"""Scores computed from a ranking. Larger means better supported."""
from __future__ import annotations

import numpy as np

SCORES = ("top1", "margin", "norm_top1", "logistic")


def simple_scores(top, qnorm):
    """top: (n, >=10) sorted scores; qnorm: IDF mass of each query."""
    return {"top1": top[:, 0], "margin": top[:, 0] - top[:, 1], "norm_top1": top[:, 0] / qnorm}


def scale_free_features(top, qnorm):
    """Ratios that do not change if every retrieval score is multiplied by a constant,
    plus the IDF-normalised top score."""
    t = np.maximum(top[:, :1], 1e-9)
    r = top[:, :10] / t
    p = r / np.maximum(r.sum(1, keepdims=True), 1e-9)  # all-zero rankings stay zero
    ent = -(p * np.log(np.maximum(p, 1e-12))).sum(1)
    return np.column_stack([r[:, 1], r[:, 4], r[:, 9], r.std(1), ent, top[:, 0] / qnorm])
