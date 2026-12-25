"""Finite-sample thresholds for the rule "answer when score > threshold"."""
from __future__ import annotations

import numpy as np


def conformal_threshold(unsupported_scores, alpha):
    """ceil((1-alpha)(n+1))-th smallest unsupported score, or +inf when n is too small.

    If a new unsupported score is exchangeable with the calibration ones,
    P(score > threshold) <= alpha, on average over calibration draws.
    """
    s = np.sort(np.asarray(unsupported_scores, float))
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    k = int(np.ceil((1 - alpha) * (len(s) + 1) - 1e-12))
    return float(s[k - 1]) if k <= len(s) else float("inf")


def weighted_conformal_threshold(scores, weights, test_weights, alpha):
    """Weighted split conformal (Tibshirani et al., 2019), one threshold per test point.

    Valid under covariate shift with the true likelihood ratio as weights. Estimated
    weights, or a change in score given covariates, void that guarantee.
    """
    s, w = np.asarray(scores, float), np.asarray(weights, float)
    order = np.argsort(s)
    s, cum = s[order], np.cumsum(w[order])
    tw = np.atleast_1d(np.asarray(test_weights, float))
    need = (1 - alpha) * (cum[-1] + tw)
    idx = np.searchsorted(cum, need - 1e-12, side="left")
    return np.where(idx < len(s), s[np.minimum(idx, len(s) - 1)], np.inf)
