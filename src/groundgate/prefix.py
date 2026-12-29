"""Partial-deletion calibration: safe thresholds from unlabelled or lightly judged queries.

Let g be a score that never rises when documents are deleted from a ranking (any
coordinate-wise non-decreasing function of the sorted scores, optionally divided by a
constant that depends only on the query). Let R be all documents relevant to a query and
D any subset of R. Deleting D leaves a score at least as large as deleting R, so

    score(delete R) <= score(delete D).

A split conformal threshold computed on score(delete D) therefore also bounds
P(score(delete R) > threshold) by alpha when calibration and future queries are
exchangeable. With D empty no labels are needed. With D = "relevant documents among the
first J results" each query costs at most J relevance judgements. A relevant document the
judge misses only makes the threshold more cautious; a wrong "relevant" can break it.
"""
from __future__ import annotations

import heapq

import numpy as np

from .conformal import conformal_threshold


def top1(scores):
    return float(scores[0])


def mean5(scores):
    return float(np.mean(scores[:5]))


WIDTH = {top1: 1, mean5: 5}  # how many of the leading scores each function reads


def partial_deletion_score(ids, scores, relevant, depth, g=top1, keep=10, stop_early=False):
    """Return (score after deleting judged-relevant documents, judgements used).

    relevant: a set of ids, or a function id -> bool (a person, or a model you trust).
    depth: how many results may be judged. 0 needs no judgements.
    stop_early: stop at the first irrelevant result; exact for g = top1 only.
    """
    is_rel = relevant if callable(relevant) else relevant.__contains__
    drop, used = set(), 0
    for d in list(ids[:depth]):
        used += 1
        if is_rel(int(d)):
            drop.add(int(d))
        elif stop_early:
            break
    left = [s for d, s in zip(ids, scores) if int(d) not in drop][:keep]
    if len(left) < min(keep, len(scores)):
        raise ValueError("ranking too shallow for this depth")
    return g(left), used


def partial_deletion_threshold(rankings, relevant, alpha, depth=0, g=top1, norms=None, keep=None):
    """Threshold from calibration rankings [(ids, scores), ...]; relevant[i] judges query i."""
    keep = keep or WIDTH.get(g, 10)
    norms = np.ones(len(rankings)) if norms is None else np.asarray(norms, float)
    s = [partial_deletion_score(i, sc, r, depth, g, keep, g is top1)[0]
         for (i, sc), r in zip(rankings, relevant)]
    return conformal_threshold(np.asarray(s) / norms, alpha)


def lazy_threshold(rankings, relevant, alpha, g=top1, norms=None, budget=None):
    """The fully judged threshold, judging only where it can matter. Returns (threshold, judgements).

    Only an upper order statistic is needed. So judge the query with the largest current
    bound, lower its bound when a result is relevant, and stop when enough of the largest
    values are exact. If a budget runs out first, the threshold is larger but still valid.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("budget must be a non-negative integer")
    n = len(rankings)
    k = int(np.ceil((1 - alpha) * (n + 1) - 1e-12))
    if k > n:
        return float("inf"), 0
    norms = np.ones(n) if norms is None else np.asarray(norms, float)
    width, need, used = WIDTH[g], n - k + 1, 0
    judge = [r if callable(r) else r.__contains__ for r in relevant]
    lead = [list(range(width)) for _ in range(n)]  # positions of the leading undeleted results
    after = [width] * n
    checked = [0] * n  # how many of them are known to be irrelevant

    def bound(i):
        return g([rankings[i][1][j] for j in lead[i]]) / norms[i]

    heap = [(-bound(i), i) for i in range(n)]
    heapq.heapify(heap)
    settled = 0
    while True:
        value, i = heapq.heappop(heap)
        if checked[i] == width or used == budget:
            settled += 1
            if settled == need:
                return -value, used
            continue
        used += 1
        j = lead[i][checked[i]]
        if judge[i](int(rankings[i][0][j])):
            if after[i] >= len(rankings[i][0]):
                raise ValueError("ranking too shallow")
            lead[i].pop(checked[i])
            lead[i].append(after[i])
            after[i] += 1
            value = -bound(i)
        else:
            checked[i] += 1
        heapq.heappush(heap, (value, i))
