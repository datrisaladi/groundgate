import numpy as np
import pytest

from groundgate import GroundGate
from groundgate.conformal import conformal_threshold
from groundgate.prefix import mean5, partial_deletion_score, partial_deletion_threshold, top1


def ranking(rng, n=40):
    return rng.permutation(n), np.sort(rng.gamma(2, size=n))[::-1]


@pytest.mark.parametrize("g", [top1, mean5])
def test_partial_deletion_is_an_upper_bound_and_tightens_with_depth(g):
    rng = np.random.default_rng(0)
    for _ in range(500):
        ids, s = ranking(rng)
        rel = set(rng.choice(40, rng.integers(0, 9), replace=False).tolist())
        full = partial_deletion_score(ids, s, rel, 40, g)[0]
        by_depth = [partial_deletion_score(ids, s, rel, d, g)[0] for d in range(12)]
        assert min(by_depth) >= full - 1e-12
        assert np.all(np.diff(by_depth) <= 1e-12)


def test_missed_relevant_documents_stay_safe_but_false_positives_do_not():
    ids, s = np.arange(14), np.linspace(1, 0.1, 14)
    full = partial_deletion_score(ids, s, {0, 1}, 5)[0]
    assert partial_deletion_score(ids, s, {0}, 5)[0] >= full
    assert partial_deletion_score(ids, s, {0, 1, 2}, 5)[0] < full


def test_early_stop_is_exact_for_top1():
    rng = np.random.default_rng(1)
    for _ in range(300):
        ids, s = ranking(rng)
        rel = set(rng.choice(40, 5, replace=False).tolist())
        a, used = partial_deletion_score(ids, s, rel, 10, top1, stop_early=True)
        assert a == partial_deletion_score(ids, s, rel, 10, top1)[0] and used <= 10


@pytest.mark.parametrize("depth", [0, 1, 3])
def test_false_answer_rate_is_controlled(depth):
    rng, far = np.random.default_rng(2), []
    for _ in range(400):
        rk = [ranking(rng, 30) for _ in range(80)]
        rel = [set(i[:rng.integers(0, 4)].tolist()) for i, _ in rk]
        t = partial_deletion_threshold(rk[:40], rel[:40], 0.1, depth)
        far.append(np.mean([partial_deletion_score(i, s, r, 30)[0] > t for (i, s), r in zip(rk[40:], rel[40:])]))
    assert np.mean(far) <= 0.1 + 3 * np.std(far) / 20


def test_gate_api():
    docs = [f"topic{i} word{i} shared text number {i}" for i in range(30)]
    gate = GroundGate(docs)
    qs = [f"topic{i} word{i}" for i in range(20)]
    free = gate.calibrate_from_queries(qs, alpha=0.1)
    judged = gate.calibrate_from_queries(qs, alpha=0.1, judge=lambda q, d: q.split()[0] == f"topic{d}", depth=1)
    assert judged < free < np.inf
    assert gate.decide("topic25 word25").answer
    with pytest.raises(ValueError):
        gate.calibrate_from_queries(qs, depth=1)
    assert conformal_threshold([1.0], 0.1) == np.inf
