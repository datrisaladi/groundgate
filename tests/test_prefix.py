import numpy as np
import pytest

from groundgate import GroundGate
from groundgate.conformal import conformal_threshold
from groundgate.prefix import lazy_threshold, mean5, partial_deletion_score, partial_deletion_threshold, top1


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
    asked = []
    lazy = gate.calibrate_from_queries(qs, judge=lambda q, d: asked.append(d) or q.split()[0] == f"topic{d}")
    assert lazy == pytest.approx(judged) and len(asked) == gate.judgements
    assert gate.calibrate_from_queries(qs, judge=lambda q, d: q.split()[0] == f"topic{d}", budget=1) >= lazy
    with pytest.raises(ValueError):
        gate.calibrate_from_queries(qs, depth=1)
    assert conformal_threshold([1.0], 0.1) == np.inf


@pytest.mark.parametrize("g", [top1, mean5])
def test_lazy_judging_equals_full_judging_and_any_budget_is_safe(g):
    rng = np.random.default_rng(3)
    for _ in range(60):
        rk = [ranking(rng) for _ in range(50)]
        rel = [set(rng.choice(i[:8], rng.integers(0, 4), replace=False).tolist()) for i, _ in rk]
        z = rng.uniform(1, 2, 50)
        full = partial_deletion_threshold(rk, rel, 0.1, 30, g, z)
        t, used = lazy_threshold(rk, rel, 0.1, g, z)
        assert t == pytest.approx(full, abs=1e-12) and used < 50 * (1 if g is top1 else 5)
        previous = np.inf
        for b in (0, 2, 5, 10):
            tb, ub = lazy_threshold(rk, rel, 0.1, g, z, budget=b)
            assert ub <= b and full - 1e-12 <= tb <= previous + 1e-12
            previous = tb
        assert lazy_threshold(rk, rel, 0.1, g, z, budget=0)[0] == pytest.approx(
            partial_deletion_threshold(rk, rel, 0.1, 0, g, z))
    assert lazy_threshold(rk[:5], rel[:5], 0.1)[0] == np.inf


def test_threshold_reads_as_many_scores_as_g_needs():
    rk = [(np.arange(12), np.linspace(1, 0.1, 12))] * 20
    assert partial_deletion_threshold(rk, [set()] * 20, 0.1, g=mean5) == pytest.approx(np.linspace(1, 0.1, 12)[:5].mean())
