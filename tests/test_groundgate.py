import numpy as np
import pytest
from fastapi.testclient import TestClient

from groundgate import (BM25Index, GroundGate, TfidfIndex, conformal_threshold,
                        weighted_conformal_threshold)
from groundgate.api import app
from groundgate.cli import main
from groundgate.pseudo import KINDS, make_pseudo_query
from groundgate.retrieval import drop_docs
from groundgate.scores import scale_free_features

DOCS = ["Aspirin lowers fever and reduces pain in adults.",
        "The Nile river flows north through Egypt to the sea.",
        "Conformal prediction gives finite sample coverage guarantees.",
        "Bread dough needs yeast, flour, water and salt.",
        "Glaciers carve valleys as the ice moves downhill."]


def test_threshold_is_the_right_order_statistic():
    assert conformal_threshold(np.arange(1, 100), 0.1) == 90  # ceil(0.9 * 100)
    assert conformal_threshold(np.arange(10), 0.05) == np.inf  # too few points


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_coverage_holds_under_exchangeability(alpha):
    rng, n = np.random.default_rng(0), 60
    far = [(rng.gamma(2, size=200) > conformal_threshold(rng.gamma(2, size=n), alpha)).mean()
           for _ in range(4000)]
    assert np.mean(far) <= alpha + 0.004
    assert np.mean(far) >= alpha - 1 / (n + 1) - 0.004


def test_coverage_breaks_under_shift():
    rng = np.random.default_rng(0)
    assert (rng.normal(1, 1, 5000) > conformal_threshold(rng.normal(0, 1, 5000), 0.1)).mean() > 0.3


def test_weighted_reduces_to_unweighted_and_repairs_known_shift():
    rng = np.random.default_rng(1)
    s = rng.normal(size=99)
    assert weighted_conformal_threshold(s, np.ones(99), 1.0, 0.1)[0] == conformal_threshold(s, 0.1)
    x, xt = rng.normal(0, 1, 4000), rng.normal(0.7, 1, 4000)
    ratio = lambda v: np.exp(0.7 * v - 0.245)  # noqa: E731
    assert (xt > weighted_conformal_threshold(x, ratio(x), ratio(xt), 0.1)).mean() < 0.13


@pytest.mark.parametrize("cls", [BM25Index, TfidfIndex])
def test_retrieval_order_and_deletion(cls):
    ids, sc = cls(DOCS).search(["yeast bread dough"], depth=5)
    assert ids[0, 0] == 3 and np.all(np.diff(sc[0]) <= 0)
    assert 3 not in drop_docs(ids[0], sc[0], [3], 3)[0]
    with pytest.raises(ValueError):
        drop_docs(ids[0], sc[0], [3], 5)


def test_bm25_matches_hand_computation():
    idx = BM25Index(["cat dog", "cat cat", "bird fish"])
    idf = np.log(1 + (3 - 2 + 0.5) / 2.5)
    assert idx.search(["cat"], 3)[1][0, 0] == pytest.approx(idf * 2 * 2.2 / 3.2, rel=1e-5)


def test_features_are_scale_free():
    top = np.sort(np.random.default_rng(0).random((4, 10)))[:, ::-1]
    assert np.allclose(scale_free_features(top, np.ones(4))[:, :5],
                       scale_free_features(7 * top, np.ones(4))[:, :5])


@pytest.mark.parametrize("kind", KINDS)
def test_pseudo_queries(kind):
    q = make_pseudo_query("A title", "One two three. Four five six seven.", kind, 3,
                          np.random.default_rng(0))
    assert q == "A title" if kind == "title" else len(q.split()) == 3


def test_gate_abstains_until_calibrated_then_decides():
    g = GroundGate(DOCS)
    assert not g.decide("yeast bread dough").answer
    g.calibrate(["quantum gravity strings", "river bank interest rates", "salt mining tax"] * 4, 0.2)
    assert g.decide("yeast bread dough").answer
    assert not g.decide("premier league football scores").answer


def test_cli_and_api(tmp_path, capsys):
    f = tmp_path / "docs.txt"
    f.write_text("\n".join(DOCS), encoding="utf-8")
    assert main([str(f), "premier league football scores", "--alpha", "0.3"]) == 0
    assert "ABSTAIN" in capsys.readouterr().out
    c = TestClient(app)
    r = c.post("/decide", json={"docs": DOCS, "query": "football scores", "alpha": 0.3})
    assert r.status_code == 200 and r.json()["answer"] is False
    assert c.post("/decide", json={"docs": ["a"], "query": "x"}).status_code == 422
