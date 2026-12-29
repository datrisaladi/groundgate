import pytest
from fastapi.testclient import TestClient

from groundgate.gate import GroundGate
from groundgate.api import app


def test_batch_service_matches_single_requests():
    client = TestClient(app)
    data = {"docs": ["dog and cat", "yellow bird", "blue fish"], "alpha": 0.4}
    queries = ["dog", "fish", "unrelated"]
    batch = client.post("/decide/batch", json=dict(data, queries=queries))
    assert batch.status_code == 200
    assert batch.json() == [client.post("/decide", json=dict(data, query=q)).json() for q in queries]
    assert client.post("/decide/batch", json=dict(data, queries=[""])).status_code == 422
    calibrated = client.post("/decide/batch", json=dict(data, queries=queries,
                                                       unsupported_queries=["unseen"] * 10))
    assert [d["answer"] for d in calibrated.json()] == [True, True, False]
    assert "supplied" in calibrated.json()[0]["note"]


def test_batch_preserves_order_and_breaks_cutoff_ties():
    gate = GroundGate(["identical text"] * 35)
    gate.calibrate(["unknown"] * 20)
    queries = ["text", "unknown", "text"]
    answers = gate.decide_many(iter(queries), 15)
    assert answers == [gate.decide(q, 15) for q in queries]
    assert answers[0].doc_ids == list(range(15))
    assert [d.answer for d in answers] == [True, False, True]
    assert gate.decide_many([]) == []
    with pytest.raises(ValueError):
        gate.decide("text", 0)


def test_judge_cost_and_validation():
    gate = GroundGate(["dog", "cat", "bird"])
    calls = []

    def judge(query, doc):
        calls.append(doc)
        return False

    for options in (dict(depth=2, budget=1), dict(budget=-1), dict(budget=0.5), dict(alpha=1)):
        with pytest.raises(ValueError):
            gate.calibrate_from_queries(["dog"] * 20, judge=judge, **options)
    assert not calls
    gate.calibrate_from_queries(["dog"] * 20, judge=judge, budget=1)
    assert len(calls) == gate.judgements == 1
    gate.calibrate_from_queries(["dog"] * 20, judge=judge, depth=2)
    assert gate.judgements == 20
    gate.calibrate_from_queries(["cat"] * 20)
    assert gate.judgements == 0
