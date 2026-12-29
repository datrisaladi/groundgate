"""Demo service: uvicorn groundgate.api:app"""
import math
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .gate import GroundGate

app = FastAPI(title="groundgate demo")


class Corpus(BaseModel):
    docs: list[str] = Field(min_length=3, max_length=5000)
    alpha: float = Field(0.1, gt=0, lt=1)
    k: int = Field(5, ge=1, le=10)


Query = Annotated[str, Field(min_length=1, max_length=5000)]


class Request(Corpus):
    query: Query


class BatchRequest(Corpus):
    queries: list[Query] = Field(min_length=1, max_length=128)
    unsupported_queries: list[Query] | None = Field(None, min_length=1, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/decide")
def decide(r: Request):
    return _decisions(r, [r.query])[0]


@app.post("/decide/batch")
def decide_batch(r: BatchRequest):
    return _decisions(r, r.queries)


def _decisions(r, queries):
    try:
        gate = GroundGate(r.docs)
    except ValueError as exc:
        raise HTTPException(422, "documents must contain indexable terms") from exc
    if isinstance(r, BatchRequest) and r.unsupported_queries is not None:
        gate.calibrate(r.unsupported_queries, alpha=r.alpha)
        note = "calibrated on supplied unsupported queries; assumes exchangeable unsupported queries"
    else:
        gate.self_calibrate(alpha=r.alpha)
        note = "label-free calibration: no formal guarantee"
    return [_response(d, note) for d in gate.decide_many(queries, r.k)]


def _response(d, note):
    return {"answer": d.answer, "score": d.score, "doc_ids": d.doc_ids,
            "threshold": d.threshold if math.isfinite(d.threshold) else None,
            "note": note}
