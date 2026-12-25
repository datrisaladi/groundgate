"""Demo service: uvicorn groundgate.api:app"""
import math

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .gate import GroundGate

app = FastAPI(title="groundgate demo")


class Request(BaseModel):
    docs: list[str] = Field(min_length=3, max_length=5000)
    query: str = Field(min_length=1, max_length=5000)
    alpha: float = Field(0.1, gt=0, lt=1)
    k: int = Field(5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/decide")
def decide(r: Request):
    gate = GroundGate(r.docs)
    gate.self_calibrate(alpha=r.alpha)
    d = gate.decide(r.query, r.k)
    return {"answer": d.answer, "score": d.score, "doc_ids": d.doc_ids,
            "threshold": d.threshold if math.isfinite(d.threshold) else None,
            "note": "label-free calibration: no formal guarantee"}
