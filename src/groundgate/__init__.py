"""groundgate: decide whether retrieval found enough support to answer."""
from .conformal import conformal_threshold, weighted_conformal_threshold
from .gate import Decision, GroundGate
from .retrieval import BM25Index, TfidfIndex

__all__ = ["BM25Index", "TfidfIndex", "GroundGate", "Decision",
           "conformal_threshold", "weighted_conformal_threshold"]
__version__ = "0.1.0"
