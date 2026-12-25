"""groundgate: decide whether retrieval found enough support to answer."""
from .conformal import conformal_threshold, weighted_conformal_threshold
from .gate import Decision, GroundGate
from .prefix import lazy_threshold, partial_deletion_score, partial_deletion_threshold
from .retrieval import BM25Index, TfidfIndex

__all__ = ["BM25Index", "TfidfIndex", "GroundGate", "Decision",
           "conformal_threshold", "weighted_conformal_threshold",
           "lazy_threshold", "partial_deletion_score", "partial_deletion_threshold"]
__version__ = "0.1.0"
