"""Pseudo-queries for deletion self-calibration. Uses documents only, never labels."""
from __future__ import annotations

import re

import numpy as np

KINDS = ("title", "sentence", "keywords")
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"(?u)\b\w\w+\b")


def make_pseudo_query(title, text, kind, length, rng, idf=None):
    """Turn one document into a query of about `length` words.

    title: the title (falls back to a sentence when there is none).
    sentence: a contiguous window starting at a random sentence.
    keywords: words sampled from the document with probability proportional to IDF.
    """
    if kind == "title" and title.strip():
        return title.strip()
    words = _WORD.findall(text or title)
    if not words:
        return title
    if kind == "keywords":
        uniq = sorted({w.lower() for w in words})
        p = np.array([idf(w) if idf else 1.0 for w in uniq], float)
        ok = int((p > 0).sum())
        if ok == 0:
            return " ".join(uniq[:length])
        return " ".join(rng.choice(uniq, size=min(length, ok), replace=False, p=p / p.sum()))
    sents = [s for s in _SENT.split(text or title) if s.strip()]
    start = int(rng.integers(len(sents)))
    return " ".join(" ".join(sents[start:]).split()[:length])
