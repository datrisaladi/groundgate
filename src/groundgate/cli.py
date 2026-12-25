"""groundgate DOCS.txt "question": one document per line, label-free calibration."""
import argparse

from .gate import GroundGate


def main(argv=None):
    p = argparse.ArgumentParser(prog="groundgate", description=__doc__)
    p.add_argument("docs", help="UTF-8 text file with one document per line")
    p.add_argument("query")
    p.add_argument("--alpha", type=float, default=0.1, help="target false-answer rate")
    p.add_argument("-k", type=int, default=5)
    a = p.parse_args(argv)
    with open(a.docs, encoding="utf-8") as f:
        docs = [x.strip() for x in f if x.strip()]
    gate = GroundGate(docs)
    gate.self_calibrate(alpha=a.alpha)
    d = gate.decide(a.query, a.k)
    print(f"{'ANSWER' if d.answer else 'ABSTAIN'}  score={d.score:.3f}  threshold={d.threshold:.3f}")
    for i in d.doc_ids:
        print(f"  [{i}] {docs[i][:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
