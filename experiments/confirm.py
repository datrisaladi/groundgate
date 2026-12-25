"""Confirmatory study of partial-deletion calibration (see docs/protocol.md).

python experiments/confirm.py features lexical   # then: features dense
python experiments/confirm.py evaluate
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import gc
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from groundgate.conformal import conformal_threshold  # noqa: E402
from groundgate.prefix import mean5, partial_deletion_score, top1  # noqa: E402
from groundgate.retrieval import BM25Index, TfidfIndex, drop_docs  # noqa: E402

DEV = ["scifact", "nfcorpus", "arguana", "fiqa"]
FORUMS = ["android", "physics", "programmers", "mathematica"]
HELD = ["scidocs"] + FORUMS
CACHE, RES = ROOT / "data" / "features", ROOT / "results"
DEPTHS, ALPHAS, SPLITS, SEED = (0, 1, 3, 5), (0.05, 0.1, 0.2), 200, 20261225
MODEL, REV = "sentence-transformers/all-MiniLM-L6-v2", None


class Dense:
    """Cosine similarity of MiniLM embeddings; no query-only constant is needed."""

    model = None

    def __init__(self, texts, cache=None):
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(3)
        if Dense.model is None:
            Dense.model = SentenceTransformer(MODEL, device="cpu", local_files_only=True,
                                              model_kwargs={"use_safetensors": True})
            Dense.model.max_seq_length = 128
        parts = []
        for a in range(0, len(texts), 1024):  # saved piece by piece, so a stopped run can resume
            f = cache / f"{a}.npy" if cache else None
            if f is not None and f.exists():
                parts.append(np.load(f))
                continue
            parts.append(self.encode([t[:1200] for t in texts[a:a + 1024]]))
            if f is not None:
                cache.mkdir(parents=True, exist_ok=True)
                np.save(f.with_suffix(".tmp.npy"), parts[-1])
                f.with_suffix(".tmp.npy").replace(f)
        self.E = np.vstack(parts)
        self.n_docs = len(texts)

    def encode(self, texts):
        return Dense.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def search(self, queries, depth):
        ids, sc = [], []
        Q = self.encode([q[:1200] for q in queries])
        for a in range(0, len(Q), 128):
            S = Q[a:a + 128] @ self.E.T
            top = np.argpartition(-S, depth, axis=1)[:, :depth]
            v = np.take_along_axis(S, top, 1)
            o = np.argsort(-v, axis=1, kind="stable")
            ids.append(np.take_along_axis(top, o, 1))
            sc.append(np.take_along_axis(v, o, 1))
        return np.vstack(ids), np.vstack(sc)

    def query_norm(self, queries):
        return np.ones(len(queries))


KINDS = {"bm25": BM25Index, "tfidf": TfidfIndex, "dense": Dense}


def load(name):
    import run
    titles, texts, qs, rel, sd = run.load(name)
    if name in HELD:  # a query that is itself a document must not retrieve itself
        d = run.fetch(name)
        pos = {json.loads(x)["_id"]: i for i, x in enumerate(open(d / "corpus.jsonl", encoding="utf-8"))}
        q = pd.read_csv(d / "test.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
        qids = sorted({a for a, b, s in q.itertuples(index=False) if s > 0 and b in pos})
        assert len(qids) == len(qs)
        sd = [{pos[x]} if x in pos else set() for x in qids]
        rel = [r - s for r, s in zip(rel, sd)]
    return titles, texts, qs, rel, sd


def features(job):
    name, kinds = job
    from groundgate.pseudo import make_pseudo_query
    titles, texts, qs, rel, sd = load(name)
    full = [f"{t} {x}" for t, x in zip(titles, texts)]
    depth = max(len(r | s) for r, s in zip(rel, sd)) + 12
    foreign = [q for f in FORUMS if f != name for q in load(f)[2]] if name in FORUMS else []
    CACHE.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        out = CACHE / f"{name}_{kind}.npz"
        if out.exists():
            continue
        t0 = time.time()
        ix = Dense(full, ROOT / "data" / "emb" / name) if kind == "dense" else KINDS[kind](full)
        ids, sc = ix.search(qs, depth)
        z = ix.query_norm(qs)
        rk = [drop_docs(i, s, d, len(i) - len(d)) for i, s, d in zip(ids, sc, sd)]
        o = {"z": z, "sup": np.array([bool(set(i[:10].tolist()) & r) for (i, _), r in zip(rk, rel)])}
        for gn, g, keep in (("top1", top1, 1), ("mean5", mean5, 5)):
            for J in DEPTHS:
                o[f"{gn}_{J}"] = np.array([partial_deletion_score(i, s, r, J, g, keep)[0] for (i, s), r in zip(rk, rel)])
            o[f"{gn}_full"] = np.array([partial_deletion_score(i, s, r, len(i), g, keep)[0] for (i, s), r in zip(rk, rel)])
        o["stop"] = np.array([next((j + 1 for j, d in enumerate(i) if int(d) not in r), len(i)) for (i, _), r in zip(rk, rel)])
        w = min(60, min(len(i) for i, _ in rk))  # the leading results, for lazy judging
        o["lead_s"] = np.array([s[:w] for _, s in rk])
        o["lead_r"] = np.array([[int(d) in r for d in i[:w]] for (i, _), r in zip(rk, rel)])
        if foreign:
            fs = ix.search(foreign, 10)[1]
            o["foreign_top1"], o["foreign_mean5"], o["foreign_z"] = fs[:, 0], fs[:, :5].mean(1), ix.query_norm(foreign)
        if kind != "dense":
            rng = np.random.default_rng(SEED)
            src = rng.choice(len(texts), 400, replace=False)
            lens = rng.choice([len(q.split()) for q in qs], 400)
            pq = [make_pseudo_query(titles[d], texts[d], "sentence", int(m), rng) for d, m in zip(src, lens)]
            pi, ps = ix.search(pq, 12)
            o["pseudo_top1"] = np.array([drop_docs(i, s, [d], 1)[1][0] for i, s, d in zip(pi, ps, src)])
            o["pseudo_mean5"] = np.array([drop_docs(i, s, [d], 5)[1].mean() for i, s, d in zip(pi, ps, src)])
            o["pseudo_z"] = ix.query_norm(pq)
        np.savez(out, n_docs=len(texts), **o)
        print(f"[{time.strftime('%H:%M:%S')}] {name} {kind}: {len(texts)} docs, {len(qs)} queries, {time.time() - t0:.0f}s", flush=True)
        del ix
        gc.collect()


def variants(kind):
    return [("top1", False), ("mean5", False)] + ([("top1", True)] if kind != "dense" else [])


def evaluate():
    rows, raw = [], {}
    for p in sorted(CACHE.glob("*.npz")):
        name, kind = p.stem.rsplit("_", 1)
        raw[name, kind] = dict(np.load(p))
    for (name, kind), f in raw.items():
        n = len(f["sup"])
        for g, normed in variants(kind):
            div = lambda a, z: a / z if normed else a  # noqa: E731
            S = {J: div(f[f"{g}_{J}"], f["z"]) for J in DEPTHS}
            full = div(f[f"{g}_full"], f["z"])
            foreign = div(f[f"foreign_{g}"], f["foreign_z"]) if f"foreign_{g}" in f else None
            for a in ALPHAS:
                fixed = {f"moved:{d}": conformal_threshold(div(raw[d, kind][f"{g}_full"], raw[d, kind]["z"]), a)
                         for d in DEV if d != name and (d, kind) in raw}
                if f"pseudo_{g}" in f:
                    fixed["pseudo"] = conformal_threshold(div(f[f"pseudo_{g}"], f["pseudo_z"]), a)
                acc = {}
                for s in range(SPLITS):
                    q = np.random.default_rng([SEED, s]).permutation(n)
                    ca, te = q[:n // 2], q[n // 2:]
                    th = dict(fixed)
                    th["full:all"] = conformal_threshold(full[ca], a)
                    th["J0:all"] = conformal_threshold(S[0][ca], a)
                    for m in (20, 50):
                        th[f"full:{m}"] = conformal_threshold(full[ca[:m]], a)
                        for J in DEPTHS:
                            th[f"J{J}:{m}"] = conformal_threshold(S[J][ca[:m]], a)
                    sup = f["sup"][te]
                    for m, t in th.items():
                        acc.setdefault(m, []).append(((full[te] > t).mean(), (S[0][te] > t)[sup].mean(),
                                                      (foreign > t).mean() if foreign is not None else np.nan))
                for m, v in acc.items():
                    v = np.array(v)
                    rows.append(dict(corpus=name, held_out=name in HELD, retriever=kind, score=("norm_" if normed else "") + g,
                                     alpha=a, method=m, far=v[:, 0].mean(), far_sd=v[:, 0].std(ddof=1),
                                     far_p95=np.quantile(v[:, 0], 0.95), coverage=v[:, 1].mean(),
                                     coverage_sd=v[:, 1].std(ddof=1), foreign_far=v[:, 2].mean()))
    df = pd.DataFrame(rows)
    df.round(5).to_csv(RES / "confirm.csv", index=False)
    info = [dict(corpus=n, retriever=k, held_out=n in HELD, docs=int(f["n_docs"]), queries=len(f["sup"]),
                 supported_at_10=float(f["sup"].mean()), judgements_to_first_irrelevant=float(f["stop"].mean()),
                 judgements_p95=float(np.quantile(f["stop"], 0.95)), top1_relevant=float((f["stop"] > 1).mean()))
            for (n, k), f in raw.items()]
    pd.DataFrame(info).round(4).to_csv(RES / "confirm_corpora.csv", index=False)
    print(pd.DataFrame(info).round(3).to_string(index=False))
    x = df[df.alpha == 0.1]
    for held in (True, False):
        y = x[x.held_out == held].copy()
        y["method"] = y.method.str.replace(r"moved:.*", "moved", regex=True)
        print("\nHELD-OUT" if held else "\nDEVELOPMENT")
        print(y.groupby(["retriever", "score", "method"]).agg(far=("far", "mean"), worst=("far", "max"), sd=("far_sd", "mean"),
              cov=("coverage", "mean"), foreign=("foreign_far", "mean")).round(3).unstack(0).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "features":
        from download import fetch
        order = ["fiqa", "physics", "programmers", "scidocs", "android", "mathematica", "arguana", "scifact", "nfcorpus"]
        order = [d for d in order if d in sys.argv[3:]] or order
        for d in (FORUMS if set(order) & set(FORUMS) else []) + order:
            fetch(d)
        if sys.argv[2] == "lexical":
            with ProcessPoolExecutor(2) as pool:
                list(pool.map(features, [(d, ["bm25", "tfidf"]) for d in order]))
        else:
            for d in ["scidocs", "android", "mathematica", "programmers", "physics", "scifact", "nfcorpus", "arguana"]:
                if d in order:
                    features((d, ["dense"]))
    else:
        evaluate()
