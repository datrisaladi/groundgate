"""Reproduce every number and figure: python experiments/run.py

All design choices below (sizes, k, alpha, primary pseudo-query type) were fixed before
any result was looked at; nothing is tuned on test queries.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from download import fetch  # noqa: E402

from groundgate.conformal import conformal_threshold, weighted_conformal_threshold  # noqa: E402
from groundgate.pseudo import KINDS, make_pseudo_query  # noqa: E402
from groundgate.retrieval import BM25Index, TfidfIndex, drop_docs  # noqa: E402
from groundgate.scores import SCORES, scale_free_features, simple_scores  # noqa: E402

DATASETS = ["scifact", "nfcorpus", "arguana", "fiqa"]
RETRIEVERS = {"bm25": BM25Index, "tfidf": TfidfIndex}
ALPHAS, SPLITS, SEED = (0.05, 0.1, 0.2), 30, 20261225
N_PSEUDO, N_PSEUDO_USED, PRIMARY = 400, 300, "sentence"
FEW, BOOT, TOP = (10, 20, 50), 1000, 10
RES = ROOT / "results"


def plain(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


def load(name):
    d = fetch(name)
    ids, titles, texts = [], [], []
    with open(d / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["_id"])
            titles.append(r.get("title") or "")
            texts.append(r["text"])
    pos = {x: i for i, x in enumerate(ids)}
    rel = defaultdict(set)
    q = pd.read_csv(d / "test.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
    for a, b, s in q.itertuples(index=False):
        if s > 0 and b in pos:
            rel[a].add(pos[b])
    with open(d / "queries.jsonl", encoding="utf-8") as f:
        text = {r["_id"]: r["text"] for r in map(json.loads, f)}
    qids = sorted(rel)
    # ArguAna queries are corpus documents, and some occur again under another ID, so copies
    # are matched by text as well as by ID.
    self_doc = [set() for _ in qids]
    if name == "arguana":
        same = defaultdict(set)
        for i, t in enumerate(texts):
            same[plain(t)].add(i)
        self_doc = [same[plain(text[x])] | ({pos[x]} if x in pos else set()) for x in qids]
    return titles, texts, [text[x] for x in qids], [rel[x] - s for x, s in zip(qids, self_doc)], self_doc


def pack(top, qn, qlen):
    return {**simple_scores(top, qn), "X": scale_free_features(top, qn), "loglen": np.log1p(qlen)}


def featurise(name):
    titles, texts, qs, rel, self_doc = load(name)
    full = [f"{t} {x}" for t, x in zip(titles, texts)]
    qlen = np.array([len(q.split()) for q in qs])
    depth = max(len(r | s) for r, s in zip(rel, self_doc)) + TOP + 1
    out, stats = {}, {"docs": len(texts), "queries": len(qs), "median_query_words": float(np.median(qlen))}
    for rname, cls in RETRIEVERS.items():
        idx = cls(full)
        ids, sc = idx.search(qs, depth)
        norm = [drop_docs(i, s, sd, TOP) for i, s, sd in zip(ids, sc, self_doc)]
        gone = [drop_docs(i, s, sd | r, TOP) for i, s, sd, r in zip(ids, sc, self_doc, rel)]
        qn = idx.query_norm(qs)
        o = {"normal": pack(np.array([s for _, s in norm]), qn, qlen),
             "deleted": pack(np.array([s for _, s in gone]), qn, qlen), "pseudo": {}}
        for k in (5, 10):
            o[f"sup{k}"] = np.array([bool(set(i[:k].tolist()) & r) for (i, _), r in zip(norm, rel)])
            stats[f"{rname}_supported_at_{k}"] = float(o[f"sup{k}"].mean())
        vocab = idx.vec.vocabulary_

        def idf(w):
            return float(idx.idf[vocab[w]]) if w in vocab else 0.0
        for kind in KINDS:
            rng = np.random.default_rng(SEED)
            src = rng.choice(len(texts), N_PSEUDO, replace=False)
            lens = rng.choice(qlen, N_PSEUDO)  # unlabelled query lengths only
            pq = [make_pseudo_query(titles[d], texts[d], kind, int(m), rng, idf) for d, m in zip(src, lens)]
            pi, ps = idx.search(pq, TOP + 1)
            top = np.array([drop_docs(i, s, [d], TOP)[1] for i, s, d in zip(pi, ps, src)])
            o["pseudo"][kind] = pack(top, idx.query_norm(pq), np.array([len(q.split()) for q in pq]))
        out[rname] = o
        del idx
        gc.collect()
    print(f"[{time.strftime('%H:%M:%S')}] {name} {stats}", flush=True)
    return out, stats


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)


def score(p, name, model, ix=slice(None)):
    return model.decision_function(p["X"][ix]) if name == "logistic" else p[name][ix]


def experiment(feats):
    rows, aucs, hits = [], [], defaultdict(lambda: None)
    for ret in RETRIEVERS:
        for split in range(SPLITS):
            parts = {}
            for di, d in enumerate(DATASETS):
                n = len(feats[d][ret]["sup10"])
                parts[d] = np.array_split(np.random.default_rng([SEED, split, di]).permutation(n), 3)
            for S in DATASETS:
                fs, (tr, ca, _) = feats[S][ret], parts[S]
                pos = tr[fs["sup10"][tr]]
                model = fit(np.vstack([fs["normal"]["X"][pos], fs["deleted"]["X"][tr]]),
                            np.r_[np.ones(len(pos)), np.zeros(len(tr))])
                for T in DATASETS:
                    ft, (_, tc, te) = feats[T][ret], parts[T]
                    # domain classifier on unlabelled normal-corpus rankings
                    cov = lambda p, i: np.column_stack([p["X"][i], p["loglen"][i]])  # noqa: E731
                    dom = fit(np.vstack([cov(fs["normal"], ca), cov(ft["normal"], tc)]),
                              np.r_[np.zeros(len(ca)), np.ones(len(tc))])

                    def weight(p, i):
                        return np.exp(np.clip(dom.decision_function(cov(p, i)), -5, 5)) * len(ca) / len(tc)
                    w_cal, w_del, w_nor = weight(fs["deleted"], ca), weight(ft["deleted"], te), weight(ft["normal"], te)
                    pick = np.random.default_rng([SEED, split, 99]).permutation(N_PSEUDO)[:N_PSEUDO_USED]
                    for sn in SCORES:
                        src_cal, tgt_cal = score(fs["deleted"], sn, model, ca), score(ft["deleted"], sn, model, tc)
                        neg, posi = score(ft["deleted"], sn, model, te), score(ft["normal"], sn, model, te)
                        for k in (5, 10):
                            m = ft[f"sup{k}"][te]
                            aucs.append((ret, S, T, sn, k, split, roc_auc_score(
                                np.r_[np.ones(m.sum()), np.zeros(len(neg))], np.r_[posi[m], neg])))
                        for a in ALPHAS:
                            th = {"in_domain": conformal_threshold(tgt_cal, a),
                                  "source_moved": conformal_threshold(src_cal, a)}
                            for n in FEW:
                                th[f"target_{n}"] = conformal_threshold(tgt_cal[:n], a)
                            for kind in KINDS:
                                th[f"self_{kind}"] = conformal_threshold(
                                    score(ft["pseudo"][kind], sn, model, pick), a)
                            ans = {m: (neg > t, posi > t) for m, t in th.items()}
                            ans["weighted"] = (neg > weighted_conformal_threshold(src_cal, w_cal, w_del, a),
                                               posi > weighted_conformal_threshold(src_cal, w_cal, w_nor, a))
                            for m, (f, g) in ans.items():
                                rows.append((ret, S, T, sn, a, m, split, f.mean(),
                                             g[ft["sup5"][te]].mean(), g[ft["sup10"][te]].mean()))
                                key = (ret, S, T, sn, a, m)
                                if hits[key] is None:
                                    hits[key] = np.zeros((2, len(ft["sup10"])))
                                hits[key][0, te] += f
                                hits[key][1, te] += 1
        print(f"[{time.strftime('%H:%M:%S')}] {ret} done", flush=True)
    cols = ["retriever", "source", "target", "score", "alpha", "method", "split", "far", "cov5", "cov10"]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(
        aucs, columns=["retriever", "source", "target", "score", "k", "split", "auroc"]), hits


def main():
    t0 = time.time()
    (RES / "figures").mkdir(parents=True, exist_ok=True)
    feats, stats = {}, {}
    for d in DATASETS:
        feats[d], stats[d] = featurise(d)
    df, auc, hits = experiment(feats)
    keys = ["retriever", "source", "target", "score", "alpha", "method"]
    g = df.groupby(keys)[["far", "cov5", "cov10"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    pairs = g.reset_index()
    rng, draws = np.random.default_rng(SEED), {}
    lo, hi = [], []
    for key in pairs[keys].itertuples(index=False, name=None):
        h, c = hits[key]
        if key[2] not in draws:
            draws[key[2]] = rng.multinomial(len(h), np.full(len(h), 1 / len(h)), BOOT).astype(np.float32)
        B = draws[key[2]]
        q = np.quantile((B @ h) / (B @ c), [0.025, 0.975])
        lo.append(q[0])
        hi.append(q[1])
    pairs["far_ci_lo"], pairs["far_ci_hi"] = lo, hi
    pairs["excess"] = (pairs.far_mean - pairs.alpha).clip(lower=0)
    pairs["abs_gap"] = (pairs.far_mean - pairs.alpha).abs()
    cross = pairs[pairs.source != pairs.target]
    summ = cross.groupby(["retriever", "score", "alpha", "method"]).agg(
        far=("far_mean", "mean"), worst_far=("far_mean", "max"), abs_gap=("abs_gap", "mean"),
        pairs_violating=("far_mean", lambda s: 0), coverage_at_10=("cov10_mean", "mean"),
        coverage_at_5=("cov5_mean", "mean"), n_pairs=("far_mean", "size")).reset_index()
    viol = cross.assign(v=cross.far_ci_lo > cross.alpha).groupby(
        ["retriever", "score", "alpha", "method"]).v.sum().reset_index()
    summ["pairs_violating"] = viol.v.values  # CI lower bound above alpha
    auct = auc.groupby(["retriever", "source", "target", "score", "k"]).auroc.agg(["mean", "std"]).reset_index()
    pairs.round(5).to_csv(RES / "pairs.csv", index=False)
    summ.round(5).to_csv(RES / "summary.csv", index=False)
    auct.round(5).to_csv(RES / "auroc.csv", index=False)
    json.dump({"config": {"datasets": DATASETS, "splits": SPLITS, "seed": SEED, "alphas": ALPHAS,
                          "n_pseudo_per_split": N_PSEUDO_USED, "primary_pseudo_query": PRIMARY,
                          "bootstrap": BOOT, "runtime_seconds": round(time.time() - t0, 1)},
               "datasets": stats, "summary_cross_corpus": summ.round(5).to_dict("records"),
               "pairs": pairs.round(5).to_dict("records"), "auroc": auct.round(5).to_dict("records")},
              open(RES / "results.json", "w"), indent=1)
    print(f"results.json written after {time.time() - t0:.0f}s", flush=True)
    import figures
    figures.main()


if __name__ == "__main__":
    main()
