"""Analyses added after the held-out results were seen (not in docs/protocol.md).

1. Exact expected false-answer rates over random splits, instead of a 200-split average.
2. Lazy judging: how many judgements reach the fully judged threshold exactly.
3. What a gate that answers at random would achieve, and the share of all queries answered.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).parent))
from confirm import CACHE, HELD, RES, SEED, SPLITS, variants  # noqa: E402
from groundgate.conformal import conformal_threshold  # noqa: E402
from groundgate.prefix import lazy_threshold, mean5, top1  # noqa: E402

ALPHA = 0.10


def exact_far(bound, full, m):
    """E[P(full > threshold)] when m calibration queries are drawn without replacement."""
    k, n = int(np.ceil((1 - ALPHA) * (m + 1) - 1e-12)), len(full)
    below = np.searchsorted(np.sort(bound), full, side="left") - (bound < full)
    return float(hypergeom.sf(k - 1, n - 1, below, m).mean())


def cell(path):
    name, kind = path.stem.rsplit("_", 1)
    f, rows = dict(np.load(path)), []
    n = len(f["sup"])
    pos = np.arange(f["lead_s"].shape[1])
    rankings = [(pos, s) for s in f["lead_s"]]
    rel = [set(np.flatnonzero(r).tolist()) for r in f["lead_r"]]
    for g, normed in variants(kind):
        z = f["z"] if normed else np.ones(n)
        S = {J: f[f"{g}_{J}"] / z for J in (0, 1, 3, 5)}
        full, fn = f[f"{g}_full"] / z, {"top1": top1, "mean5": mean5}[g]
        base = dict(corpus=name, held_out=name in HELD, retriever=kind, score=("norm_" if normed else "") + g)
        for m, tag in ((n // 2, "all"), (50, "50"), (20, "20")):
            bounds = {"J0": S[0], "J1": S[1], "J3": S[3], "full": full}
            v = {b: [] for b in [*bounds, "lazy"]}
            for s in range(SPLITS):
                q = np.random.default_rng([SEED, s]).permutation(n)
                ca, te = q[:n // 2][:m], q[n // 2:]
                sup = f["sup"][te]
                for b in v:
                    used = {"J0": 0, "J1": m, "J3": np.nan, "full": np.nan}.get(b)
                    if b == "lazy":
                        t, used = lazy_threshold([rankings[i] for i in ca], [rel[i] for i in ca], ALPHA, fn, z[ca])
                        assert abs(t - conformal_threshold(full[ca], ALPHA)) < 1e-6 * max(1, abs(t))
                        t = conformal_threshold(full[ca], ALPHA)
                    else:
                        t = conformal_threshold(bounds[b][ca], ALPHA)
                    ans = S[0][te] > t
                    v[b].append(((full[te] > t).mean(), ans[sup].mean(), ans.mean(), used))
            for b, x in v.items():
                x = np.array(x, float)
                rows.append(dict(**base, method=f"{b}:{tag}", m=m, far_exact=exact_far(bounds.get(b, full), full, m),
                                 far=x[:, 0].mean(), far_sd=x[:, 0].std(ddof=1), above_015=(x[:, 0] > 0.15).mean(),
                                 coverage=x[:, 1].mean(), answered=x[:, 2].mean(), judgements=x[:, 3].mean(),
                                 judgements_max=x[:, 3].max()))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        d = pd.DataFrame([r for x in pool.map(cell, sorted(CACHE.glob("*.npz"))) for r in x])
    d.round(5).to_csv(RES / "added.csv", index=False)
    d["excess"] = d.coverage - 0.10  # a gate that answers a random tenth has coverage 0.10
    print(d.groupby(["held_out", "method"]).agg(far_exact_max=("far_exact", "max"), far=("far", "mean"), sd=("far_sd", "mean"),
          above=("above_015", "mean"), cov=("coverage", "mean"), ans=("answered", "mean"), judge=("judgements", "mean"),
          jmax=("judgements_max", "max")).round(4).to_string())
