"""Build the paper tables, number macros and figures of the confirmatory study from the CSVs."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper"
RET = {"bm25": "BM25", "tfidf": "TF-IDF", "dense": "MiniLM"}
SC = {"top1": "Top-1", "norm_top1": "Norm. top-1", "mean5": "Mean top-5"}
NAMES = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "fiqa": "FiQA", "scidocs": "SciDocs",
         "android": "Android", "physics": "Physics", "programmers": "Programmers", "mathematica": "Mathematica"}
d = pd.read_csv(RES / "confirm.csv")
c = pd.read_csv(RES / "confirm_corpora.csv")
e = pd.read_csv(RES / "added.csv")
KEY = ["corpus", "retriever", "score"]
rets = [r for r in RET if r in set(d.retriever)]


def share(held, a, b, alpha=0.1, ret=None):
    x = d[(d.held_out == held) & (d.alpha == alpha)]
    x = x if ret is None else x[x.retriever == ret]
    w = x.pivot_table(index=KEY, columns="method", values="coverage")
    return w[a] / w[b]


def write(name, text):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(text + "\n", encoding="utf-8", newline="\n")


rows = []
for n in NAMES:
    r = [NAMES[n]]
    x = c[c.corpus == n].set_index("retriever")
    b = x.loc["bm25"]
    r += [f"{int(b.docs):,}", f"{int(b.queries):,}"]
    for col in ("supported_at_10", "top1_relevant", "judgements_to_first_irrelevant"):
        r += [f"{x.loc[k, col]:.2f}" if k in x.index else "--" for k in ("bm25", "dense")]
    rows.append(" & ".join(r) + r"\\" + (r"\midrule" if n == "fiqa" else ""))
write("c_corpora.tex", "\n".join(rows))

h = d[d.held_out & (d.alpha == 0.1)].copy()
h["m"] = h.method.str.replace(r"moved:.*", "moved", regex=True)
eh = e[e.held_out]
rows = []
for r in rets:
    for s in SC:
        x, y = h[(h.retriever == r) & (h.score == s)], eh[(eh.retriever == r) & (eh.score == s)]
        if x.empty:
            continue
        cells = [RET[r], SC[s]]
        for m in ("moved", "pseudo"):
            v = x[x.m == m].far
            cells += [f"{v.mean():.3f}", f"{v.min():.3f}--{v.max():.3f}"] if len(v) else ["--", "--"]
        for m in ("J0:all", "J1:50", "lazy:50", "lazy:all"):
            v = y[y.method == m]
            cells += [f"{v.far.mean():.3f}", f"{v.coverage.mean():.3f}"] + ([f"{v.judgements.mean():.0f}"] if m[0] == "l" else [])
        rows.append(" & ".join(cells) + r"\\")
    rows[-1] += r"\midrule" if r != rets[-1] else ""
write("c_held.tex", "\n".join(rows))

dv = pd.read_csv(RES / "summary.csv")
dv = dv[(dv.retriever == "bm25") & (dv.alpha == 0.1)].set_index(["method", "score"])
METH = [("in_domain", "In-domain (reference)"), ("source_moved", "Source threshold unchanged"), ("weighted", "Weighted conformal"),
        ("target_10", "10 judged queries"), ("target_20", "20 judged queries"), ("target_50", "50 judged queries"),
        ("self_sentence", "Pseudo-queries (sentence)"), ("self_title", "Pseudo-queries (title)"), ("self_keywords", "Pseudo-queries (keywords)")]
missing = {m for m, _ in METH} ^ set(dv.index.get_level_values(0))
assert not missing, missing
write("c_dev.tex", "\n".join(" & ".join([lab] + [f"{dv.loc[(m, s), k]:.3f}" for s in ("top1", "margin", "norm_top1", "logistic")
                                                 for k in ("far", "worst_far", "coverage_at_10")]) + r"\\" for m, lab in METH))

rows = []
for a in (0.05, 0.1, 0.2):
    for r in rets:
        x = d[d.held_out & (d.alpha == a) & (d.retriever == r) & (d.score == "top1")]
        g = x.groupby("method")[["far", "coverage"]].mean()
        rows.append(" & ".join([f"{a:.2f}", RET[r]] + [f"{g.loc[m, k]:.3f}" for m in ("J0:all", "J1:20", "J1:50", "J3:50", "full:50")
                                                       for k in ("far", "coverage")]) + r"\\")
    rows[-1] += r"\midrule" if a != 0.2 else ""
write("c_alpha.tex", "\n".join(rows))

M = {}
for held, tag in ((True, "Held"), (False, "Dev")):
    for a, b, t in (("J1:50", "full:50", "One"), ("J1:20", "full:20", "OneTwenty"), ("J3:50", "full:50", "Three"), ("J0:all", "full:all", "Zero")):
        s = share(held, a, b)
        M[f"Share{t}{tag}"], M[f"Share{t}{tag}Min"] = f"{100 * s.median():.1f}", f"{100 * s.min():.1f}"
mv = h[h.m == "moved"]
fo = d[(d.alpha == 0.1) & d.foreign_far.notna()]
one, top = eh[eh.score != "mean5"], lambda m: eh[(eh.method == m)]
w = eh.pivot_table(index=KEY, columns="method", values=["coverage", "far", "answered"])
ex = w["coverage"] - w["far"]
good = ex["full:50"] > 0.02
ratio = (ex["J1:50"] / ex["full:50"])[good]
rng = lambda v, k=0: f"{v.min():.{k}f} to {v.max():.{k}f}"  # noqa: E731
M.update(CellsHeld=str(len(h[KEY].drop_duplicates())), MovedAbove=str(int((mv.far > 0.1).sum())), MovedAll=str(len(mv)),
         MovedMax=f"{mv.far.max():.3f}", MovedMaxNoArg=f"{mv[mv.method != 'moved:arguana'].far.max():.3f}", MovedLow=str(int((mv.far < 0.01).sum())),
         PseudoAbove=str(int((h[h.m == "pseudo"].far > 0.1).sum())), PseudoAll=str(int((h.m == "pseudo").sum())),
         ConfMaxZero=f"{h[h.m == 'J0:all'].far.max():.3f}", ConfMaxOne=f"{h[h.m == 'J1:50'].far.max():.3f}", ConfMaxOneTwenty=f"{h[h.m == 'J1:20'].far.max():.3f}",
         ConfOverOne=str(int((h[h.m == "J1:50"].far > 0.1).sum())), ConfOverOneTwenty=str(int((h[h.m == "J1:20"].far > 0.1).sum())),
         ExactMaxZero=f"{top('J0:all').far_exact.max():.4f}", ExactMaxOne=f"{top('J1:50').far_exact.max():.4f}",
         ExactMaxLazy=f"{top('lazy:50').far_exact.max():.4f}", ExactMaxLazyAll=f"{top('lazy:all').far_exact.max():.4f}",
         AboveLazy=f"{100 * top('lazy:50').above_015.mean():.0f}", AboveLazyAll=f"{100 * top('lazy:all').above_015.mean():.0f}",
         AboveOne=f"{100 * top('J1:50').above_015.mean():.0f}", SdLazy=f"{top('lazy:50').far_sd.mean():.3f}", SdLazyAll=f"{top('lazy:all').far_sd.mean():.3f}",
         LazyFifty=f"{one[one.method == 'lazy:50'].judgements.mean():.0f}", LazyFiftyRange=rng(one[one.method == "lazy:50"].judgements),
         LazyFiftyWorst=f"{one[one.method == 'lazy:50'].judgements_max.max():.0f}",
         LazyAll=f"{one[one.method == 'lazy:all'].judgements.mean():.0f}", LazyAllRange=rng(one[one.method == "lazy:all"].judgements),
         HalfLow=str(int(one[one.method == "lazy:all"].m.min())), HalfHigh=str(int(one[one.method == "lazy:all"].m.max())),
         LazyMeanFive=f"{eh[(eh.score == 'mean5') & (eh.method == 'lazy:50')].judgements.mean():.0f}",
         LazyDevFifty=rng(e[~e.held_out & (e.score != "mean5") & (e.method == "lazy:50")].judgements),
         ExcessCells=str(int(good.sum())), ExcessShare=f"{100 * ratio.median():.0f}", ExcessShareMin=f"{100 * ratio.min():.0f}",
         AnsweredLow=f"{100 * w['answered']['full:50'].min():.0f}", AnsweredHigh=f"{100 * w['answered']['full:50'].max():.0f}",
         CovLow=f"{100 * w['coverage']['full:50'].min():.0f}", CovHigh=f"{100 * w['coverage']['full:50'].max():.0f}",
         StopMeanLow=f"{c[c.held_out].judgements_to_first_irrelevant.min():.2f}", StopMeanHigh=f"{c[c.held_out].judgements_to_first_irrelevant.max():.2f}",
         StopAllHigh=f"{c.judgements_to_first_irrelevant.max():.2f}",
         ForeignOneMax=f"{fo[fo.method == 'full:50'].foreign_far.max():.3f}", ForeignOneMean=f"{fo[fo.method == 'full:50'].foreign_far.mean():.3f}")
for r in rets:
    s = share(True, "J1:50", "full:50", ret=r)
    M["ShareOne" + {"bm25": "BM", "tfidf": "TF", "dense": "Dense"}[r]] = f"{100 * s.median():.1f}"
write("c_numbers.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
print(M)

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
held = [n for n in NAMES if n in set(h.corpus)]
x = h[(h.retriever == "bm25") & (h.score == "top1")]
style = [("moved", "Moved from another corpus", "#d1603d", "o"), ("pseudo", "Document pseudo-queries", "#8d6fb8", "D"),
         ("J0:all", "Ours, no labels", "#7fb2e5", "s"), ("J1:50", "Ours, one judgement", "#1f5fa8", "s"), ("full:50", "Fully judged", "#333333", "x")]
for k, (m, lab, col, mk) in enumerate(style):
    y = x[x.m == m]
    ax[0].plot(y.far, [held.index(n) + (k - 2) * 0.14 for n in y.corpus], mk, color=col, ms=4.5, label=lab, ls="")
ax[0].axvline(0.1, color="grey", ls="--", lw=1)
ax[0].set_yticks(range(len(held)), [NAMES[n] for n in held])
ax[0].invert_yaxis()
ax[0].set_xlabel("False-answer rate (target 0.10)")
ax[0].legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, columnspacing=1, handletextpad=0.2)
cols = {"bm25": "#1f5fa8", "tfidf": "#d1603d", "dense": "#3a8f5c"}
for r in rets:
    y = eh[(eh.retriever == r) & (eh.score == "top1")].groupby("method")[["judgements", "coverage"]].mean()
    for m, mk, off in (("J0:all", "o", (4, -9)), ("J1:50", "s", (4, -9)), ("lazy:50", "D", (4, 5)), ("lazy:all", "*", (4, 5))):
        ax[1].plot(y.judgements[m], y.coverage[m], mk, color=cols[r], ms=8 if mk == "*" else 5, clip_on=False,
                   label=RET[r] if m == "J0:all" else None)
        if r == "bm25":
            ax[1].annotate({"J0:all": "no labels", "J1:50": "first result, 50 queries", "lazy:50": "lazy, 50 queries", "lazy:all": "lazy, all queries"}[m],
                           (y.judgements[m], y.coverage[m]), textcoords="offset points", xytext=off, fontsize=6.5)
ax[1].axhline(0.1, color="grey", ls=":", lw=1)
ax[1].text(4, 0.103, "random gate", fontsize=6.5, color="grey")
ax[1].set_xlim(-2, 115)
ax[1].set_ylim(0.08, None)
ax[1].set_xlabel("Relevance judgements used (mean)")
ax[1].set_ylabel("Coverage at target 0.10")
ax[1].legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1, 0.08))
for e in ("pdf", "png"):
    fig.savefig(FIG / f"fig5_partial_deletion.{e}", dpi=200)
