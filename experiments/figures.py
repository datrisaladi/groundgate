"""Draw the figures from the CSV tables: python experiments/figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
D = ["scifact", "nfcorpus", "arguana", "fiqa"]
L = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "fiqa": "FiQA"}
M = [("source_moved", "Source threshold, unchanged", "#eb6834", "o"),
     ("weighted", "Weighted conformal", "#4a3aa7", "s"),
     ("target_50", "50 target labels", "#1baf7a", "^"),
     ("self_sentence", "Deletion self-calibration", "#2a78d6", "D"),
     ("in_domain", "In-domain (reference)", "#52514e", "x")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(RES / "figures" / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    pairs, summ = pd.read_csv(RES / "pairs.csv"), pd.read_csv(RES / "summary.csv")
    base = pairs[(pairs.retriever == "bm25") & (pairs.alpha == 0.1)]

    fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
    for ax, sn in zip(axes, ["top1", "margin", "norm_top1", "logistic"]):
        g = base[(base.score == sn) & (base.method == "source_moved")].pivot(
            index="source", columns="target", values="far_mean").loc[D, D]
        im = ax.imshow(g, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                v = g.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > .55 else "#222")
        ax.set_xticks(range(4), [L[d] for d in D], rotation=35, ha="right")
        ax.set_yticks(range(4), [L[d] for d in D] if sn == "top1" else [])
        ax.set_title(sn)
        ax.set_xlabel("Target corpus")
        ax.grid(False)
    axes[0].set_ylabel("Source corpus")
    fig.colorbar(im, ax=axes, label="False-answer rate (target 0.10)", shrink=.85)
    save(fig, "fig1_transfer_heatmap")

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, sn in zip(axes, ["top1", "margin", "norm_top1", "logistic"]):
        g = base[(base.score == sn) & (base.source != base.target)]
        for j, (m, lab, col, mk) in enumerate(M):
            for i, t in enumerate(D):
                r = g[(g.method == m) & (g.target == t)]
                ax.scatter(r.far_mean, np.full(len(r), i + (j - 2) * .16), s=22, color=col, marker=mk,
                           label=lab if i == 0 else None)
        ax.axvline(.1, color="#222", lw=1, ls="--")
        ax.set_yticks(range(4), [L[d] for d in D])
        ax.set_title(sn)
        ax.set_xlabel("False-answer rate")
    axes[0].set_ylabel("Target corpus")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=5, frameon=False)
    save(fig, "fig2_methods_by_target")

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharex=True, sharey=True, layout="constrained")
    for ax, sn in zip(axes, ["top1", "margin", "norm_top1", "logistic"]):
        s = summ[(summ.retriever == "bm25") & (summ.score == sn)]
        for m, lab, col, mk in M:
            r = s[s.method == m].sort_values("alpha")
            ax.plot(r.far, r.coverage_at_10, color=col, marker=mk, lw=1.5, ms=5, label=lab)
        ax.set_title(sn)
        ax.set_xlabel("Mean false-answer rate")
    axes[0].set_ylabel("Answer rate, supported queries")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=5, frameon=False)
    save(fig, "fig3_risk_vs_coverage")

    kinds = [("title", "Title", "#eda100"), ("sentence", "Sentence window", "#2a78d6"), ("keywords", "Keyword set", "#e87ba4")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True, layout="constrained")
    for ax, sn in zip(axes, ["top1", "margin", "norm_top1", "logistic"]):
        g = base[(base.score == sn) & (base.source != base.target)]
        for j, (k, lab, col) in enumerate(kinds):
            v = g[g.method == f"self_{k}"].groupby("target").far_mean.mean().loc[D]
            ax.bar(np.arange(4) + (j - 1) * .27, v, .25, color=col, label=lab)
        ax.axhline(.1, color="#222", lw=1, ls="--")
        ax.set_xticks(range(4), [L[d] for d in D], rotation=35, ha="right")
        ax.set_title(sn)
    axes[0].set_ylabel("False-answer rate (target 0.10)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "fig4_pseudo_query_ablation")


if __name__ == "__main__":
    main()
