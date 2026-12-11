#!/usr/bin/env python3
"""Redraw the Choquet-ablation figure (paper Fig. 2): share of questions whose first gold passage is ranked within
the top k of the reranked candidates, for the submitted Choquet integral and three other aggregators.

usage: python analysis/figures.py [--out analysis/fig_ablation.pdf]     (needs matplotlib)
"""
import argparse
import os
import sys
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablation  # noqa: E402

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "legend.frameon": False})
STYLE = {
    "CQ": dict(color="#2166ac", lw=1.4, ls="-", label="Choquet (submitted)"),
    "WAM": dict(color="#67a9cf", lw=1.1, ls=(0, (4, 2)), label="Weighted mean, Shapley weights"),
    "LLM": dict(color="#b2182b", lw=1.0, ls=(0, (1.5, 1.5)), label="LLM relevance only"),
    "HYB": dict(color="#4d4d4d", lw=1.0, ls="-.", label="Hybrid lexical-dense only"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "fig_ablation.pdf"))
    args = ap.parse_args()
    qs = [q for q in ablation.load(SimpleNamespace(raw=None)) if any(c["gold"] for c in q["cands"])]
    n = len(qs)
    fig, ax = plt.subplots(figsize=(3.45, 1.62))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.23, top=0.97)
    ks = list(range(1, 21))
    for a in ["HYB", "LLM", "CQ", "WAM"]:
        ranks = []
        for q in qs:
            sc = [ablation.AGG[a](c["crit"]) for c in q["cands"]]
            order = sorted(range(len(sc)), key=lambda k: (-sc[k], k))
            pos = {k: i + 1 for i, k in enumerate(order)}
            ranks.append(min(pos[k] for k, c in enumerate(q["cands"]) if c["gold"]))
        mrr = sum(1 / r for r in ranks) / n
        st = dict(STYLE[a])
        st["label"] = f"{st['label']} (MRR {mrr:.2f})"
        ax.step(ks, [100.0 * sum(r <= k for r in ranks) / n for k in ks], where="post", **st,
                zorder={"CQ": 3, "WAM": 4}.get(a, 2))
    ax.set(xlim=(1, 20), ylim=(60, 100), xticks=[1, 5, 10, 15, 20], yticks=[60, 70, 80, 90, 100])
    ax.set_xlabel("Rank cut-off k among the reranked candidates")
    ax.set_ylabel("Gold passage within top k (%)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
    ax.axvline(5, color="#bdbdbd", lw=0.6, ls=":", zorder=1)
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: ["Choquet", "Weighted", "LLM", "Hybrid"].index(l[i].split()[0]))
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower right", handlelength=2.4,
              borderaxespad=0.15, labelspacing=0.22, fontsize=6.2)
    fig.savefig(args.out)
    print(f"saved {args.out} ({n} questions)")


if __name__ == "__main__":
    main()
