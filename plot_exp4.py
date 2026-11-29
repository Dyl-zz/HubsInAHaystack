"""Experiment 4 figure: does HNSW need hubs? -> figures/exp4_hub_roles.png

Two questions, one panel each, same x axis (intrinsic dimension d, labeled with
the data's hubness):
  left   Cut hubs out of the routes (transit mode, 5% of nodes): how much extra
         work does a search need to reach recall@10 = 0.95?
  right  Also let searches land on cut hubs (full mode, 1% of nodes): what is the
         best recall any efSearch (up to 1024) can reach?
Each mark is the mean of 3 seeds; whiskers span min-max.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np

# Reference palette (dataviz skill, light mode), same tokens as plot_exp1.py.
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
HUB_COLOR, RANDOM_COLOR = "#f47230", "#257de0"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})

DS = [8, 16, 32, 64]
SERIES = [("graph_hubs", HUB_COLOR, "top hubs cut"), ("random", RANDOM_COLOR, "random nodes cut")]


def per_seed(runs, d, mode, name, frac, value):
    out = []
    for r in (r for r in runs if r["d"] == d):
        c = next(c for c in r["conditions"] if (c["mode"], c["condition"], c["fraction"]) == (mode, name, frac))
        out.append(value(c, r))
    return np.array(out, dtype=float)


def extra_cost(c, r):
    """Percent more distance computations than the intact graph at recall 0.95."""
    return 100.0 * (c["costs"]["0.95"] / r["conditions"][0]["costs"]["0.95"] - 1.0)


def best_recall(c, r):
    return c["sweep"][-1]["recall_at_k"]


def draw(ax, runs, mode, frac, value, dodge=0.06):
    x = np.arange(len(DS))
    for j, (name, color, label) in enumerate(SERIES):
        vals = [per_seed(runs, d, mode, name, frac, value) for d in DS]
        m = np.array([v.mean() for v in vals])
        err = np.array([[mi - v.min(), v.max() - mi] for v, mi in zip(vals, m)]).T
        xs = x + (j - 0.5) * 2 * dodge
        ax.errorbar(xs, m, yerr=err, color=color, marker="o", ms=8, lw=2, capsize=3, elinewidth=1.2,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
        yield name, xs, m


def main(results="exp4_results.json", out="figures/exp4_hub_roles.png"):
    data = json.load(open(results))
    runs = data["ablation"]
    skew = {g["d"]: g["data_skewness"] for g in data["ablation_summary"]["by_d"]}
    xticks = [f"d = {d}\nskew {abs(skew[d]) if abs(skew[d]) < 0.05 else skew[d]:.1f}" for d in DS]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.0))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.80, bottom=0.17, wspace=0.32)

    # Left: hubs as routes.
    lines = {name: (xs, m) for name, xs, m in draw(a1, runs, "transit", 0.05, extra_cost)}
    a1.set_title("Cut hubs out of the routes: searches barely slow down")
    a1.set_ylabel("Extra work to reach 95% recall\n(% more distance computations)")
    a1.set_ylim(0, 25)
    a1.yaxis.set_major_formatter(lambda v, _: f"+{v:.0f}%")
    for name, dy in [("graph_hubs", 10), ("random", 9)]:
        xs, m = lines[name]
        a1.annotate(f"+{m[-1]:.0f}%", (xs[-1], m[-1]), xytext=(10, dy), textcoords="offset points",
                    fontsize=9, color=INK, va="center")
    a1.text(0.02, 0.96, "5% of nodes lose their out-edges\n(upper-layer nodes spared)",
            transform=a1.transAxes, va="top", fontsize=8.5, color=INK2)

    # Right: hubs as landing points.
    lines = {name: (xs, m) for name, xs, m in draw(a2, runs, "full", 0.01, best_recall)}
    a2.axhline(0.95, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    a2.text(-0.32, 0.944, "95% target", color=INK2, fontsize=8.5, ha="left", va="top")
    a2.set_title("Let searches land on cut hubs: they get stuck")
    a2.set_ylabel("Best recall reached\n(any efSearch up to 1,024)")
    a2.set_ylim(0.5, 1.02)
    a2.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    for name, dy in [("graph_hubs", 0), ("random", -10)]:
        xs, m = lines[name]
        a2.annotate(f"{100 * m[-1]:.0f}%", (xs[-1], m[-1]), xytext=(10, dy), textcoords="offset points",
                    fontsize=9, color=INK, va="center")
    a2.text(0.02, 0.06, "1% of nodes lose their out-edges\n(any node, so a search can land on one)",
            transform=a2.transAxes, va="bottom", fontsize=8.5, color=INK2)

    for ax in (a1, a2):
        ax.set_xticks(range(len(DS)), xticks)
        ax.set_xlim(-0.4, len(DS) - 0.4)
        ax.set_xlabel("Intrinsic dimension (hubness of the data)")
        ax.grid(axis="x", visible=False)
    a1.legend(loc="upper right", frameon=False, fontsize=9)

    fig.suptitle("HNSW uses hubs as landing points, not as highways", x=0.01, y=0.975, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.905, "FAISS HNSW, M = 16, n = 20,000, 1,000 queries, recall@10 vs exact; "
             "3 seeds (whiskers: min-max)", ha="left", fontsize=8.5, color=INK2)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
