"""Figures for Experiment 1 (Pre-Draft Section 7) from the saved JSON results.

  python plot_exp1.py            -> figures/exp1_noise_free.png, figures/exp1_noisy.png

Error bars are min-max over the three seeds.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

# Reference palette (dataviz skill, light mode). D uses categorical slots 1-3;
# sigma is ordered, so it uses one blue ramp light -> dark.
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
D_COLORS = {64: "#257de0", 256: "#f47230", 1024: "#00b894"}
SIGMA_COLORS = {0.0: "#84b9f3", 0.05: "#2370cd", 0.1: "#0e3d7e"}
HUB_COLOR, ANTI_COLOR = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def load(path):
    with open(path) as f:
        return json.load(f)


def seed_stats(runs, key, **match):
    vals = [r[key] for r in runs if all(r[k] == v for k, v in match.items())]
    return np.mean(vals), np.min(vals), np.max(vals)


def series(runs, key, xs, xname, scale=1.0, **match):
    m, lo, hi = np.array([seed_stats(runs, key, **{xname: x}, **match) for x in xs]).T * scale
    return m, np.vstack([m - lo, hi - m])


def log2_axis(ax, ticks, label):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel(label)


def fig_noise_free(res, out):
    runs, ds, Ds = res["runs"], sorted({r["d"] for r in res["runs"]}), sorted({r["D"] for r in res["runs"]})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    ax = axes[0]
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(2, 1.12, "strong hubness (≈1)", color=INK2, fontsize=8.5)
    offsets = {64: 0.94, 256: 1.0, 1024: 1.06}  # slight dodge so the three D lines stay visible
    for D in Ds:
        m, err = series(runs, "skewness", ds, "d", D=D)
        x = np.array(ds) * offsets[D]
        ax.errorbar(x, m, yerr=err, color=D_COLORS[D], marker="o", capsize=3,
                    elinewidth=1.2, label=f"D = {D}", zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
    log2_axis(ax, ds, "intrinsic dimension d")
    ax.set_ylabel("skewness of N₁₀")
    ax.set_title("A. Skewness grows with d; D has no effect")
    ax.legend(title="ambient dim", loc="upper left", title_fontsize=9)

    ax = axes[1]
    for key, color, name in [("hub_rate", HUB_COLOR, "hubs (N₁₀ ≥ 20)"),
                             ("antihub_rate", ANTI_COLOR, "anti-hubs (N₁₀ = 0)")]:
        m, err = series(runs, key, ds, "d", scale=100)
        ax.errorbar(ds, m, yerr=err, color=color, marker="o", capsize=3, elinewidth=1.2,
                    label=name, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(f"{m[-1]:.1f}%", (ds[-1], m[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    log2_axis(ax, ds, "intrinsic dimension d")
    ax.set_xlim(1.6, 100)
    ax.set_ylabel("% of points (averaged over D, seeds)")
    ax.set_title("B. Hub share plateaus near 14%, anti-hubs keep rising")
    ax.legend(loc="upper left")

    ax = axes[2]
    ax.plot(ds, ds, color=INK2, lw=1, ls=(0, (4, 3)), label="estimate = d")
    m, err = series(runs, "mle_dim", ds, "d")
    ax.errorbar(ds, m, yerr=err, color=D_COLORS[64], marker="o", capsize=3, elinewidth=1.2,
                label="pooled MLE (k = 10)", markeredgecolor=SURFACE, markeredgewidth=1.5)
    for x, y in zip(ds, m):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    log2_axis(ax, ds, "true intrinsic dimension d")
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(FixedLocator(ds))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([str(t) for t in ds])
    ax.set_ylabel("estimated dimension")
    ax.set_title("C. MLE tracks d to 8, underestimates beyond")
    ax.legend(loc="upper left")

    fig.suptitle("Experiment 1, noise-free arm: n = 2,000 Gaussian points on a d-dim subspace of R^D, "
                 "exact 10-NN, 3 seeds (bars: min-max)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_noisy(clean, noisy, out):
    runs = clean["runs"] + noisy["runs"]
    ds, Ds = [2, 8, 32], [64, 256, 1024]
    sigmas = [0.0, 0.05, 0.1]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True, sharex=True)
    for col, d in enumerate(ds):
        for row, (key, ylab) in enumerate([("skewness", "skewness of N₁₀"),
                                           ("mle_dim", "estimated dimension (MLE)")]):
            ax = axes[row, col]
            for s in sigmas:
                m, err = series(runs, key, Ds, "D", d=d, sigma=s)
                ax.errorbar(Ds, m, yerr=err, color=SIGMA_COLORS[s], marker="o", capsize=3,
                            elinewidth=1.2, label=f"σ = {s:g}",
                            markeredgecolor=SURFACE, markeredgewidth=1.5)
                if key == "skewness" and d == 32:
                    continue  # the three lines coincide; end labels would collide
                ax.annotate(f"{m[-1]:.2f}" if key == "skewness" else f"{m[-1]:.0f}",
                            (Ds[-1], m[-1]), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=INK)
            if key == "mle_dim":
                ax.axhline(d, color=INK2, lw=1, ls=(0, (4, 3)))
                ax.annotate(f"true d = {d}", (Ds[1], d), xytext=(0, 5), textcoords="offset points",
                            color=INK2, fontsize=8.5, ha="center", va="bottom")
            log2_axis(ax, Ds, "ambient dimension D" if row == 1 else "")
            ax.set_xlim(48, 1900)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(f"d = {d}")
        axes[0, col].set_ylim(bottom=min(0, axes[0, col].get_ylim()[0]))
        axes[1, col].set_ylim(bottom=0)
    axes[0, 0].legend(loc="upper left", title="noise", title_fontsize=9)
    fig.suptitle("Experiment 1, noisy arm: with noise σe (e ~ N(0, I_D)), D enters the geometry. "
                 "Effect is largest at small d.  (σ = 0 is the noise-free arm; bars: min-max over 3 seeds)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    os.makedirs("figures", exist_ok=True)
    clean, noisy = load("exp1_results.json"), load("exp1_noise_results.json")
    fig_noise_free(clean, "figures/exp1_noise_free.png")
    fig_noisy(clean, noisy, "figures/exp1_noisy.png")
    print("wrote figures/exp1_noise_free.png, figures/exp1_noisy.png")


if __name__ == "__main__":
    main()
