"""Benchmark: Bayesian optimisation vs random search on the virtual lab.

Writes figures/*.png and results/benchmark.csv. Takes about a minute on a laptop.

    python scripts/run_benchmark.py --seeds 20 --budget 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from electrolyte_bo.campaign import run_campaign
from electrolyte_bo.optimizer import BayesianOptimizer
from electrolyte_bo.virtual_lab import VirtualLab

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
T = "conductivity_mS_cm"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
})


def benchmark(seeds: int, budget: int, batch: int) -> pd.DataFrame:
    runs = []
    for strategy in ("bo", "random"):
        for s in range(seeds):
            df = run_campaign(strategy, budget=budget, batch=batch, seed=s)
            df["strategy"], df["seed"] = strategy, s
            runs.append(df)
            print(f"{strategy:6s} seed {s:2d}: best true {df.best_true_so_far.iloc[-1]:.3f} mS/cm")
    return pd.concat(runs, ignore_index=True)


def plot_convergence(res: pd.DataFrame, k_opt: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    n_init = int(res[res["round"] == 0].experiment.max())
    ax.axvspan(1, n_init, color=GRID, alpha=0.6, linewidth=0)
    ax.text(n_init / 2 + 0.5, 2.62, "shared\nrandom\nstart", ha="center", va="bottom", fontsize=7, color=INK2)
    for strategy, color, label, dy in (("bo", BLUE, "Bayesian optimisation", 5), ("random", ORANGE, "Random search", -3)):
        piv = res[res.strategy == strategy].pivot(index="experiment", columns="seed", values="best_true_so_far")
        q = piv.quantile([0.25, 0.5, 0.75], axis=1).T
        ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.18, linewidth=0)
        ax.plot(q.index, q[0.5], color=color, linewidth=2)
        ax.annotate(label, (q.index[-1], q[0.5].iloc[-1]), xytext=(6, dy), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.hlines(k_opt, 1, res.experiment.max(), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"true optimum {k_opt:.2f}", (12, k_opt), xytext=(0, 4), textcoords="offset points",
                color=INK2, fontsize=8)
    ax.set_xlabel("Experiments run")
    ax.set_ylabel("Conductivity of best recipe found\n(true value, mS/cm, at -20 °C)")
    n = res.seed.nunique()
    ax.set_title(f"Virtual lab: median and interquartile range over {n} campaigns",
                 fontsize=10, color=INK, loc="left")
    ax.set_xlim(1, res.experiment.max() + 12)
    ax.set_ylim(2.6, k_opt + 0.12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_landscape(lab: VirtualLab, run: pd.DataFrame, x_opt: pd.Series, path: Path) -> None:
    """Slice c vs fraction of EC:DMC, the rest EMC:FEC (EC:EMC = 0)."""
    c = np.linspace(0.2, 2.0, 181)
    a = np.linspace(0.0, 1.0, 101)
    C, A = np.meshgrid(c, a)
    grid = pd.DataFrame({"c_LiPF6_molL": C.ravel(), "frac_EC_DMC_1_1": A.ravel(),
                         "frac_EC_EMC_3_7": 0.0, "frac_EMC_FEC_19_1": 1 - A.ravel()})
    K = lab.true_conductivity(grid).reshape(C.shape)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.pcolormesh(C, A, K, cmap="Blues", shading="auto")
    cs = ax.contour(C, A, K, levels=8, colors="white", linewidths=0.6)
    ax.clabel(cs, fmt="%.1f", fontsize=7)
    near = run[run.frac_EC_EMC_3_7 < 0.15]
    ax.scatter(near.c_LiPF6_molL, near.frac_EC_DMC_1_1, s=28, facecolor=INK, edgecolor="white",
               linewidth=1, zorder=3, label="BO experiments (EC:EMC < 15 %)")
    ax.scatter([x_opt.c_LiPF6_molL], [x_opt.frac_EC_DMC_1_1], marker="*", s=180, color=ORANGE,
               edgecolor="white", linewidth=1, zorder=4, label="true optimum")
    ax.set_xlabel("LiPF6 concentration (mol/L)")
    ax.set_ylabel("Fraction of EC:DMC stock\n(rest: EMC:FEC stock)")
    ax.set_title("Where the optimiser looked (one campaign, 40 experiments)", fontsize=10,
                 color=INK, loc="left")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("true conductivity at -20 °C (mS/cm)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_parity(lab: VirtualLab, run: pd.DataFrame, path: Path) -> None:
    space = lab.space
    opt = BayesianOptimizer(space, seed=0)
    opt.fit(space.to_unit(run), np.log10(run[T].to_numpy()))
    test = space.sample(300, np.random.default_rng(99))
    mu, sd = opt.predict(test)
    true = lab.true_conductivity(test)
    pred = 10**mu
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.errorbar(true, pred, yerr=[pred - 10 ** (mu - sd), 10 ** (mu + sd) - pred], fmt="o", ms=3.5,
                color=BLUE, ecolor=GRID, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.4)
    lim = [0, max(true.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    r2 = 1 - np.sum((pred - true) ** 2) / np.sum((true - true.mean()) ** 2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("True conductivity (mS/cm)")
    ax.set_ylabel("GP prediction ±1σ (mS/cm)")
    ax.set_title(f"Surrogate after 40 experiments, 300 unseen recipes\nR² = {r2:.2f}",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()

    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    lab = VirtualLab()
    x_opt, k_opt = lab.optimum()
    print("true optimum:", x_opt.round(3).to_dict(), f"{k_opt:.3f} mS/cm")

    res = benchmark(a.seeds, a.budget, a.batch)
    res.to_csv(ROOT / "results" / "benchmark.csv", index=False)
    plot_convergence(res, k_opt, ROOT / "figures" / "convergence.png")
    run0 = res[(res.strategy == "bo") & (res.seed == 0)]
    plot_landscape(lab, run0, x_opt, ROOT / "figures" / "landscape.png")
    plot_parity(lab, run0, ROOT / "figures" / "parity.png")

    last = res[res.experiment == a.budget].groupby("strategy").best_true_so_far
    summary = pd.DataFrame({"median": last.median(), "worst": last.min(),
                            "within_2pct_of_opt": last.apply(lambda v: (v >= 0.98 * k_opt).mean())})
    for n in (12, 20):
        hit = res[res.experiment == n].groupby("strategy").best_true_so_far.apply(
            lambda v: (v >= 0.98 * k_opt).mean())
        summary[f"within_2pct_after_{n}"] = hit
    print(summary.round(3).to_string())
    summary.round(4).to_csv(ROOT / "results" / "summary.csv")


if __name__ == "__main__":
    main()
