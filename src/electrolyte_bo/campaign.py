"""Closed-loop campaigns against a (virtual) lab: propose -> measure -> update."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .optimizer import BayesianOptimizer
from .virtual_lab import VirtualLab


def run_campaign(
    strategy: str = "bo",
    budget: int = 40,
    n_init: int = 6,
    batch: int = 4,
    seed: int = 0,
    lab: VirtualLab | None = None,
    acquisition: str = "ei",
) -> pd.DataFrame:
    """Run one campaign and return every experiment in order.

    ``strategy`` is ``"bo"`` (Bayesian optimisation) or ``"random"`` (baseline:
    the same number of experiments chosen uniformly at random).
    """
    lab = lab or VirtualLab(seed=seed)
    space = lab.space
    rng = np.random.default_rng(seed)
    opt = BayesianOptimizer(space, acquisition=acquisition, seed=seed)
    t = space.target

    first = space.round(space.sample(min(n_init, budget), rng))
    first[t] = lab.measure(first)
    first["round"] = 0
    hist = [first]

    rnd = 0
    while sum(len(h) for h in hist) < budget:
        rnd += 1
        done = pd.concat(hist, ignore_index=True)
        k = min(batch, budget - len(done))
        if strategy == "bo":
            y = np.log10(done[t].to_numpy()) if space.log_target else done[t].to_numpy()
            nxt = opt.suggest(done[space.names], y, n=k)[space.names]
        elif strategy == "random":
            nxt = space.round(space.sample(k, rng))
        else:
            raise ValueError(f"unknown strategy '{strategy}'")
        nxt = nxt.copy()
        nxt[t] = lab.measure(nxt)
        nxt["round"] = rnd
        hist.append(nxt)

    out = pd.concat(hist, ignore_index=True)
    out.insert(0, "experiment", np.arange(1, len(out) + 1))
    out["true_" + t] = lab.true_conductivity(out)
    out["best_true_so_far"] = _best_true_so_far(out, t)
    return out


def _best_true_so_far(df: pd.DataFrame, t: str) -> np.ndarray:
    """True value of the recipe the experimenter would currently call 'best'.

    The experimenter only sees noisy measurements, so the recommendation is the
    sample with the highest *measured* value; we score it by its *true* value.
    """
    meas = df[t].to_numpy()
    true = df["true_" + t].to_numpy()
    out = np.empty(len(df))
    best_i = 0
    for i in range(len(df)):
        if meas[i] > meas[best_i]:
            best_i = i
        out[i] = true[best_i]
    return out
