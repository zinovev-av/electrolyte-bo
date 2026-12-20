"""Bayesian optimisation: a Gaussian-process surrogate plus an acquisition function.

The loop is the one used by self-driving labs such as Clio (CMU) or the A-Lab:

1. fit a Gaussian process (GP) to every measurement made so far;
2. score many candidate recipes with an *acquisition function* that trades off
   "predicted to be good" (exploitation) against "we know little here"
   (exploration);
3. send the best-scoring recipe(s) to the lab, measure, repeat.

Batches are proposed with the *Kriging believer* heuristic: after a recipe is
picked, the GP pretends it was measured and returned its own mean prediction,
which pushes the next pick elsewhere. Recipes that are already *pending* in the
lab (suggested earlier, not measured yet) are treated the same way, so the
optimiser never re-suggests what is already on the bench.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .space import DesignSpace


def make_gp(dim: int, seed: int = 0) -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(dim, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5
    ) + WhiteKernel(1e-3, (1e-6, 1e-1))
    return GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=seed
    )


def expected_improvement(mu, sigma, best, xi=0.01):
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - best - xi) / sigma
    return (mu - best - xi) * norm.cdf(z) + sigma * norm.pdf(z)


def upper_confidence_bound(mu, sigma, beta=2.0):
    return mu + beta * sigma


@dataclass
class BayesianOptimizer:
    space: DesignSpace
    acquisition: str = "ei"  # "ei" or "ucb"
    xi: float = 0.01  # EI exploration margin, in units of the (log) objective
    beta: float = 2.0  # UCB exploration weight
    n_candidates: int = 4000
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.gp: GaussianProcessRegressor | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
        gp = make_gp(X.shape[1], self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(X, y)
        self.gp = gp
        return gp

    def predict(self, recipes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """GP mean and standard deviation of the objective for given recipes."""
        if self.gp is None:
            raise RuntimeError("call fit() or suggest() first")
        return self.gp.predict(self.space.to_unit(recipes), return_std=True)

    # -------------------------------------------------------------- suggest
    def suggest(
        self,
        done: pd.DataFrame,
        y: np.ndarray,
        n: int = 1,
        pending: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Return ``n`` new recipes to measure, with predicted value and uncertainty."""
        X = self.space.to_unit(done)
        gp = self.fit(X, y)
        best = float(np.max(y))

        # Freeze the fitted hyper-parameters for the believer updates.
        frozen = GaussianProcessRegressor(
            kernel=gp.kernel_, normalize_y=True, optimizer=None
        )
        Xb, yb = X.copy(), y.copy()
        if pending is not None and len(pending):
            Xp = self.space.to_unit(pending)
            Xb = np.vstack([Xb, Xp])
            yb = np.concatenate([yb, gp.predict(Xp)])

        cand = self._candidates(done, y)
        U = self.space.to_unit(cand)
        picks, rows = [], []
        model = gp if pending is None or not len(pending) else frozen.fit(Xb, yb)
        for _ in range(n):
            mu, sd = model.predict(U, return_std=True)
            score = self._score(mu, sd, best)
            score[picks] = -np.inf
            i = int(np.argmax(score))
            picks.append(i)
            mu0, sd0 = gp.predict(U[i : i + 1], return_std=True)
            rows.append((mu0[0], sd0[0], score[i]))
            Xb = np.vstack([Xb, U[i : i + 1]])
            yb = np.append(yb, mu[i])  # Kriging believer
            model = frozen.fit(Xb, yb)

        out = cand.iloc[picks].reset_index(drop=True)
        out = self.space.round(out)
        mu, sd, acq = map(np.array, zip(*rows))
        self._attach_prediction(out, mu, sd)
        out["acquisition"] = acq
        return out

    def _attach_prediction(self, out: pd.DataFrame, mu, sd) -> None:
        t = self.space.target
        if self.space.log_target:
            out[f"pred_{t}"] = 10**mu
            out[f"pred_{t}_low"] = 10 ** (mu - 1.96 * sd)
            out[f"pred_{t}_high"] = 10 ** (mu + 1.96 * sd)
        else:
            out[f"pred_{t}"] = mu
            out[f"pred_{t}_low"] = mu - 1.96 * sd
            out[f"pred_{t}_high"] = mu + 1.96 * sd

    def _score(self, mu, sd, best):
        if self.acquisition == "ei":
            return expected_improvement(mu, sd, best, self.xi)
        if self.acquisition == "ucb":
            return upper_confidence_bound(mu, sd, self.beta)
        raise ValueError(f"unknown acquisition '{self.acquisition}'")

    def _candidates(self, done: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Global random recipes plus local perturbations of the best ones so far."""
        glob = self.space.sample(self.n_candidates, self.rng)
        top = done.iloc[np.argsort(-y)[: min(5, len(y))]]
        local = []
        for _, row in top.iterrows():
            local.append(self._perturb(row, 200))
        cand = pd.concat([glob] + local, ignore_index=True)
        return cand[self.space.contains(cand)].reset_index(drop=True)

    def _perturb(self, row: pd.Series, k: int, scale: float = 0.05) -> pd.DataFrame:
        cols = {}
        for v in self.space.continuous:
            step = self.rng.normal(0, scale * (v.high - v.low), k)
            cols[v.name] = np.clip(row[v.name] + step, v.low, v.high)
        if self.space.mixture:
            names = [m.name for m in self.space.mixture]
            base = row[names].to_numpy(float)
            x = np.clip(base + self.rng.normal(0, scale * self.space.mixture_total, (k, len(names))), 0, None)
            x = x / x.sum(axis=1, keepdims=True) * self.space.mixture_total
            for j, nme in enumerate(names):
                cols[nme] = x[:, j]
        return pd.DataFrame(cols)[self.space.names]
