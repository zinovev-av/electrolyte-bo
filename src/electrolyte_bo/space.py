"""Design space: which knobs the experimenter can turn and within which limits.

A design space has two kinds of variables:

* **continuous** variables with lower/upper bounds (salt concentration,
  temperature of curing, polymer content, ...);
* an optional **mixture** group: fractions that must sum to a fixed total
  (usually 1.0), e.g. the mass fractions of three solvents or stock solutions.
  Each mixture component may have its own lower/upper bound.

The space is described in a small JSON file so that it can be changed without
touching the code (see ``examples/*.json``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Continuous:
    name: str
    low: float
    high: float
    unit: str = ""

    def __post_init__(self) -> None:
        if not self.high > self.low:
            raise ValueError(f"{self.name}: high must be greater than low")


@dataclass
class MixtureComponent:
    name: str
    low: float = 0.0
    high: float = 1.0
    unit: str = "fraction"


@dataclass
class DesignSpace:
    continuous: list[Continuous] = field(default_factory=list)
    mixture: list[MixtureComponent] = field(default_factory=list)
    mixture_total: float = 1.0
    target: str = "conductivity_mS_cm"
    log_target: bool = True  # optimise log(target): conductivity spans decades
    decimals: int = 3  # rounding of suggested recipes (pipetting precision)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_dict(cls, d: dict) -> "DesignSpace":
        space = cls(
            continuous=[Continuous(**v) for v in d.get("continuous", [])],
            mixture=[MixtureComponent(**v) for v in d.get("mixture", [])],
            mixture_total=float(d.get("mixture_total", 1.0)),
            target=d.get("target", "conductivity_mS_cm"),
            log_target=bool(d.get("log_target", True)),
            decimals=int(d.get("decimals", 3)),
        )
        space.validate()
        return space

    @classmethod
    def from_json(cls, path: str | Path) -> "DesignSpace":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def validate(self) -> None:
        names = self.names
        if len(set(names)) != len(names):
            raise ValueError("variable names must be unique")
        if not names:
            raise ValueError("design space has no variables")
        if self.mixture:
            if len(self.mixture) < 2:
                raise ValueError("a mixture needs at least two components")
            lo = sum(m.low for m in self.mixture)
            hi = sum(m.high for m in self.mixture)
            if not lo <= self.mixture_total <= hi:
                raise ValueError(
                    "mixture bounds are infeasible: the lower bounds sum to "
                    f"{lo:g} and the upper bounds to {hi:g}, total is {self.mixture_total:g}"
                )

    # --------------------------------------------------------------- helpers
    @property
    def names(self) -> list[str]:
        return [v.name for v in self.continuous] + [m.name for m in self.mixture]

    @property
    def dim(self) -> int:
        return len(self.names)

    def sample(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        """Uniform random recipes inside the space (rejection sampling for mixtures)."""
        cols: dict[str, np.ndarray] = {}
        if self.continuous:
            u = _latin_hypercube(n, len(self.continuous), rng)
            for j, v in enumerate(self.continuous):
                cols[v.name] = v.low + u[:, j] * (v.high - v.low)
        if self.mixture:
            mix = self._sample_mixture(n, rng)
            for j, m in enumerate(self.mixture):
                cols[m.name] = mix[:, j]
        return pd.DataFrame(cols)[self.names]

    def _sample_mixture(self, n: int, rng: np.random.Generator) -> np.ndarray:
        k = len(self.mixture)
        lo = np.array([m.low for m in self.mixture])
        hi = np.array([m.high for m in self.mixture])
        out: list[np.ndarray] = []
        need = n
        for _ in range(1000):
            x = rng.dirichlet(np.ones(k), size=max(4 * need, 64)) * self.mixture_total
            ok = np.all((x >= lo - 1e-12) & (x <= hi + 1e-12), axis=1)
            out.append(x[ok][:need])
            need -= int(min(ok.sum(), need))
            if need == 0:
                return np.vstack(out)
        raise RuntimeError("could not sample the mixture: bounds are too tight")

    def contains(self, df: pd.DataFrame, tol: float = 1e-6) -> np.ndarray:
        ok = np.ones(len(df), dtype=bool)
        for v in self.continuous:
            ok &= (df[v.name] >= v.low - tol) & (df[v.name] <= v.high + tol)
        if self.mixture:
            for m in self.mixture:
                ok &= (df[m.name] >= m.low - tol) & (df[m.name] <= m.high + tol)
            s = df[[m.name for m in self.mixture]].sum(axis=1)
            ok &= np.abs(s - self.mixture_total) <= 1e-3 * max(self.mixture_total, 1.0)
        return np.asarray(ok)

    def to_unit(self, df: pd.DataFrame) -> np.ndarray:
        """Scale recipes to [0, 1] per variable: the coordinates the GP sees."""
        cols = []
        for v in self.continuous:
            cols.append((df[v.name].to_numpy(float) - v.low) / (v.high - v.low))
        for m in self.mixture:
            cols.append(df[m.name].to_numpy(float) / self.mixture_total)
        return np.column_stack(cols)

    def round(self, df: pd.DataFrame) -> pd.DataFrame:
        """Round to pipetting precision while keeping the mixture sum exact."""
        df = df.copy()
        for v in self.continuous:
            df[v.name] = df[v.name].round(self.decimals)
        if self.mixture:
            names = [m.name for m in self.mixture]
            r = df[names].round(self.decimals)
            # put the rounding residue into the largest component
            resid = self.mixture_total - r.sum(axis=1)
            idx = r.to_numpy().argmax(axis=1)
            arr = r.to_numpy(dtype=float, copy=True)
            arr[np.arange(len(arr)), idx] += resid.to_numpy()
            df[names] = np.round(arr, self.decimals)
        return df


def _latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u
