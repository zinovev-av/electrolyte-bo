"""A *virtual lab* used to test and demonstrate the optimisation loop offline.

The robot in this toy lab does what Clio does: it blends three stock solvent
systems and dissolves LiPF6 at a chosen concentration, then measures ionic
conductivity at a fixed temperature.

Ground truth
------------
* Each stock solvent system follows the published conductivity fit of
  Landesfeind & Gasteiger (2019), J. Electrochem. Soc. 166, A3079
  (doi:10.1149/2.0571912jes), as a function of LiPF6 concentration ``c`` and
  temperature ``T``:

  - ``A``: EC:DMC 1:1 (w/w)
  - ``B``: EC:EMC 3:7 (w/w)
  - ``C``: EMC:FEC 19:1 (w/w)

* **Assumption, not measured data:** blends follow a log-linear mixing rule
  with small pairwise excess terms (Redlich-Kister style),
  ``log10 k_mix = sum_i w_i log10 k_i(c, T) + sum_{i<j} a_ij w_i w_j``,
  so the best recipe lies inside the triangle, as it did for Clio.
  The ``a_ij`` values are invented to make the benchmark non-trivial.

* Every "measurement" carries multiplicative noise (default 3 %), comparable
  to repeat conductivity measurements with a dip cell.

Swap this class for a real instrument (or for Sasha's CSV) and the rest of the
loop does not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .space import Continuous, DesignSpace, MixtureComponent

# Landesfeind & Gasteiger 2019 conductivity fit parameters p1..p6, as tabulated in PyBaMM 22.x.
LANDESFEIND_2019 = {
    "frac_EC_DMC_1_1": (7.98e-1, 2.28e2, -1.22, 5.09e-1, -4.00e-3, 3.79e-3),
    "frac_EC_EMC_3_7": (5.21e-1, 2.28e2, -1.06, 3.53e-1, -3.59e-3, 1.48e-3),
    "frac_EMC_FEC_19_1": (2.51e-2, 1.75e2, 1.23, 2.05e-1, -8.81e-2, 2.83e-3),
}


def landesfeind_conductivity(c_molL, T_K, p) -> np.ndarray:
    """Conductivity in mS/cm of LiPF6 at concentration c (mol/L) and temperature T (K)."""
    p1, p2, p3, p4, p5, p6 = p
    c = np.asarray(c_molL, float)
    A = p1 * (1 + (T_K - p2))
    B = 1 + p3 * np.sqrt(c) + p4 * (1 + p5 * np.exp(1000 / T_K)) * c
    C = 1 + c**4 * (p6 * np.exp(1000 / T_K))
    return A * c * B / C


def default_space() -> DesignSpace:
    return DesignSpace(
        continuous=[Continuous("c_LiPF6_molL", 0.2, 2.0, "mol/L")],
        mixture=[MixtureComponent(n, 0.0, 1.0) for n in LANDESFEIND_2019],
        target="conductivity_mS_cm",
        log_target=True,
        decimals=3,
    )


@dataclass
class VirtualLab:
    temperature_C: float = -20.0  # low-temperature electrolyte: a typical goal
    noise: float = 0.03  # relative standard deviation of one measurement
    excess: dict = field(
        default_factory=lambda: {(0, 1): 0.05, (0, 2): 0.35, (1, 2): 0.20}
    )
    seed: int = 0

    def __post_init__(self) -> None:
        self.space = default_space()
        self.rng = np.random.default_rng(self.seed)
        self.n_measured = 0

    def true_conductivity(self, recipes: pd.DataFrame) -> np.ndarray:
        T = self.temperature_C + 273.15
        c = recipes["c_LiPF6_molL"].to_numpy(float)
        names = list(LANDESFEIND_2019)
        w = recipes[names].to_numpy(float)
        w = w / w.sum(axis=1, keepdims=True)
        logk = sum(
            w[:, i] * np.log10(landesfeind_conductivity(c, T, LANDESFEIND_2019[n]))
            for i, n in enumerate(names)
        )
        for (i, j), a in self.excess.items():
            logk = logk + a * w[:, i] * w[:, j]
        return 10**logk

    def measure(self, recipes: pd.DataFrame) -> np.ndarray:
        """Noisy measurement, as the instrument would return it."""
        k = self.true_conductivity(recipes)
        self.n_measured += len(recipes)
        return k * np.exp(self.rng.normal(0.0, self.noise, len(k)))

    def optimum(self, n: int = 200_000) -> tuple[pd.Series, float]:
        """Brute-force the true optimum (only possible because the lab is virtual)."""
        rng = np.random.default_rng(12345)
        X = self.space.sample(n, rng)
        k = self.true_conductivity(X)
        i = int(np.argmax(k))
        return X.iloc[i], float(k[i])
