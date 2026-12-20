"""Reading and writing the measurement table (a plain CSV file).

Format (one row = one measured sample, see ``data/TEMPLATE_measurements.csv``):

=====================  ========================================================
column                 meaning
=====================  ========================================================
``sample_id``          any label, e.g. ``S-014`` (optional but recommended)
*design variables*     one column per variable named in the design-space JSON,
                       in the units declared there
``<target>``           the measured value, by default ``conductivity_mS_cm``.
                       Leave it **empty** for a sample that was suggested but
                       not measured yet: such rows are treated as *pending*.
anything else          ``date``, ``operator``, ``temperature_C``, ``notes``...
                       is kept but ignored by the optimiser
=====================  ========================================================

Replicates are simply several rows with the same recipe; the Gaussian process
treats the scatter between them as measurement noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .space import DesignSpace


@dataclass
class Measurements:
    done: pd.DataFrame  # rows with a measured target
    pending: pd.DataFrame  # suggested, not measured yet
    space: DesignSpace

    @property
    def X(self) -> np.ndarray:
        return self.space.to_unit(self.done)

    @property
    def y(self) -> np.ndarray:
        """Objective the optimiser maximises (log10 of the target if configured)."""
        v = self.done[self.space.target].to_numpy(float)
        return np.log10(v) if self.space.log_target else v

    def best(self) -> pd.Series:
        return self.done.loc[self.done[self.space.target].idxmax()]


def load_measurements(path: str | Path, space: DesignSpace) -> Measurements:
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in space.names + [space.target] if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path}: missing column(s) {missing}. Expected the design variables "
            f"{space.names} and the target column '{space.target}'."
        )
    for c in space.names:
        df[c] = pd.to_numeric(df[c], errors="raise")
    df[space.target] = pd.to_numeric(df[space.target], errors="coerce")

    inside = space.contains(df)
    if not inside.all():
        bad = df.index[~inside].tolist()
        raise ValueError(
            f"{path}: rows {bad} lie outside the design space "
            "(check the bounds and that mixture fractions add up to the total)."
        )
    if space.log_target and (df[space.target] <= 0).any():
        raise ValueError(f"{path}: log_target is on, so '{space.target}' must be > 0")

    measured = df[space.target].notna()
    return Measurements(
        done=df[measured].reset_index(drop=True),
        pending=df[~measured].reset_index(drop=True),
        space=space,
    )


def append_suggestions(path: str | Path, suggestions: pd.DataFrame, space: DesignSpace) -> None:
    """Append suggested recipes as pending rows (empty target) to the CSV."""
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path, comment="#")
    else:
        old = pd.DataFrame(columns=["sample_id"] + space.names + [space.target])
    start = len(old) + 1
    new = suggestions[space.names].copy()
    new.insert(0, "sample_id", [f"S-{i:03d}" for i in range(start, start + len(new))])
    new[space.target] = np.nan
    out = pd.concat([old, new], ignore_index=True)
    out.to_csv(path, index=False)
