"""Command line: ``electrolyte-bo suggest | status | simulate``.

Typical lab day::

    # 1. what should I mix next?  (adds 4 pending rows to the table)
    electrolyte-bo suggest --space examples/space_gel_insitu.json \\
                           --data data/my_measurements.csv -n 4 --append
    # 2. mix, measure, type the conductivities into the empty cells
    # 3. repeat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import append_suggestions, load_measurements
from .optimizer import BayesianOptimizer
from .space import DesignSpace


def _cmd_suggest(a: argparse.Namespace) -> int:
    space = DesignSpace.from_json(a.space)
    m = load_measurements(a.data, space)
    if len(m.done) < 3:
        print(
            f"Only {len(m.done)} measured sample(s): suggesting {a.n} space-filling "
            "recipes to start with (the model needs at least 3 points)."
        )
        sugg = space.round(space.sample(a.n, np.random.default_rng(a.seed)))
    else:
        opt = BayesianOptimizer(space, acquisition=a.acq, seed=a.seed)
        sugg = opt.suggest(m.done[space.names], m.y, n=a.n, pending=m.pending[space.names])
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(sugg.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if a.append:
        append_suggestions(a.data, sugg, space)
        print(f"\nAppended {len(sugg)} pending row(s) to {a.data}: fill in '{space.target}'.")
    if a.out:
        sugg.to_csv(a.out, index=False)
        print(f"Saved to {a.out}")
    return 0


def _cmd_status(a: argparse.Namespace) -> int:
    space = DesignSpace.from_json(a.space)
    m = load_measurements(a.data, space)
    print(f"measured: {len(m.done)}   pending: {len(m.pending)}")
    if len(m.done):
        b = m.best()
        print("best so far:")
        print(b[[c for c in ["sample_id", *space.names, space.target] if c in b.index]].to_string())
    return 0


def _cmd_simulate(a: argparse.Namespace) -> int:
    from .campaign import run_campaign

    df = run_campaign(a.strategy, budget=a.budget, batch=a.batch, seed=a.seed)
    t = "conductivity_mS_cm"
    print(df[["experiment", "round", t, "best_true_so_far"]].to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="electrolyte-bo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("suggest", help="propose the next recipes to measure")
    s.add_argument("--space", required=True, type=Path, help="design-space JSON")
    s.add_argument("--data", required=True, type=Path, help="measurement CSV")
    s.add_argument("-n", type=int, default=4, help="batch size (default 4)")
    s.add_argument("--acq", choices=["ei", "ucb"], default="ei")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--append", action="store_true", help="append as pending rows to --data")
    s.add_argument("--out", type=Path, help="also save the suggestions to this CSV")
    s.set_defaults(func=_cmd_suggest)

    st = sub.add_parser("status", help="summary of the measurement table")
    st.add_argument("--space", required=True, type=Path)
    st.add_argument("--data", required=True, type=Path)
    st.set_defaults(func=_cmd_status)

    sim = sub.add_parser("simulate", help="run one campaign against the virtual lab")
    sim.add_argument("--strategy", choices=["bo", "random"], default="bo")
    sim.add_argument("--budget", type=int, default=40)
    sim.add_argument("--batch", type=int, default=4)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--out", type=Path)
    sim.set_defaults(func=_cmd_simulate)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
