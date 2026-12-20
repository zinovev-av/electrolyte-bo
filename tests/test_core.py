from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from electrolyte_bo import BayesianOptimizer, DesignSpace, VirtualLab, load_measurements
from electrolyte_bo.campaign import run_campaign
from electrolyte_bo.cli import main
from electrolyte_bo.virtual_lab import LANDESFEIND_2019, landesfeind_conductivity

ROOT = Path(__file__).resolve().parents[1]


def test_landesfeind_matches_known_values():
    # LiPF6 in EC:DMC 1:1 at 25 degC peaks near 1 M at roughly 11-12 mS/cm (LP30).
    c = np.linspace(0.2, 2.0, 181)
    k = landesfeind_conductivity(c, 298.15, LANDESFEIND_2019["frac_EC_DMC_1_1"])
    assert 0.8 < c[k.argmax()] < 1.1
    assert 11 < k.max() < 12.5


def test_space_sampling_respects_constraints():
    space = DesignSpace.from_json(ROOT / "examples" / "space_gel_insitu.json")
    x = space.sample(500, np.random.default_rng(0))
    assert space.contains(x).all()
    r = space.round(x)
    mix = [m.name for m in space.mixture]
    assert np.allclose(r[mix].sum(axis=1), 1.0, atol=1e-9)


def test_infeasible_mixture_rejected():
    with pytest.raises(ValueError):
        DesignSpace.from_dict({"mixture": [{"name": "a", "low": 0.6}, {"name": "b", "low": 0.6}]})


def test_template_csv_loads_with_pending_row():
    space = DesignSpace.from_json(ROOT / "examples" / "space_gel_insitu.json")
    m = load_measurements(ROOT / "data" / "TEMPLATE_measurements.csv", space)
    assert len(m.done) == 0 and len(m.pending) == 2


def test_suggestions_are_valid_and_distinct():
    lab = VirtualLab(seed=0)
    rng = np.random.default_rng(0)
    done = lab.space.sample(10, rng)
    y = np.log10(lab.measure(done))
    s = BayesianOptimizer(lab.space, seed=0, n_candidates=1000).suggest(done, y, n=4)
    assert len(s) == 4
    assert lab.space.contains(s).all()
    assert len(s[lab.space.names].drop_duplicates()) == 4
    assert (s["pred_conductivity_mS_cm_low"] <= s["pred_conductivity_mS_cm_high"]).all()


def test_bo_beats_random_on_average():
    bo = [run_campaign("bo", budget=24, seed=s).best_true_so_far.iloc[-1] for s in range(4)]
    rnd = [run_campaign("random", budget=24, seed=s).best_true_so_far.iloc[-1] for s in range(4)]
    assert np.mean(bo) > np.mean(rnd)


def test_cli_suggest_appends_pending(tmp_path, capsys):
    lab = VirtualLab(seed=1)
    df = lab.space.round(lab.space.sample(6, np.random.default_rng(1)))
    df["conductivity_mS_cm"] = lab.measure(df)
    csv = tmp_path / "m.csv"
    df.to_csv(csv, index=False)
    rc = main(["suggest", "--space", str(ROOT / "examples" / "space_virtual_lab.json"),
               "--data", str(csv), "-n", "3", "--append"])
    assert rc == 0
    out = pd.read_csv(csv)
    assert len(out) == 9 and out["conductivity_mS_cm"].isna().sum() == 3
    # a second call must not repeat the pending recipes
    main(["suggest", "--space", str(ROOT / "examples" / "space_virtual_lab.json"),
          "--data", str(csv), "-n", "3", "--append"])
    out = pd.read_csv(csv)
    names = lab.space.names
    assert len(out[names].drop_duplicates()) == len(out)


def test_cli_starts_with_space_filling_design(tmp_path, capsys):
    csv = tmp_path / "m.csv"
    csv.write_text((ROOT / "data" / "TEMPLATE_measurements.csv").read_text())
    main(["suggest", "--space", str(ROOT / "examples" / "space_gel_insitu.json"),
          "--data", str(csv), "-n", "6", "--append"])
    space = DesignSpace.from_json(ROOT / "examples" / "space_gel_insitu.json")
    m = load_measurements(csv, space)
    assert len(m.pending) == 8
