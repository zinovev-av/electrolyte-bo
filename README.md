# electrolyte-bo

[![tests and figures](https://github.com/zinovev-av/electrolyte-bo/actions/workflows/ci.yml/badge.svg)](https://github.com/zinovev-av/electrolyte-bo/actions/workflows/ci.yml)

**Closed-loop Bayesian optimisation of electrolyte composition for ionic conductivity.**

A small, dependency-light Python toolkit for the core loop of a self-driving lab
(in the spirit of CMU's *Clio* robot, Dave et al., *Nat. Commun.* 2022, [doi:10.1038/s41467-022-32938-1](https://doi.org/10.1038/s41467-022-32938-1)):

```
   ┌──────────────┐  recipes   ┌──────────────────────┐
   │  optimiser   │ ─────────▶ │  lab (robot / human) │
   │ GP + EI/UCB  │ ◀───────── │  mix, cure, measure  │
   └──────────────┘ conductivity └──────────────────────┘
```

**Author:** Aleksandr Zinovev · **Related projects:**
[gpe-insitu-database](https://github.com/zinovev-av/gpe-insitu-database) (what conductivity in-situ gels reach) ·
[anode-free-gel-model](https://github.com/zinovev-av/anode-free-gel-model) (how conductive a gel must be for a cell to work)

It works the same whether the "lab" is a simulator, a liquid-handling robot or a
person with a pipette and a conductivity cell: the optimiser reads a CSV of
measurements and writes the next recipes to try.

## What is inside

| module | what it does |
|---|---|
| `space.py` | design space from a JSON file: continuous variables + a mixture group whose fractions sum to 1, with per-component bounds |
| `data.py` | reads/writes the measurement CSV; empty target cells = *pending* samples |
| `optimizer.py` | Gaussian process (Matérn 5/2, ARD, learned noise) + Expected Improvement or UCB; batch proposals with the Kriging-believer heuristic; never re-suggests pending recipes |
| `virtual_lab.py` | an offline "virtual lab" used for testing and benchmarking (see below) |
| `campaign.py` | runs a full propose → measure → update campaign against the virtual lab |
| `cli.py` | `electrolyte-bo suggest / status / simulate` |

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # 8 tests, ~10 s
python scripts/run_benchmark.py          # BO vs random, 20 campaigns each, ~30 s
```

The GitHub Action runs the tests and the benchmark on every push and commits the
fresh figures, so the plots below are always produced by the code in this repository.

## Results on the virtual lab

Task: maximise ionic conductivity **at −20 °C** by choosing the LiPF6
concentration (0.2–2.0 mol/L) and how to blend three stock solvent systems
(EC:DMC 1:1, EC:EMC 3:7, EMC:FEC 19:1). Every measurement has 3 % noise.
Each campaign starts from the same 6 random recipes, then proposes batches of 4,
for 40 experiments in total. 20 independent campaigns per strategy.

![convergence](figures/convergence.png)

| after 40 experiments | Bayesian optimisation | random search |
|---|---|---|
| median conductivity of the recipe it recommends | **3.70 mS/cm** | 3.57 mS/cm |
| worst campaign | 3.56 mS/cm | 3.46 mS/cm |
| campaigns within 2 % of the true optimum (3.72 mS/cm) | **15 / 20** | 3 / 20 |
| … already after 20 experiments | 9 / 20 | 1 / 20 |

The optimiser concentrates its experiments around the optimum after a few rounds:

![landscape](figures/landscape.png)

and its surrogate model predicts unseen recipes well (R² = 0.92). The model is
least accurate in the corner it had no reason to explore (EC:EMC-rich blends),
which is exactly the expected behaviour of an optimiser as opposed to a mapper:

![parity](figures/parity.png)

### How the virtual lab is built (read this before quoting numbers)

* Each stock solvent system follows the **published conductivity fit of
  Landesfeind & Gasteiger**, *J. Electrochem. Soc.* 166, A3079 (2019),
  [doi:10.1149/2.0571912jes](https://doi.org/10.1149/2.0571912jes), as a function
  of LiPF6 concentration and temperature (parameters as tabulated in PyBaMM).
* How the three systems behave **when blended is an assumption**, not data:
  log-linear mixing plus small invented pairwise excess terms, chosen so that
  the optimum lies inside the composition triangle, as in Clio's real campaign.
* So the benchmark shows that the *loop* works and how sample-efficient it is.
  It does not predict which real blend is best.

## Using it with real measurements

1. **Describe the design space.** `examples/space_gel_insitu.json` is a first
   proposal for my in-situ gel (acrylamide + PEGDA-700, AIBN, LiTFSI in a nitrile
   melt) around the 2025 recipe of 15 wt % polymer and 2 M LiTFSI in succinonitrile:

   | variable | range | |
   |---|---|---|
   | `polymer_wt_pct` | 5–25 | wt % of AM + PEGDA in the precursor |
   | `pegda_frac` | 0.1–0.9 | cross-linker share of the monomer mass |
   | `litfsi_molL` | 0.5–2.5 | mol/L in the liquid |
   | `aibn_wt_pct` | 0.5–3 | initiator, wt % of the monomer |
   | `cure_temp_C` | 55–80 | curing temperature |
   | `w_SN`, `w_ADN`, `w_FEC` | sum to 1; ADN ≤ 0.5, FEC ≤ 0.1 | solvent blend: succinonitrile, adiponitrile, FEC |

   The support membrane, cell and measuring temperature are kept fixed (the
   [database](https://github.com/zinovev-av/gpe-insitu-database) shows the membrane
   can dominate the result, so it must not change between rows). Edit names and
   bounds freely: variables that must add up go into `"mixture"`, everything
   else into `"continuous"`.
2. **Record measurements** in a CSV like `data/TEMPLATE_measurements.csv`:

   | column | required | meaning |
   |---|---|---|
   | `sample_id` | recommended | any label, e.g. `S-014` |
   | one column per design variable | yes | names and units exactly as in the JSON |
   | `conductivity_mS_cm` | yes | measured value in mS/cm; **leave empty** for a sample that is planned but not measured yet |
   | `membrane`, `thickness_um`, `R_ohm`, `temperature_C`, `date`, `notes`, … | no | kept, ignored by the optimiser |

   * Replicates = several rows with the same recipe; the GP learns the noise from them.
   * Mixture fractions in a row must add up to `mixture_total` (±0.1 %).
3. **Ask for the next batch:**

   ```bash
   electrolyte-bo suggest --space my_space.json --data my_measurements.csv -n 4 --append
   ```

   This prints 4 recipes with the predicted conductivity and a 95 % interval, and
   appends them to the CSV as pending rows. With fewer than 3 measured samples it
   proposes a space-filling starting design instead.
4. Prepare and measure them, type the values into the empty cells, repeat.
   `electrolyte-bo status ...` shows the best recipe so far.

`--acq ucb` switches to a more exploratory acquisition; `log_target: true`
(default) makes the optimiser work on log10(conductivity), which suits a
quantity that spans orders of magnitude.

## Roadmap

- [ ] replace the virtual lab's mixing assumption with measured data
      (e.g. the open [CALiSol-23](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11237020/) dataset, *Sci. Data* 2024,
      or the 5035-measurement EC/PC/EMC/LiPF6 dataset of Rahmanian et al., *Sci. Data* 2023,
      [doi:10.1038/s41597-023-01936-3](https://doi.org/10.1038/s41597-023-01936-3))
- [ ] real measurements of gel polymer electrolytes
- [ ] multi-objective optimisation (conductivity vs. electrochemical stability window or cost)
- [ ] driver for an automated pipetting / conductivity setup

## License

MIT
