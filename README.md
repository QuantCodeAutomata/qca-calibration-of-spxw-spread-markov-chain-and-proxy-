# SPXW Market-Making: Control Theory Implementation

Numerical implementation of an optimal market-making strategy for S&P 500
weekly options (SPXW) based on a reduced Black-Scholes Hamilton-Jacobi-Bellman
quasi-variational inequality (HJB QVI) with a spread-state continuous-time
Markov chain (CTMC).

## Overview

This repository reproduces the three-experiment pipeline from the paper
*Optimal Market-Making for SPXW Options under a Reduced Black-Scholes QVI with
Spread-State Markov Chain*.  The market maker simultaneously quotes on two
near-ATM SPXW calls (strikes K = 4225 and K = 4230, 1-DTE, session
2023-10-23) and controls inventory risk via a portfolio-delta bound
|Δ<sup>π</sup>| ≤ 15.

The core model couples:

- a **36-state joint spread CTMC** — the bid-ask spread of each option takes
  values in {1, …, 6} ticks (0.01 USD per tick), giving 6 × 6 = 36 joint
  states;
- a **reduced HJB QVI** solved on the portfolio-delta grid
  Z = 0.05ℤ ∩ [−15, 15]; and
- an **execution intensity model** that maps (spread level, quoting side,
  aggressiveness α ∈ {0, 1}) to a Poisson fill rate.

Rebate design in Experiment 3 finds the least upper bound (LUB) on the
per-fill rebate rate that incentivises aggressive quoting at every delta node.

```
data/
  fetch_spxw_data.py      ← Massive API fetch + synthetic fallback
exp/
  run_exp1.py             ← Experiment 1 runner
  run_exp2.py             ← Experiment 2 runner
  run_exp3.py             ← Experiment 3 runner
src/
  exp1/                   ← CTMC calibration modules
  exp2/                   ← QVI solver modules
  exp3/                   ← Rebate design and LUB modules
results/                  ← All deliverable outputs (CSV, NPZ, PNG)
tests/                    ← Unit and integration tests
```

## Experiments

### Experiment 1 — SPXW CTMC Calibration

**Script:** `exp/run_exp1.py`

Loads tick-level NBBO quotes for the two SPXW calls via the Massive API
(falling back to synthetic data when unavailable), reconstructs 1-second
bid-ask spread time series, and estimates the joint spread model.

Steps:
1. Compute per-option bid-ask spreads in ticks; filter to the modelled range
   (1–6 ticks).
2. Build aligned joint timeline of spread-state durations.
3. Compute opening Black-Scholes deltas (Δ<sup>1</sup> ≈ 0.50,
   Δ<sup>2</sup> ≈ 0.45) via `py_vollib`.
4. Estimate the 36 × 36 generator matrix **Q** by maximum-likelihood
   (occupation-time method).
5. Calibrate execution intensities λ(opt, d, side, α) from fill-proxy
   counts; apply isotonic regression post-processing to enforce
   monotone-in-spread ordering.

**Outputs** (to `results/`):

| File | Description |
|---|---|
| `Q_matrix.csv` | 36 × 36 CTMC generator matrix (rows sum to zero) |
| `intensity_table.csv` | Raw execution intensity estimates |
| `intensity_table_isotonic.csv` | Isotonically-corrected intensities |
| `opening_deltas.json` | BS deltas and opening market parameters |
| `plots/exp1_*.png` | Intraday spread, histograms, generator heatmap, intensity curves |

---

### Experiment 2 — QVI Solver

**Script:** `exp/run_exp2.py`

Numerically solves the reduced HJB QVI for the value function
φ(t, z, s) over the portfolio-delta grid and 36 spread states.

Steps:
1. Load **Q** and intensity tables from Experiment 1 outputs (falls back to
   paper Table 3 defaults when files are absent).
2. Build the portfolio-delta grid Z (601 nodes, step 0.05).
3. Run backward semi-implicit penalized recursion with N = 2000 time steps
   over horizon T = 10 s (step h = 0.005 s).
4. At each step, resolve the make-control (limit orders) and impulse-control
   (market orders) branches with penalty parameters γ = γ′ = 5, ρ = 1.

**Outputs** (to `results/`):

| File | Description |
|---|---|
| `phi_0.npz` | Value function array at t = 0, shape (36, Nz) |
| `plots/exp2_value_surface_*.png` | 3-D value-function surfaces per spread state |
| `plots/exp2_vf_diff_*.png` | Value-function difference plots (aggressive vs conservative) |

---

### Experiment 3 — Rebate Design and LUB Curves

**Script:** `exp/run_exp3.py`

Implements the three-step rebate design procedure: solves the *target-policy*
QVI (with all quotes set aggressive, α = 1), then computes the least upper
bound rebate rate LUB<sup>side,k</sup>(z, d) that makes the aggressive policy
incentive-compatible at every delta node z and spread level d.

Steps:
1. Solve the target-policy QVI (N = 200 steps for speed; paper uses 2000).
2. Compute LUB curves for each (option, side, spread level d ∈ {2,…,6})
   combination as a function of portfolio delta Δ<sup>π</sup>.
3. Check feasibility: verify that positive-LUB regions exist (aggressive
   quoting is achievable without infinite subsidy).
4. Produce Figure-4-style plots of LUB curves and LUB sign structure.

**Outputs** (to `results/`):

| File | Description |
|---|---|
| `lub_bid_opt1.csv` | LUB bid curves for option 1, columns d=2…6 |
| `lub_ask_opt1.csv` | LUB ask curves for option 1 |
| `lub_bid_opt2.csv` | LUB bid curves for option 2 |
| `lub_ask_opt2.csv` | LUB ask curves for option 2 |
| `plots/exp3_lub_*.png` | LUB curves per option and side |
| `plots/exp3_lub_sign_structure.png` | Sign structure (positive/negative LUB regions) |

## Usage

### Prerequisites

Install all dependencies (see [Dependencies](#dependencies)):

```bash
pip install -r requirements.txt
```

`py_vollib` may require installation from source if the PyPI release is
outdated:

```bash
pip install git+https://github.com/vollib/py_vollib.git
```

### Running the experiments

Experiments must be run **in order** because each stage consumes outputs from
the previous one.

```bash
# Experiment 1 – CTMC calibration (produces Q_matrix.csv, intensity tables)
python exp/run_exp1.py

# Experiment 2 – QVI solver (produces phi_0.npz)
python exp/run_exp2.py

# Experiment 3 – Rebate design and LUB curves
python exp/run_exp3.py
```

All scripts are self-contained runners that can also be imported as modules
(each exposes a `run()` function).

### Data source

Quote data is fetched from the **Massive** REST API for:

- `O:SPXW231024C04225000` — SPXW call K = 4225, expiry 2023-10-24
- `O:SPXW231024C04230000` — SPXW call K = 4230, expiry 2023-10-24

Session: 2023-10-23 09:30–16:15 ET.  If the API is unavailable or the
account lacks entitlement, `fetch_spxw_data.py` automatically falls back to
a synthetic NBBO generator that preserves the empirical spread distribution.

### Running tests

```bash
pytest tests/
```

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` | Numerical arrays and linear algebra |
| `pandas` | Time-series and tabular data handling |
| `scipy` | Isotonic regression, statistical utilities |
| `matplotlib` | All plots and figures |
| `seaborn` | Generator heatmaps |
| `numba` | JIT compilation for inner QVI loops |
| `pyarrow` | Parquet I/O for quote data cache |
| `pytest` | Test suite |
| `massive` | Massive REST API client for SPXW tick data |
| `py_vollib` | Black-Scholes Greeks (delta computation) |
| `scikit-learn` | Preprocessing utilities |
| `xgboost` | Gradient-boosted intensity models (optional) |
| `statsmodels` | Statistical diagnostics |

Full pinned list: see `requirements.txt`.

## Results

All deliverable outputs are written to `results/` and are tracked in version
control.  Intermediate cache files (`.npz` outside `results/`, `.parquet`
data caches, raw CSVs in `data/`) are excluded via `.gitignore`.

Key numerical targets from the paper (Table 3, d = 1 tick, aggressive fills):

| Option | Side | Intensity (s⁻¹) |
|---|---|---|
| K = 4225 | Ask | 0.1821 |
| K = 4225 | Bid | 0.1252 |
| K = 4230 | Ask | 0.1484 |
| K = 4230 | Bid | 0.0691 |

The QVI is solved on a 601-node delta grid with 36 spread states, yielding a
601 × 36 value-function array at each of the N = 2000 backward time steps.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
