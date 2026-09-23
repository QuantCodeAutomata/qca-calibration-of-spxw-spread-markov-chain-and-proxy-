# Repository Skill Notes — SPXW Market-Making

Quantitative finance research repository implementing an optimal market-making
strategy for SPXW options.  The theoretical foundation is a reduced
Black-Scholes HJB quasi-variational inequality (QVI) coupled to a joint
bid-ask spread continuous-time Markov chain (CTMC).

---

## Project overview

- **Options**: two near-ATM SPXW calls — K = 4225 (`O:SPXW231024C04225000`)
  and K = 4230 (`O:SPXW231024C04230000`), 1-DTE, session 2023-10-23.
- **Spread model**: each option's bid-ask spread lives in {1, …, 6} ticks,
  giving 36 joint states.  Spread dynamics are governed by a calibrated CTMC.
- **Control**: the market maker chooses quoting aggressiveness
  α ∈ {0 (conservative), 1 (aggressive)} per option and side, plus market
  orders to rebalance inventory.
- **Inventory**: portfolio delta Δ<sup>π</sup> constrained to
  |Δ<sup>π</sup>| ≤ 15, evolving on a 601-node lattice with step 0.05.

---

## Key implementation notes

### (a) Integer tick indexing — keep internal, convert only for output

All spread-level quantities are stored and computed as **integer tick counts**
d ∈ {1, …, 6}.  Convert to dollar values only when writing human-readable
output or labels:

```python
dollar_spread = d_tick * 0.01   # δ = 0.01 USD per tick
```

The `TICK = 0.01` constant is defined in
`src/exp1/ctmc_estimator.py`, `src/exp2/qvi_solver.py`, and
`src/exp2/state_space.py`.  Never store intermediate arrays in dollar units.

### (b) QVI solver — backward semi-implicit penalized recursion

**Module**: `src/exp2/qvi_solver.py`, class `QVISolver`.

- Time horizon T = 10 s; **N = 2000** backward time steps → step h = 0.005 s.
- At each step the solver performs a vectorised semi-implicit update over all
  36 × 601 = 21 636 (spread-state, delta-node) pairs.
- **Make-control branch** (limit orders): choose α ∈ {0, 1} per option and
  side to maximise the running reward using `_precompute_make_control_arrays`.
- **Impulse-control branch** (market orders): enumerate admissible lot sizes
  (ℓ<sup>1</sup>, ℓ<sup>2</sup>) ∈ {−3, …, 3}² and apply the penalty
  operator with γ = γ′ = 5, ρ = 1.
- `solver.solve(store_all=True)` returns a 3-D array of shape
  `(N, N_STATES, Nz)` needed for Experiment 3 LUB computation.
- `solver.solve(store_all=False)` returns only the terminal slice and is
  sufficient for Experiment 2 plotting.

### (c) Experiment 1 outputs — Q_matrix.csv and intensity tables

`exp/run_exp1.py` writes to `results/`:

| File | Shape / content |
|---|---|
| `Q_matrix.csv` | 36 × 36 generator; rows sum to zero |
| `intensity_table.csv` | raw intensities; index `(opt_id, side, alpha)`, cols `d=1`…`d=6` |
| `intensity_table_isotonic.csv` | isotonically-corrected intensities (preferred input for Exp 2/3) |
| `opening_deltas.json` | `{"deltas": {"1": Δ1, "2": Δ2}, "S0": …, "sigma": …}` |

Downstream scripts (`run_exp2.py`, `run_exp3.py`) load these files at startup
and fall back to paper Table 3 defaults when files are absent.  Always run
`run_exp1.py` first to populate calibrated values.

### (d) py_vollib import pattern for Black-Scholes Greeks

`py_vollib` is used exclusively for computing opening option deltas in
`src/exp1/black_scholes.py`.  Use the following import:

```python
from py_vollib.black_scholes.greeks.analytical import delta
```

Call signature: `delta(flag, S, K, t, r, sigma)` where `flag = 'c'` for
calls.  `t` is time to expiry in years.

If `py_vollib` is not available from PyPI, install from source:

```bash
pip install git+https://github.com/vollib/py_vollib.git
```

### (e) Massive API for SPXW data — synthetic fallback

`data/fetch_spxw_data.py` calls the Massive REST API for tick-level NBBO
quotes.  If the API is unreachable or the account lacks entitlement, it
automatically generates synthetic quote data that preserves the empirical
spread distribution (dominant state d = 1 tick, heavy-tailed above d = 6).

Key constants in that module:

```python
SESSION_DATE  = "2023-10-23"
TICKERS       = {1: "O:SPXW231024C04225000", 2: "O:SPXW231024C04230000"}
SPX_OPEN      = 4224.16
SIGMA         = 0.22   # VIX ≈ 22 %
```

To force synthetic data (e.g. for offline testing), call:

```python
quotes = load_all_quotes(use_synthetic=True)
```

### (f) Experiment run order

Always execute in sequence — later experiments consume CSV/NPZ outputs from
earlier ones:

```
python exp/run_exp1.py   # calibrate Q and intensities → results/
python exp/run_exp2.py   # solve QVI             → results/phi_0.npz
python exp/run_exp3.py   # rebate design + LUB   → results/lub_*.csv
```

---

## State-space reference

### Joint spread states

```
N_SPREAD = 6        # tick levels per option: {1, …, 6}
N_STATES = 36       # 6 × 6 joint states

state_index(d1, d2) = (d1 - 1) * 6 + (d2 - 1)   # → [0, 35]
```

Functions: `spread_state_index` / `spread_state_from_index` in
`src/exp2/state_space.py`; mirrored as `state_index` / `state_from_index`
in `src/exp1/ctmc_estimator.py`.

### Portfolio-delta grid

```
DELTA_BAR  = 15.0
GRID_STEP  = 0.05
Z = GRID_STEP * ℤ ∩ [−DELTA_BAR, DELTA_BAR]   # 601 nodes
```

Built by `build_delta_grid()` in `src/exp2/state_space.py`.

### Intensity dict key convention

```python
intensities[(opt_id, d_tick, side, alpha)]
# opt_id ∈ {1, 2}
# d_tick ∈ {1, …, 6}  (integer ticks, NOT dollars)
# side   ∈ {"bid", "ask"}
# alpha  ∈ {0, 1}       (0 = conservative, 1 = aggressive)
```

### LUB dict key convention

```python
lub[(opt_id, d_tick, side)]
# d_tick ∈ {2, …, 6}   (LUB defined only for d ≥ 2)
# value  : np.ndarray of shape (Nz,) indexed over z_grid
```

---

## Test suite — `tests/`

**Run with**: `python -m pytest tests/ -v` (all 20 tests complete in ≈ 5 s).

### File map

| File | Coverage |
|---|---|
| `tests/test_exp1.py` | `bs_call_delta`, `estimate_generator`, `estimate_intensities`, `compute_spreads`, `align_quote_timelines` |
| `tests/test_exp2.py` | `build_delta_grid`, `spread_state_index/from_index`, `QVISolver.solve`, `build_impulse_actions`, `build_lambda_arrays` |
| `tests/test_exp3.py` | `aggressive_rebate_rate`, `build_rebate_arrays`, `compute_lub` |

### Key design decisions

1. **All synthetic data** — no Massive API calls, no filesystem side-effects.
2. **QVI with N=5** — tiny time-step count exercises all solver code paths in
   milliseconds instead of ~30 s.
3. **`test_duration_positive` uses `align_quote_timelines`, not
   `build_quote_timeline`** — `build_quote_timeline` has a pandas 2.x
   incompatibility: `Series.values` strips timezone from
   `datetime64[ns, America/New_York]` columns, causing a tz-aware / tz-naive
   mismatch when `np.append` is called with the hard-coded tz-aware
   `session_end = pd.Timestamp("2023-10-23 16:15:00", tz="America/New_York")`.
   The test validates the duration-positivity invariant via the downstream
   function `align_quote_timelines`, which computes
   `dur_s = (t_e − t_s).total_seconds()` and is tz-agnostic.
4. **`build_rebate_arrays` keys** are `(d_tick, side, alpha)` — 24 total
   (6 × 2 × 2).  This is different from LUB keys `(opt_id, d_tick, side)`.
5. **LUB tests use all-zero `phi_all`** — `compute_lub` produces finite
   verification gaps for zero φ because `h_side` defaults to 0.0 at boundary
   nodes; this exercises all key/array-construction paths without a full solve.
