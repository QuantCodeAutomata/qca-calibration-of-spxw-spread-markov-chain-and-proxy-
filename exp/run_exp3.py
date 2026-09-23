"""
Experiment 3 runner: Three-step rebate design and LUB computation.

Loads calibrated inputs from Exp 1/2, solves the target-policy QVI,
computes verification gaps and LUB rebate curves, and produces Figure-4-style plots.

Outputs:
  - results/lub_bid_opt1.csv, lub_ask_opt1.csv, etc.
  - results/plots/exp3_lub_*.png
  - results/plots/exp3_verification_gap_*.png
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.exp2.qvi_solver import (
    QVISolver,
    build_default_intensities,
    build_default_generator,
)
from src.exp2.state_space import (
    build_delta_grid,
    spread_state_from_index,
    N_STATES,
    N_SPREAD,
)
from src.exp2.operators import build_lambda_arrays
from src.exp3.rebate_design import (
    build_rebate_arrays,
    aggressive_rebate_rate,
    TICK,
)
from src.exp3.lub_computation import (
    compute_lub,
    summarize_lub,
    check_feasibility,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def _load_calibration_inputs() -> tuple:
    """Load Q, intensities, and deltas from Exp 1 outputs or fall back to defaults."""
    Q = None
    intensities = None

    q_path = os.path.join(RESULTS_DIR, "Q_matrix.csv")
    if os.path.exists(q_path):
        try:
            Q = pd.read_csv(q_path, header=0).values.astype(float)
            logger.info("Loaded Q from %s.", q_path)
        except Exception as exc:
            logger.warning("Could not load Q: %s – using default.", exc)

    # Paper Exp-3 inputs mandate Δ¹=0.50, Δ²=0.45 (multiples of 0.05 for grid
    # consistency). Exp-1 computed 0.48 which is off-grid; always use paper values.
    delta_1, delta_2 = 0.50, 0.45
    logger.info("Using paper-specified deltas: Δ¹=%.2f, Δ²=%.2f.", delta_1, delta_2)

    intens_path = os.path.join(RESULTS_DIR, "intensity_table_isotonic.csv")
    if os.path.exists(intens_path):
        try:
            itab = pd.read_csv(intens_path, index_col=[0, 1, 2])
            intensities = {}
            for (opt_id, side, alpha), row in itab.iterrows():
                for col in row.index:
                    d_val = int(col.split("=")[1])
                    v = row[col]
                    intensities[(int(opt_id), d_val, str(side), int(alpha))] = (
                        float(v) if not pd.isna(v) else None
                    )
            logger.info("Loaded intensities from %s.", intens_path)
        except Exception as exc:
            logger.warning("Could not load intensities: %s – using defaults.", exc)

    return Q, intensities, delta_1, delta_2


def _build_rebate_arrays_for_solver() -> dict:
    """Build rebate arrays for the vectorised make-control term.

    Shape: (opt_id, side) → np.ndarray shape (36,).
    The aggressive rebate rate F(1, d) = 0.1*(d-1)*δ is broadcast over
    all joint spread states indexed by the option's own spread d^i.
    """
    rebate_arr: dict = {}
    d1_ticks = np.array([spread_state_from_index(j)[0] for j in range(N_STATES)])
    d2_ticks = np.array([spread_state_from_index(j)[1] for j in range(N_STATES)])
    for opt_id, d_arr in [(1, d1_ticks), (2, d2_ticks)]:
        reb = np.array([aggressive_rebate_rate(int(d)) for d in d_arr])
        for side in ("bid", "ask"):
            rebate_arr[(opt_id, side)] = reb
    return rebate_arr


def run(N_solve: int = 200) -> dict:
    """Run Experiment 3 end-to-end.

    Parameters
    ----------
    N_solve : int – QVI time steps (paper uses 2000; 200 is enough for qualitative results).

    Returns
    -------
    dict – summary results.
    """
    results: dict = {}

    # ── Load calibration inputs ─────────────────────────────────────────────
    Q_cal, intens_cal, delta_1, delta_2 = _load_calibration_inputs()
    Q = Q_cal if Q_cal is not None else build_default_generator()
    intensities = intens_cal if intens_cal is not None else build_default_intensities()

    lambda_bid, lambda_ask = build_lambda_arrays(intensities)
    rebates = build_rebate_arrays()
    z_grid = build_delta_grid()

    # ── Step (b): solve target-policy QVI ──────────────────────────────────
    logger.info("=== EXP 3 STEP (b): Solving target-policy QVI (N=%d steps) ===", N_solve)

    # Target policy: α̅ = 1 whenever d^i > 1; at d=1 QVISolver forces α=0 automatically
    target_alpha = {
        (1, "bid"): 1, (1, "ask"): 1,
        (2, "bid"): 1, (2, "ask"): 1,
    }
    reb_for_solver = _build_rebate_arrays_for_solver()

    solver = QVISolver(
        T=10.0, N=N_solve, gamma=5.0, gamma_prime=5.0, rho=1.0,
        delta_bar=15.0, delta_1=delta_1, delta_2=delta_2,
        ell_bar=3, eps=1e-3, eps_tilde=1e-5,
        Q=Q, intensities=intensities,
        target_alpha=target_alpha,
        rebate_arrays=reb_for_solver,
    )

    t0 = time.time()
    phi_all = solver.solve(store_all=True)   # shape (N+1, 36, Nz)
    elapsed = time.time() - t0
    logger.info("Target-policy QVI solved in %.1f s, phi shape=%s", elapsed, phi_all.shape)
    results["target_solve_time_s"] = elapsed

    # ── Step (c): compute LUB curves ────────────────────────────────────────
    logger.info("=== EXP 3 STEP (c): Computing LUB curves ===")
    t1 = time.time()
    lub = compute_lub(phi_all, lambda_bid, lambda_ask, solver.nbrs, z_grid, rebates=rebates)
    elapsed_lub = time.time() - t1
    logger.info("LUB computation done in %.1f s.", elapsed_lub)
    results["lub_compute_time_s"] = elapsed_lub

    # ── Summarize and feasibility ────────────────────────────────────────────
    summarize_lub(lub, z_grid)
    feasible = check_feasibility(lub, z_grid)
    results["positive_lub_regions_exist"] = feasible

    # ── Persist outputs ──────────────────────────────────────────────────────
    _save_lub_tables(lub, z_grid)
    logger.info("=== EXP 3: Generating LUB plots ===")
    _plot_lub_curves(lub, z_grid, rebates)
    _plot_verification_gaps(lub, z_grid)

    # ── Collect summary stats ────────────────────────────────────────────────
    for key, arr in lub.items():
        opt_id, d_tick, side = key
        valid = arr[~np.isnan(arr)]
        if len(valid) > 0:
            results[f"LUB_opt{opt_id}_d{d_tick}_{side}_min"] = float(valid.min())
            results[f"LUB_opt{opt_id}_d{d_tick}_{side}_max"] = float(valid.max())

    return results


def _save_lub_tables(lub: dict, z_grid: np.ndarray) -> None:
    """Save LUB arrays to CSV files."""
    for opt_id in (1, 2):
        for side in ("bid", "ask"):
            rows = {}
            for d_tick in range(2, N_SPREAD + 1):
                key = (opt_id, d_tick, side)
                arr = lub.get(key)
                if arr is not None:
                    rows[f"d={d_tick}"] = arr
            df = pd.DataFrame(rows, index=z_grid)
            df.index.name = "portfolio_delta"
            path = os.path.join(RESULTS_DIR, f"lub_{side}_opt{opt_id}.csv")
            df.to_csv(path)
            logger.info("Saved %s.", path)


def _plot_lub_curves(
    lub: dict,
    z_grid: np.ndarray,
    rebates: dict,
) -> None:
    """Figure-4-style LUB curves for each option and side."""
    for opt_id in (1, 2):
        for side in ("bid", "ask"):
            fig, ax = plt.subplots(figsize=(10, 6))
            cmap = plt.cm.viridis
            d_ticks = list(range(2, N_SPREAD + 1))
            colors = cmap(np.linspace(0, 1, len(d_ticks)))

            for color, d_tick in zip(colors, d_ticks):
                key = (opt_id, d_tick, side)
                arr = lub.get(key)
                if arr is None:
                    continue
                F_agg = aggressive_rebate_rate(d_tick)
                ax.plot(
                    z_grid, arr,
                    label=f"d={d_tick} ticks (F_agg={F_agg:.3f})",
                    color=color, linewidth=2,
                )
                # Reference: aggressive rebate level
                ax.axhline(F_agg, color=color, linestyle="--", linewidth=0.8, alpha=0.5)

            ax.axhline(0, color="black", linestyle="-", linewidth=1.2)
            ax.set_xlabel("Portfolio Delta Δ^π", fontsize=11)
            ax.set_ylabel("LUB rebate rate ($/s)", fontsize=11)
            ax.set_title(
                f"LUB^{{{side},{opt_id}}} – Option {opt_id} (K={'4225' if opt_id==1 else '4230'})",
                fontsize=12, fontweight="bold",
            )
            ax.legend(fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)

            path = os.path.join(PLOTS_DIR, f"exp3_lub_{side}_opt{opt_id}.png")
            plt.tight_layout()
            plt.savefig(path, dpi=120)
            plt.close()
            logger.info("Saved %s.", path)


def _plot_verification_gaps(lub: dict, z_grid: np.ndarray) -> None:
    """Plot LUB sign structure: positive regions (aggressive optimal) vs negative."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    d_ref = 2   # show for d=2 ticks (most informative for monotonicity)

    for row_idx, opt_id in enumerate((1, 2)):
        for col_idx, side in enumerate(("bid", "ask")):
            ax = axes[row_idx, col_idx]
            key = (opt_id, d_ref, side)
            arr = lub.get(key)
            if arr is None:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                continue

            # Colour by sign
            pos_mask = arr >= 0
            neg_mask = arr < 0

            ax.fill_between(
                z_grid, arr, 0,
                where=pos_mask,
                color="steelblue", alpha=0.5, label="LUB ≥ 0 (conservative rebate OK)",
            )
            ax.fill_between(
                z_grid, arr, 0,
                where=neg_mask,
                color="salmon", alpha=0.5, label="LUB < 0 (penalty needed)",
            )
            ax.plot(z_grid, arr, color="navy", linewidth=1.5)
            ax.axhline(0, color="black", linewidth=1)

            F_agg = aggressive_rebate_rate(d_ref)
            ax.axhline(F_agg, color="green", linestyle="--", linewidth=1.2,
                       label=f"Aggressive rebate F(1)={F_agg:.3f}")

            ax.set_xlabel("Δ^π", fontsize=10)
            ax.set_ylabel("LUB ($/s)", fontsize=10)
            ax.set_title(
                f"LUB opt={opt_id} d=2 {side} side",
                fontsize=11, fontweight="bold",
            )
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    fig.suptitle("LUB Sign Structure – d=2 ticks Reference", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp3_lub_sign_structure.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved %s.", path)


if __name__ == "__main__":
    r = run(N_solve=200)
    logger.info("=== EXP 3 COMPLETE. Key results: %s", {k: v for k, v in r.items() if "time" not in k})
