"""
Experiment 2 runner: Numerical solution of the reduced QVI for two-option market-making.

Loads calibration inputs (Q, intensities, deltas) from Exp 1 outputs or uses defaults.
Saves:
  - results/phi_0.npz     : value function at t=0
  - results/plots/exp2_*.png : 3D value-function surfaces and difference plots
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

from src.exp2.qvi_solver import QVISolver, build_default_intensities, build_default_generator
from src.exp2.state_space import (
    build_delta_grid,
    spread_state_from_index,
    spread_state_index,
    N_STATES,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def _load_calibration() -> tuple:
    """Load Q, intensities, and deltas from Exp 1 outputs if available."""
    Q = None
    intensities = None

    q_path = os.path.join(RESULTS_DIR, "Q_matrix.csv")
    if os.path.exists(q_path):
        try:
            Q = pd.read_csv(q_path, header=0).values.astype(float)
            logger.info("Loaded Q from %s (shape %s).", q_path, Q.shape)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load Q from CSV: %s – using default.", exc)
            Q = None

    # Paper Exp-2 data requirements mandate Δ¹=0.50, Δ²=0.45 (both multiples of
    # 0.05) so the portfolio-delta grid is well-defined.  The Exp-1 computed
    # value (0.48) is off-grid; we always use the paper's specified values here.
    delta_1, delta_2 = 0.50, 0.45
    logger.info("Using paper-specified deltas: Δ¹=%.2f, Δ²=%.2f.", delta_1, delta_2)

    intens_path = os.path.join(RESULTS_DIR, "intensity_table_isotonic.csv")
    if os.path.exists(intens_path):
        try:
            itab = pd.read_csv(intens_path, index_col=[0, 1, 2])
            intensities = _table_to_dict(itab)
            logger.info("Loaded intensities from %s.", intens_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load intensities: %s – using defaults.", exc)

    return Q, intensities, delta_1, delta_2


def _table_to_dict(itab: pd.DataFrame) -> dict:
    """Convert intensity table DataFrame back to dict of (opt, d, side, alpha)→float."""
    intensities = {}
    for (opt_id, side, alpha), row in itab.iterrows():
        for col in row.index:
            d = int(col.split("=")[1])
            v = row[col]
            intensities[(int(opt_id), d, str(side), int(alpha))] = float(v) if not pd.isna(v) else None
    return intensities


def run(store_all: bool = False) -> dict:
    """Run Experiment 2. Returns summary dict."""
    results = {}

    # ── Load calibration inputs ─────────────────────────────────────────────
    Q_cal, intens_cal, delta_1, delta_2 = _load_calibration()
    Q = Q_cal if Q_cal is not None else build_default_generator()
    intensities = intens_cal if intens_cal is not None else build_default_intensities()

    logger.info("=== EXP 2: Building QVI solver ===")
    solver = QVISolver(
        T=10.0, N=2000, gamma=5.0, gamma_prime=5.0, rho=1.0,
        delta_bar=15.0, delta_1=delta_1, delta_2=delta_2,
        ell_bar=3, eps=1e-3, eps_tilde=1e-5,
        Q=Q, intensities=intensities,
    )
    logger.info("Delta grid: %d nodes ∈ [%.1f, %.1f].", solver.Nz, solver.z_grid[0], solver.z_grid[-1])

    # ── Solve ───────────────────────────────────────────────────────────────
    logger.info("=== EXP 2: Running backward QVI recursion (N=%d steps) ===", solver.N)
    t0 = time.time()
    phi = solver.solve(store_all=store_all)
    elapsed = time.time() - t0
    logger.info("Solve completed in %.1f s.", elapsed)
    results["solve_time_s"] = elapsed

    # ── Validate terminal condition ──────────────────────────────────────────
    logger.info("=== EXP 2: Validating terminal condition ===")
    solver.validate_terminal(phi)
    results["terminal_ok"] = True

    # ── Save φ(t=0) ─────────────────────────────────────────────────────────
    phi_0 = phi[0] if store_all else phi[0]
    phi_T_slice = phi[solver.N if store_all else 1]

    np.savez(
        os.path.join(RESULTS_DIR, "phi_0.npz"),
        phi_0=phi_0,
        phi_T=phi_T_slice,
        z_grid=solver.z_grid,
    )
    logger.info("Saved φ(t=0) → results/phi_0.npz")

    # ── Diagnostics ─────────────────────────────────────────────────────────
    logger.info("=== EXP 2: Generating value-function diagnostics ===")
    _plot_value_surfaces(phi_0, solver.z_grid)
    _plot_value_surface_3d(phi_0, solver.z_grid)
    _plot_difference_surfaces(phi_0, solver.z_grid)

    # ── Summary statistics ───────────────────────────────────────────────────
    results["phi_0_min"] = float(phi_0.min())
    results["phi_0_max"] = float(phi_0.max())
    results["phi_0_mean_d11"] = float(phi_0[spread_state_index(1, 1), :].mean())
    results["phi_0_mean_d66"] = float(phi_0[spread_state_index(6, 6), :].mean())

    # Check approximate quadratic dependence
    j11 = spread_state_index(1, 1)
    phi_center = phi_0[j11, :]
    z = solver.z_grid
    corr_z2 = float(np.corrcoef(phi_center, -z**2)[0, 1])
    results["phi_z2_correlation"] = corr_z2
    logger.info("Correlation(φ(0,z), -z²) for d=(1,1): %.4f", corr_z2)

    return results


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_value_surfaces(phi_0: np.ndarray, z_grid: np.ndarray) -> None:
    """2D value-function slices φ_d(t=0, z) for diagonal spread states."""
    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0, 1, 6))

    for k in range(1, 7):
        j = spread_state_index(k, k)
        label = f"d=({k},{k}) ticks"
        ax.plot(z_grid, phi_0[j, :], label=label, color=colors[k - 1], linewidth=1.8)

    ax.set_xlabel("Portfolio Delta Δ^π", fontsize=11)
    ax.set_ylabel("φ_d(0, Δ^π)", fontsize=11)
    ax.set_title("Reduced Value Function φ_d(t=0, z) – Diagonal Spread States", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp2_value_function_slices.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved → %s", path)


def _plot_value_surface_3d(phi_0: np.ndarray, z_grid: np.ndarray) -> None:
    """3D surface of φ_d(t=0, z) for spread state d=(1,1)."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    j11 = spread_state_index(1, 1)
    j66 = spread_state_index(6, 6)

    fig = plt.figure(figsize=(14, 6))

    for idx, (j, title) in enumerate(
        [(j11, "d=(1,1) tick"), (j66, "d=(6,6) ticks")]
    ):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        # For a surface, we need two axes: use spread state index and z
        js = list(range(N_STATES))
        # Plot φ_d(z) for all diagonal states vs d and z
        diag_ks = list(range(1, 7))
        Xmesh, Ymesh = np.meshgrid(z_grid, diag_ks)
        Zmesh = np.array([phi_0[spread_state_index(k, k), :] for k in diag_ks])
        surf = ax.plot_surface(Xmesh, Ymesh, Zmesh, cmap="viridis", alpha=0.85)
        ax.set_xlabel("Δ^π", fontsize=9)
        ax.set_ylabel("Spread d (ticks)", fontsize=9)
        ax.set_zlabel("φ_d(0,z)", fontsize=9)
        ax.set_title(f"φ_d(0,z) – Diagonal Spread States", fontsize=10, fontweight="bold")
        fig.colorbar(surf, ax=ax, shrink=0.4)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp2_value_surface_3d.png")
    plt.savefig(path, dpi=100)
    plt.close()
    logger.info("Saved → %s", path)


def _plot_difference_surfaces(phi_0: np.ndarray, z_grid: np.ndarray) -> None:
    """Difference surfaces φ_{d} - φ_{d'} for selected spread pairs."""
    pairs = [
        ((2, 2), (6, 6), "d=(2,2) vs d=(6,6)"),
        ((3, 3), (5, 5), "d=(3,3) vs d=(5,5)"),
        ((1, 1), (4, 4), "d=(1,1) vs d=(4,4)"),
    ]
    fig, axes = plt.subplots(1, len(pairs), figsize=(15, 5))
    for ax, ((d1a, d2a), (d1b, d2b), label) in zip(axes, pairs):
        ja = spread_state_index(d1a, d2a)
        jb = spread_state_index(d1b, d2b)
        diff = phi_0[ja, :] - phi_0[jb, :]
        ax.plot(z_grid, diff, color="purple", linewidth=2)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Δ^π", fontsize=10)
        ax.set_ylabel("Δφ", fontsize=10)
        ax.set_title(f"φ_{{{label}}}", fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Spread Difference Surfaces φ_d - φ_{d'} at t=0", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp2_difference_surfaces.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved → %s", path)


if __name__ == "__main__":
    r = run(store_all=False)
    logger.info("=== EXP 2 COMPLETE. Key results: %s", r)
