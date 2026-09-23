"""
State-space construction for the reduced Black-Scholes market-making QVI.

Builds:
  - Portfolio-delta grid Z = 0.05ℤ ∩ [-Δ_bar, Δ_bar].
  - Joint spread state list S² with integer-tick indexing.
  - Pre-computed neighbour maps for delta transitions.

Custom implementation – Context7 found no library equivalent (paper methodology).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Default model parameters ──────────────────────────────────────────────────
DELTA_BAR = 15.0      # inventory delta bound |Δ^π| ≤ Δ_bar
DELTA_1 = 0.50        # option 1 rounded delta
DELTA_2 = 0.45        # option 2 rounded delta
TICK = 0.01
GRID_STEP = 0.05      # 0.05ℤ grid step (= gcd of Δ^1 and Δ^2)
N_SPREAD = 6          # spread levels per option {1,...,6}
N_STATES = N_SPREAD ** 2  # 36 joint spread states
DELTA_MIN = -DELTA_BAR
DELTA_MAX = DELTA_BAR


def build_delta_grid(
    delta_bar: float = DELTA_BAR,
    grid_step: float = GRID_STEP,
) -> np.ndarray:
    """Build the admissible portfolio-delta grid.

    Z = grid_step * ℤ ∩ [-delta_bar, delta_bar].

    Parameters
    ----------
    delta_bar  : float – bound on |Δ^π|.
    grid_step  : float – lattice step size.

    Returns
    -------
    np.ndarray – sorted 1-D array of admissible delta values.
    """
    n = int(round(delta_bar / grid_step))
    z_raw = np.arange(-n, n + 1) * grid_step
    # Filter to exact bounds
    z = z_raw[(z_raw >= -delta_bar - 1e-12) & (z_raw <= delta_bar + 1e-12)]
    return np.round(z, 10)


def delta_index(z: float, grid: np.ndarray, tol: float = 1e-9) -> int:
    """Return the index of delta value z in the grid (exact match required)."""
    diffs = np.abs(grid - z)
    idx = int(np.argmin(diffs))
    assert diffs[idx] < tol, f"Delta value {z:.6f} not in grid."
    return idx


def build_spread_states() -> List[Tuple[int, int]]:
    """Return all 36 joint spread states (d1_tick, d2_tick) in canonical order."""
    return [(d1, d2) for d1 in range(1, N_SPREAD + 1) for d2 in range(1, N_SPREAD + 1)]


def spread_state_index(d1: int, d2: int) -> int:
    """Joint spread state → linear index [0, 35]."""
    return (d1 - 1) * N_SPREAD + (d2 - 1)


def spread_state_from_index(idx: int) -> Tuple[int, int]:
    """Linear index → (d1_tick, d2_tick)."""
    d1 = idx // N_SPREAD + 1
    d2 = idx % N_SPREAD + 1
    return d1, d2


# ── Neighbour maps for limit-order delta transitions ─────────────────────────

def build_limit_order_neighbours(
    z_grid: np.ndarray,
    delta_1: float = DELTA_1,
    delta_2: float = DELTA_2,
    delta_bar: float = DELTA_BAR,
) -> Dict[str, np.ndarray]:
    """Pre-compute admissible neighbour indices for limit-order fills.

    For each grid node index i, compute the index of z + Δ^k and z - Δ^k
    for each option k, or -1 if the resulting delta is out of bounds.

    Parameters
    ----------
    z_grid  : np.ndarray – portfolio-delta grid.
    delta_1 : float – option 1 delta.
    delta_2 : float – option 2 delta.
    delta_bar : float – inventory bound.

    Returns
    -------
    dict with keys:
      'bid_1', 'ask_1' : np.ndarray  shape (Nz,)
        Index of z + Δ^1 and z - Δ^1; -1 if out of bounds.
      'bid_2', 'ask_2' : np.ndarray  shape (Nz,)
        Index of z + Δ^2 and z - Δ^2; -1 if out of bounds.
    """
    Nz = len(z_grid)
    deltas = {1: delta_1, 2: delta_2}
    nbrs: Dict[str, np.ndarray] = {}

    for opt_id, Δ in deltas.items():
        for side, sign in [("bid", +1), ("ask", -1)]:
            arr = np.full(Nz, -1, dtype=int)
            for i, z in enumerate(z_grid):
                z_new = round(z + sign * Δ, 10)
                if abs(z_new) <= delta_bar + 1e-9:
                    candidates = np.where(np.abs(z_grid - z_new) < 1e-9)[0]
                    if len(candidates) > 0:
                        arr[i] = int(candidates[0])
            nbrs[f"{side}_{opt_id}"] = arr

    return nbrs


# ── Market-order impulse space ────────────────────────────────────────────────

def build_impulse_actions(
    z_grid: np.ndarray,
    delta_1: float = DELTA_1,
    delta_2: float = DELTA_2,
    delta_bar: float = DELTA_BAR,
    ell_bar: int = 3,
) -> Dict[int, List[Tuple[int, int, int]]]:
    """Pre-compute admissible market-order impulse actions per delta node.

    For each grid node i, enumerate all (ℓ^1, ℓ^2) ∈ {-ℓ_bar,...,ℓ_bar}²
    such that z + ℓ^1*Δ^1 + ℓ^2*Δ^2 ∈ [-Δ_bar, Δ_bar] and maps to a
    grid node.

    Parameters
    ----------
    z_grid   : np.ndarray – portfolio-delta grid.
    delta_1  : float – option 1 delta.
    delta_2  : float – option 2 delta.
    delta_bar : float – inventory bound.
    ell_bar  : int – market-order size cap.

    Returns
    -------
    dict
        Keys: grid node index i.
        Values: list of (ell_1, ell_2, post_delta_index)
                where post_delta_index is the index of z + ℓ^1*Δ^1 + ℓ^2*Δ^2.
    """
    actions: Dict[int, List[Tuple[int, int, int]]] = {}
    ell_range = range(-ell_bar, ell_bar + 1)

    for i, z in enumerate(z_grid):
        admissible = []
        for ell1 in ell_range:
            for ell2 in ell_range:
                z_post = round(z + ell1 * delta_1 + ell2 * delta_2, 10)
                if abs(z_post) <= delta_bar + 1e-9:
                    candidates = np.where(np.abs(z_grid - z_post) < 1e-9)[0]
                    if len(candidates) > 0:
                        admissible.append((ell1, ell2, int(candidates[0])))
        actions[i] = admissible

    return actions
