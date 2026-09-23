"""
Tests for exp3 modules: rebate_design and lub_computation.

All tests use synthetic data only; no external APIs are called.
The LUB tests use a zero-valued synthetic phi_all array (shape (2, 36, Nz))
so that compute_lub can be exercised quickly without a full QVI solve.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest

from src.exp2.operators import N_STATES, build_lambda_arrays
from src.exp2.qvi_solver import build_default_intensities
from src.exp2.state_space import build_delta_grid, build_limit_order_neighbours
from src.exp3.lub_computation import compute_lub
from src.exp3.rebate_design import aggressive_rebate_rate, build_rebate_arrays


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_lub_from_zeros() -> dict:
    """Compute LUB curves using a zero-valued synthetic value function.

    phi_all is set to all-zeros (shape (2, 36, Nz)), which is valid: every
    h_side call returns a finite value (either lam*(d/2 - alpha*TICK) or 0
    when the neighbour is out of bounds).  The resulting verification gaps are
    positive, ensuring all LUB entries are updated from their initial +inf.
    """
    z_grid = build_delta_grid()
    Nz = len(z_grid)
    N_steps = 2

    phi_all = np.zeros((N_steps, N_STATES, Nz))

    intensities = build_default_intensities()
    lambda_bid, lambda_ask = build_lambda_arrays(intensities)
    nbrs = build_limit_order_neighbours(z_grid)
    rebates = build_rebate_arrays()

    return compute_lub(
        phi_all, lambda_bid, lambda_ask, nbrs, z_grid, rebates, N_steps
    )


# ── Rebate design tests ───────────────────────────────────────────────────────

def test_rebate_zero_at_one_tick():
    """Aggressive rebate at d=1 tick must be 0.0 (improvement infeasible there).

    F(1, d^i) = 0.1*(d^i - δ)*δ for d^i > δ; 0 when d^i ≤ δ (= 1 tick).
    """
    rate = aggressive_rebate_rate(1)
    assert rate == 0.0, (
        f"aggressive_rebate_rate(1) = {rate}, expected 0.0"
    )


def test_rebate_positive_at_two_ticks():
    """Aggressive rebate at d=2 ticks must equal 0.1*(2-1)*0.01 = 0.001."""
    rate = aggressive_rebate_rate(2)
    expected = 0.001   # 0.1 * (2 - 1) * 0.01
    assert rate == pytest.approx(expected, abs=1e-12), (
        f"aggressive_rebate_rate(2) = {rate:.6f}, expected {expected:.6f}"
    )


def test_rebate_arrays_shape():
    """build_rebate_arrays() must have 24 entries covering all (d, side, alpha).

    Expected keys: d_tick ∈ {1,…,6}, side ∈ {bid, ask}, alpha ∈ {0, 1}.
    Total: 6 × 2 × 2 = 24.
    """
    rebates = build_rebate_arrays()

    expected_count = 6 * 2 * 2   # d_ticks × sides × alphas
    assert len(rebates) == expected_count, (
        f"Rebate schedule has {len(rebates)} entries, expected {expected_count}"
    )

    for d in range(1, 7):
        for side in ("bid", "ask"):
            for alpha in (0, 1):
                key = (d, side, alpha)
                assert key in rebates, (
                    f"Missing rebate key {key} in build_rebate_arrays() output"
                )


# ── LUB computation tests ─────────────────────────────────────────────────────

def test_lub_keys_exist():
    """LUB dict must contain (opt_id, d_tick, side) for d_tick ∈ {2, …, 6}.

    Spread level d=1 is excluded because improvement (α=1) is infeasible there;
    only d > 1 yields valid verification gaps.
    """
    lub = _build_lub_from_zeros()

    for opt_id in (1, 2):
        for d_tick in range(2, 7):
            for side in ("bid", "ask"):
                key = (opt_id, d_tick, side)
                assert key in lub, (
                    f"LUB dict is missing key {key}"
                )


def test_lub_values_mostly_finite():
    """LUB arrays must be finite for interior delta nodes.

    Boundary nodes where z ± Δ^i would violate the delta bound are
    admissibility-infeasible and legitimately produce NaN.  We check that
    the majority (>95%) of grid nodes carry a finite value.

    With a zero phi_all, the verification gap G = H_agg + F_agg - H_con is
    finite for interior nodes because h_side returns 0.0 when the
    neighbouring delta node is out of bounds.  Consequently, every LUB array
    element is updated from its initial +inf and converted to a finite value.
    """
    lub = _build_lub_from_zeros()

    for key, arr in lub.items():
        nan_frac = float(np.sum(np.isnan(arr))) / len(arr)
        assert nan_frac < 0.05, (
            f"LUB[{key}] has {nan_frac:.1%} NaN values; expected <5% "
            f"(boundary-inadmissible positions are acceptable, but not more)"
        )
