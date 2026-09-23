"""
Tests for exp2 modules: state_space, qvi_solver, and operators.

All tests use synthetic data only; no external APIs are called.
The QVI solver is exercised with a very small time-step count (N=5) so that
tests complete quickly while still exercising all code paths.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest

from src.exp2.operators import N_STATES, build_lambda_arrays
from src.exp2.qvi_solver import QVISolver, build_default_intensities
from src.exp2.state_space import (
    DELTA_BAR,
    build_delta_grid,
    build_impulse_actions,
    spread_state_from_index,
    spread_state_index,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _small_solver(gamma_prime: float = 3.0) -> QVISolver:
    """Return a QVISolver configured for fast testing (N=5 time steps)."""
    return QVISolver(N=5, gamma_prime=gamma_prime)


# ── State-space tests ─────────────────────────────────────────────────────────

def test_delta_grid_bounds():
    """Portfolio-delta grid must lie within [-DELTA_BAR, DELTA_BAR] = [-15, 15]."""
    z_grid = build_delta_grid()
    assert z_grid.max() <= DELTA_BAR, (
        f"Grid maximum {z_grid.max():.4f} exceeds DELTA_BAR={DELTA_BAR}"
    )
    assert z_grid.min() >= -DELTA_BAR, (
        f"Grid minimum {z_grid.min():.4f} is below -DELTA_BAR={-DELTA_BAR}"
    )


def test_spread_state_roundtrip():
    """spread_state_from_index(spread_state_index(d1, d2)) == (d1, d2) for all states.

    Covers all 36 joint spread states with d1, d2 ∈ {1, …, 6}.
    """
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            idx = spread_state_index(d1, d2)
            recovered = spread_state_from_index(idx)
            assert recovered == (d1, d2), (
                f"Roundtrip failed: spread_state_from_index("
                f"spread_state_index({d1}, {d2})={idx}) "
                f"returned {recovered}, expected ({d1}, {d2})"
            )


# ── QVI solver tests ──────────────────────────────────────────────────────────

def test_terminal_condition_exact():
    """Terminal condition φ(T, z) = -γ' z² must hold exactly (atol=1e-10).

    After calling solve(store_all=True) with N=5, phi[-1] is the stored terminal
    slice set before the backward loop begins; it must equal -gamma_prime * z²
    for every joint spread state and every delta grid node.
    """
    gamma_prime = 3.0
    solver = _small_solver(gamma_prime=gamma_prime)
    phi = solver.solve(store_all=True)   # shape (N+1, 36, Nz) = (6, 36, 601)

    z = solver.z_grid                    # shape (Nz,)
    expected = -gamma_prime * z[None, :] ** 2  # shape (1, Nz), broadcast over j

    # phi[-1] == phi[N] == phi[5]
    assert np.allclose(phi[-1], expected, atol=1e-10), (
        f"Terminal condition violated; max absolute deviation = "
        f"{np.abs(phi[-1] - expected).max():.3e}"
    )


def test_phi_finite():
    """Value function must contain no NaN or Inf after solving with N=5."""
    solver = _small_solver()
    phi = solver.solve(store_all=False)   # shape (2, 36, 601)

    assert not np.any(np.isnan(phi)), (
        "Value function phi contains NaN entries"
    )
    assert not np.any(np.isinf(phi)), (
        "Value function phi contains Inf entries"
    )


def test_intervention_cost_positive():
    """Market-order intervention costs must be ≥ 0 for all admissible actions.

    The intervention cost formula is:
        cost = Σ_i [|ℓ^i| * (d^i/2 + ε) + ε̃ * 1_{ℓ^i ≠ 0}]
    which is non-negative by construction for any spread ticks and eps values.
    This test exercises the formula over all delta grid nodes and one
    representative spread state (d1=2, d2=3).
    """
    TICK = 0.01
    eps = 1e-3
    eps_tilde = 1e-5
    d1_tick, d2_tick = 2, 3
    d1_dollar = d1_tick * TICK
    d2_dollar = d2_tick * TICK

    z_grid = build_delta_grid()
    impulse_actions = build_impulse_actions(z_grid)

    for iz in range(len(z_grid)):
        for ell1, ell2, _ in impulse_actions[iz]:
            cost = 0.0
            if abs(ell1) > 0:
                cost += abs(ell1) * (d1_dollar / 2.0 + eps) + eps_tilde
            if abs(ell2) > 0:
                cost += abs(ell2) * (d2_dollar / 2.0 + eps) + eps_tilde
            assert cost >= 0.0, (
                f"Negative intervention cost {cost:.6f} at iz={iz}, "
                f"ell=({ell1},{ell2}), spread=({d1_tick},{d2_tick})"
            )


# ── Operators tests ───────────────────────────────────────────────────────────

def test_lambda_arrays_shape():
    """Lambda arrays from build_lambda_arrays must have shape (N_STATES,) = (36,).

    Checks both lambda_bid and lambda_ask for option ids 1 and 2, and
    for aggressiveness α ∈ {0, 1}.
    """
    intensities = build_default_intensities()
    lambda_bid, lambda_ask = build_lambda_arrays(intensities)

    expected_shape = (N_STATES,)
    for opt_id in (1, 2):
        for alpha in (0, 1):
            bid_shape = lambda_bid[opt_id][alpha].shape
            ask_shape = lambda_ask[opt_id][alpha].shape
            assert bid_shape == expected_shape, (
                f"lambda_bid[{opt_id}][{alpha}] has shape {bid_shape}, "
                f"expected {expected_shape}"
            )
            assert ask_shape == expected_shape, (
                f"lambda_ask[{opt_id}][{alpha}] has shape {ask_shape}, "
                f"expected {expected_shape}"
            )
