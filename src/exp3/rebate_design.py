"""
Three-step exchange rebate design for aggressive quoting incentives.

Implements steps 1–7 and 9–13 of exp_3 methodology:
 1.  Target strategy: α̅ = 1 whenever d^i > δ, else α̅ = 0 (infeasible).
 2.  Aggressive rebate schedule F(1,·) = 0.1(d^i - δ) for d^i > δ.
 3.  Step (a) complete: target behavior fixed.
 4–7. Target-policy QVI: replace make-side supremum by α̅.
 8–9. Step (c): verification gaps G and LUB construction.
10–12. Feasibility and plotting outputs.

Custom implementation – Context7 found no library equivalent (paper rebate design).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.exp2.state_space import (
    N_STATES,
    build_delta_grid,
    build_impulse_actions,
    build_limit_order_neighbours,
    spread_state_from_index,
)
from src.exp2.operators import (
    build_lambda_arrays,
    intervention_operator,
    spread_generator_term,
)

logger = logging.getLogger(__name__)

TICK = 0.01
N_SPREAD = 6


# ── Aggressive rebate schedule ────────────────────────────────────────────────

def aggressive_rebate_rate(d_tick: int) -> float:
    """F(1, ·) = 0.1 * (d^i - δ) when d^i > δ; 0 otherwise.

    Units: continuous payment rate in dollars per second while the quote is active.

    Parameters
    ----------
    d_tick : int – spread in ticks.

    Returns
    -------
    float – rebate rate.
    """
    if d_tick <= 1:
        return 0.0
    return 0.1 * (d_tick - 1) * TICK


def build_rebate_arrays() -> Dict[Tuple[int, str, int], float]:
    """Build the complete rebate schedule for all (option, side, alpha).

    Conservative rebate F(0, ·) = 0 (not yet designed; to be bounded by LUB).
    Aggressive rebate F(1, ·) = 0.1*(d^i - δ) for d^i > δ.

    Returns
    -------
    dict – keys (d_tick, side, alpha), values float.
    """
    rebates: Dict[Tuple[int, str, int], float] = {}
    for d in range(1, N_SPREAD + 1):
        for side in ("bid", "ask"):
            rebates[(d, side, 0)] = 0.0                        # conservative (F(0,·))
            rebates[(d, side, 1)] = aggressive_rebate_rate(d)  # aggressive (F(1,·))
    return rebates


# ── Target-policy execution value ─────────────────────────────────────────────

def target_make_value(
    phi_next: np.ndarray,
    j: int,
    iz: int,
    nbrs: Dict[str, np.ndarray],
    lambda_bid: Dict[int, Dict[int, np.ndarray]],
    lambda_ask: Dict[int, Dict[int, np.ndarray]],
    d1_tick: int,
    d2_tick: int,
    rebates: Dict[Tuple, float],
) -> float:
    """Compute target-policy make contribution (α̅ = 1 where d^i > 1).

    Adds aggressive rebate rate to the make reward.

    Parameters
    ----------
    phi_next : np.ndarray shape (36, Nz).
    j        : int – joint spread state index.
    iz       : int – delta grid node.
    nbrs     : dict – neighbour maps.
    lambda_bid, lambda_ask : intensity arrays.
    d1_tick, d2_tick : int – current spread ticks.
    rebates  : dict – rebate schedule.

    Returns
    -------
    float – total target make contribution.
    """
    total = 0.0
    spreads = {1: d1_tick, 2: d2_tick}
    nbr_keys = {(1, "bid"): "bid_1", (1, "ask"): "ask_1",
                (2, "bid"): "bid_2", (2, "ask"): "ask_2"}

    for opt_id in (1, 2):
        d_tick = spreads[opt_id]
        d_dollar = d_tick * TICK
        # Target alpha: 1 if d > 1 else 0
        alpha_bar = 0 if d_tick == 1 else 1

        for side, lam_dict in [("bid", lambda_bid[opt_id]),
                                ("ask", lambda_ask[opt_id])]:
            nbr_key = nbr_keys[(opt_id, side)]
            iz_nbr = int(nbrs[nbr_key][iz])

            if iz_nbr < 0:
                continue

            lam = float(lam_dict[alpha_bar][j])
            half_spread_gain = d_dollar / 2.0 - TICK * alpha_bar
            delta_phi = phi_next[j, iz_nbr] - phi_next[j, iz]
            H = lam * (half_spread_gain + delta_phi)

            # Add continuous rebate rate
            F_rate = rebates.get((d_tick, side, alpha_bar), 0.0)
            total += H + lam * F_rate  # accrued at execution rate × rebate

    return total


def h_side(
    phi: np.ndarray,
    j: int,
    iz: int,
    iz_nbr: int,
    lam: float,
    d_tick: int,
    alpha: int,
) -> float:
    """Compute H^{side,i}_{d^i}(α, z, t, d̄^i) for one side.

    H = λ * (d/2 - δα + φ(z ± Δ^i) - φ(z))

    Parameters
    ----------
    phi    : np.ndarray shape (36, Nz).
    j      : spread state index.
    iz     : current delta node.
    iz_nbr : neighbour delta node (z ± Δ^i); -1 if inadmissible.
    lam    : execution intensity.
    d_tick : int – spread in ticks.
    alpha  : int – quoting aggressiveness.

    Returns
    -------
    float.
    """
    if iz_nbr < 0:
        return 0.0
    d_dollar = d_tick * TICK
    half_spread = d_dollar / 2.0 - TICK * alpha
    delta_phi = phi[j, iz_nbr] - phi[j, iz]
    return float(lam) * (half_spread + delta_phi)
