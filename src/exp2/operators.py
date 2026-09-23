"""
Operator implementations for the reduced Black-Scholes QVI.

Implements steps 8–10 and 12–14 of the paper's exp_2 methodology:
 - Reduced execution-value terms H^{b,i} and H^{a,i}.
 - Spread generator contribution (CTMC coupling term).
 - Market-order intervention operator M̃.

Custom implementation – Context7 found no library equivalent (paper QVI).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

TICK = 0.01
N_SPREAD = 6
N_STATES = N_SPREAD ** 2


def spread_generator_term(
    Q: np.ndarray,
    phi: np.ndarray,
    j: int,
    iz: int,
) -> float:
    """Compute the CTMC spread-generator contribution for state (j, iz).

    Term: Σ_{k≠j} q_{jk} (φ_{d_k}(t, z) - φ_{d_j}(t, z))

    Parameters
    ----------
    Q   : np.ndarray shape (36, 36) – spread generator.
    phi : np.ndarray shape (36, Nz) – value function at current time.
    j   : int – joint spread state index.
    iz  : int – delta grid index.

    Returns
    -------
    float – generator contribution.
    """
    row = Q[j, :]
    # Σ_{k≠j} q_{jk} (φ_k - φ_j) = (Q phi[:, iz])[j] - q_{jj} * phi[j, iz]
    # Equivalently: Q[j, :] @ phi[:, iz]  (since Q rows sum to 0)
    return float(Q[j, :] @ phi[:, iz])


def make_control_value(
    phi_next: np.ndarray,
    j: int,
    iz: int,
    nbrs: Dict[str, np.ndarray],
    lambda_bid: Dict[int, Dict[int, np.ndarray]],
    lambda_ask: Dict[int, Dict[int, np.ndarray]],
    d1_tick: int,
    d2_tick: int,
    delta_1: float = 0.50,
    delta_2: float = 0.45,
) -> float:
    """Compute the optimal make-control value (supremum over α ∈ {0,1}).

    For each option and side, chooses the admissible α maximising
    H^{b,i} + H^{a,i} subject to spread-level feasibility.

    Parameters
    ----------
    phi_next : np.ndarray shape (36, Nz) – value function at t_{n+1}.
    j        : int – joint spread state index.
    iz       : int – current delta grid node index.
    nbrs     : dict – neighbour maps from build_limit_order_neighbours().
    lambda_bid, lambda_ask : dicts
        lambda_bid[opt_id][alpha] = array shape (N_STATES,) of rates.
    d1_tick, d2_tick : int – current spread ticks.
    delta_1, delta_2 : float – option deltas.

    Returns
    -------
    float – total make-control contribution (bid_1 + ask_1 + bid_2 + ask_2).
    """
    total = 0.0
    spreads = {1: d1_tick, 2: d2_tick}
    nbr_keys = {(1, "bid"): "bid_1", (1, "ask"): "ask_1",
                (2, "bid"): "bid_2", (2, "ask"): "ask_2"}

    for opt_id in (1, 2):
        d_tick = spreads[opt_id]
        spread_dollar = d_tick * TICK

        for side, lam_dict in [("bid", lambda_bid[opt_id]),
                                ("ask", lambda_ask[opt_id])]:
            # When d^i = 1 tick, aggressive (α=1) is infeasible
            alpha_candidates = [0] if d_tick == 1 else [0, 1]

            best_H = -np.inf
            nbr_key = nbr_keys[(opt_id, side)]
            iz_nbr = int(nbrs[nbr_key][iz])

            if iz_nbr < 0:
                # No admissible neighbour: cannot quote on this side
                continue

            for alpha in alpha_candidates:
                lam = lam_dict[alpha][j]
                if lam is None or np.isnan(lam):
                    continue
                # Execution value per contract: (d/2 - δ*α)
                half_spread_gain = spread_dollar / 2.0 - TICK * alpha
                # Continuation value difference
                delta_phi = phi_next[j, iz_nbr] - phi_next[j, iz]
                H = float(lam) * (half_spread_gain + delta_phi)
                if H > best_H:
                    best_H = H

            if best_H > -np.inf:
                total += best_H

    return total


def intervention_operator(
    phi_next: np.ndarray,
    j: int,
    iz: int,
    impulse_actions: Dict[int, List[Tuple[int, int, int]]],
    spread_state: Tuple[int, int],
    eps: float = 1e-3,
    eps_tilde: float = 1e-5,
) -> float:
    """Compute M̃ φ_d(t, z): supremum over admissible market-order vectors ℓ.

    M̃ φ_d(t, z) = sup_{ℓ admissible} {
        -Σ_i [|ℓ^i|(d^i/2 + ε) + ε̃ * 1_{ℓ^i ≠ 0}]
        + φ_d(t, z + Σ_i ℓ^i Δ^i)
    }

    Parameters
    ----------
    phi_next : np.ndarray shape (36, Nz) – value function (used for φ at t_{n+1},
               but here we evaluate M̃ on current φ at node (j, iz)).
    j         : int – spread state index.
    iz        : int – delta grid node.
    impulse_actions : dict – output of build_impulse_actions().
    spread_state : tuple (d1_tick, d2_tick) – current spread state.
    eps       : float – per-unit market-order fee.
    eps_tilde : float – fixed market-order fee.

    Returns
    -------
    float – optimal intervention value.
    """
    d1_tick, d2_tick = spread_state
    d1_dollar = d1_tick * TICK
    d2_dollar = d2_tick * TICK

    best_val = -np.inf
    for ell1, ell2, iz_post in impulse_actions[iz]:
        cost = 0.0
        if abs(ell1) > 0:
            cost += abs(ell1) * (d1_dollar / 2.0 + eps) + eps_tilde
        if abs(ell2) > 0:
            cost += abs(ell2) * (d2_dollar / 2.0 + eps) + eps_tilde
        val = -cost + phi_next[j, iz_post]
        if val > best_val:
            best_val = val

    return best_val if best_val > -np.inf else phi_next[j, iz]


def build_lambda_arrays(
    intensities: Dict[Tuple, Optional[float]],
    N_spread_states: int = N_STATES,
) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict[int, Dict[int, np.ndarray]]]:
    """Convert intensity dicts to arrays broadcast over joint spread states.

    Returns
    -------
    lambda_bid, lambda_ask : each is Dict[opt_id → Dict[alpha → np.ndarray shape (36,)]]
    """
    lambda_bid: Dict[int, Dict[int, np.ndarray]] = {1: {0: np.zeros(N_STATES), 1: np.zeros(N_STATES)},
                                                      2: {0: np.zeros(N_STATES), 1: np.zeros(N_STATES)}}
    lambda_ask: Dict[int, Dict[int, np.ndarray]] = {1: {0: np.zeros(N_STATES), 1: np.zeros(N_STATES)},
                                                      2: {0: np.zeros(N_STATES), 1: np.zeros(N_STATES)}}

    from src.exp2.state_space import spread_state_from_index

    for j in range(N_STATES):
        d1_tick, d2_tick = spread_state_from_index(j)
        for opt_id, d_tick in [(1, d1_tick), (2, d2_tick)]:
            for alpha in (0, 1):
                v_b = intensities.get((opt_id, d_tick, "bid", alpha), None)
                v_a = intensities.get((opt_id, d_tick, "ask", alpha), None)
                lambda_bid[opt_id][alpha][j] = v_b if v_b is not None else 0.0
                lambda_ask[opt_id][alpha][j] = v_a if v_a is not None else 0.0

    return lambda_bid, lambda_ask
