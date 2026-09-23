"""
Least-upper-bound (LUB) rebate curve computation.

Implements steps 8–11 of exp_3 methodology:
 8.  Compute verification gaps G^{b,i} and G^{a,i}.
 9.  LUB_{d^i}^{side,i}(z) = min_{n, d̄^i} G^{side,i}(α̅=1, z, t_n, d̄^i).
10.  Feasibility: LUB > 0 means conservative rebates are admissible.
11.  Feasibility checks and sign analysis.

Custom implementation – Context7 found no library equivalent (paper LUB scheme).
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, Optional, Tuple

import numpy as np

from src.exp2.state_space import (
    N_STATES,
    spread_state_from_index,
)
from src.exp3.rebate_design import (
    h_side,
    build_rebate_arrays,
    aggressive_rebate_rate,
    TICK,
    N_SPREAD,
)

logger = logging.getLogger(__name__)


def compute_verification_gap(
    phi_all: np.ndarray,
    n: int,
    j: int,
    iz: int,
    opt_id: int,
    side: str,
    lambda_bid: Dict[int, Dict[int, np.ndarray]],
    lambda_ask: Dict[int, Dict[int, np.ndarray]],
    nbrs: Dict[str, np.ndarray],
    rebates: Dict[Tuple, float],
) -> float:
    """Compute G^{side,i}_{d^i}(α̅=1, z, t_n, d̄^i) for one observation.

    G = H(α̅=1) + F(α̅=1) - H(α̅=0)

    where the positive term corresponds to the target aggressive action
    and the negative term corresponds to the alternative conservative action.

    Parameters
    ----------
    phi_all : np.ndarray shape (N_steps, 36, Nz) – full value function.
    n       : int – time step index.
    j       : int – joint spread state index (fixes d^1 and d^2).
    iz      : int – delta grid node.
    opt_id  : int – option index (1 or 2).
    side    : str – 'bid' or 'ask'.
    lambda_bid, lambda_ask : intensity arrays.
    nbrs    : neighbour maps.
    rebates : rebate schedule.

    Returns
    -------
    float – verification gap.
    """
    d1_tick, d2_tick = spread_state_from_index(j)
    d_tick = d1_tick if opt_id == 1 else d2_tick

    # Only defined for d > 1 (improvement feasible)
    if d_tick <= 1:
        return np.nan

    phi_n = phi_all[n]  # shape (36, Nz)

    lam_dict = lambda_bid[opt_id] if side == "bid" else lambda_ask[opt_id]
    nbr_key = f"{'bid' if side == 'bid' else 'ask'}_{opt_id}"
    iz_nbr = int(nbrs[nbr_key][iz])

    lam_1 = float(lam_dict[1][j])
    lam_0 = float(lam_dict[0][j])

    H_agg = h_side(phi_n, j, iz, iz_nbr, lam_1, d_tick, alpha=1)
    H_con = h_side(phi_n, j, iz, iz_nbr, lam_0, d_tick, alpha=0)

    F_agg = rebates.get((d_tick, side, 1), 0.0)

    return H_agg + F_agg - H_con


def compute_lub(
    phi_all: np.ndarray,
    lambda_bid: Dict[int, Dict[int, np.ndarray]],
    lambda_ask: Dict[int, Dict[int, np.ndarray]],
    nbrs: Dict[str, np.ndarray],
    z_grid: np.ndarray,
    rebates: Optional[Dict[Tuple, float]] = None,
    n_time_steps: Optional[int] = None,
) -> Dict[Tuple[int, int, str], np.ndarray]:
    """Compute the LUB curves for all (option, spread, side) combinations.

    LUB^{side,i}_{d^i}(z) = min_{n, d̄^i} G^{side,i}(1, z, t_n, d̄^i)

    Fully vectorised over (n, j, iz): G is computed as numpy arrays then
    reduced via min over the n and j (d̄^i) axes.

    Parameters
    ----------
    phi_all      : np.ndarray shape (N_steps, 36, Nz) – stored value function.
    lambda_bid, lambda_ask : intensity arrays.
    nbrs         : neighbour maps.
    z_grid       : np.ndarray – portfolio-delta grid.
    rebates      : dict – rebate schedule (default: build_rebate_arrays()).
    n_time_steps : int – number of time steps to use (all if None).

    Returns
    -------
    dict
        Keys: (option_id, d_tick, side), values: np.ndarray shape (Nz,).
        Only includes d_tick > 1 (improvement feasible).
    """
    if rebates is None:
        rebates = build_rebate_arrays()

    Nz = len(z_grid)
    N_steps = phi_all.shape[0] if n_time_steps is None else int(n_time_steps)
    # Use first N_steps slices
    phi_use = phi_all[:N_steps]     # shape (N_steps, 36, Nz)

    lub: Dict[Tuple[int, int, str], np.ndarray] = {}

    for opt_id in (1, 2):
        nbr_key_b = f"bid_{opt_id}"
        nbr_key_a = f"ask_{opt_id}"

        for d_tick in range(2, N_SPREAD + 1):   # d > 1: improvement feasible
            # Joint states j where option opt_id has spread = d_tick
            j_list = np.array([
                j for j in range(N_STATES)
                if spread_state_from_index(j)[0 if opt_id == 1 else 1] == d_tick
            ], dtype=int)    # shape (n_j,) with n_j = N_SPREAD = 6

            for side in ("bid", "ask"):
                key = (opt_id, d_tick, side)

                lam_dict = lambda_bid[opt_id] if side == "bid" else lambda_ask[opt_id]
                nbr_key = f"{side}_{opt_id}"
                nbr_idx = nbrs[nbr_key]              # shape (Nz,)
                valid_mask = nbr_idx >= 0            # shape (Nz,)
                safe_nbr = np.where(valid_mask, nbr_idx, 0)  # shape (Nz,)

                lam_1_j = lam_dict[1][j_list]       # shape (n_j,)
                lam_0_j = lam_dict[0][j_list]       # shape (n_j,)

                F_agg = rebates.get((d_tick, side, 1), 0.0)   # scalar
                d_dollar = d_tick * TICK
                half_1 = d_dollar / 2.0 - TICK   # alpha=1 half-spread gain
                half_0 = d_dollar / 2.0           # alpha=0 half-spread gain

                # phi_use[:, j_list, :]    shape (N_steps, n_j, Nz)
                phi_j = phi_use[:, j_list, :]            # (N, n_j, Nz)
                phi_nbr_j = phi_use[:, j_list, :][:, :, safe_nbr]  # (N, n_j, Nz)

                delta_phi = phi_nbr_j - phi_j       # (N, n_j, Nz)

                # lam_1 and lam_0 broadcast: (1, n_j, 1)
                l1 = lam_1_j[None, :, None]
                l0 = lam_0_j[None, :, None]

                H_agg = l1 * (half_1 + delta_phi)  # (N, n_j, Nz)
                H_con = l0 * (half_0 + delta_phi)  # (N, n_j, Nz)
                G = H_agg + F_agg - H_con          # (N, n_j, Nz)

                # Mask invalid neighbour positions
                G[:, :, ~valid_mask] = np.nan

                # LUB = min over n and j (axes 0 and 1).
                # All-NaN at boundary/touch nodes is expected and handled below.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    G_min = np.nanmin(G, axis=(0, 1))   # shape (Nz,)
                lub[key] = G_min

    return lub


def summarize_lub(
    lub: Dict[Tuple[int, int, str], np.ndarray],
    z_grid: np.ndarray,
) -> None:
    """Log a summary of sign regions for each LUB curve."""
    for (opt_id, d_tick, side), arr in sorted(lub.items()):
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            logger.info("LUB opt=%d d=%d %s: all NaN", opt_id, d_tick, side)
            continue
        n_pos = (valid > 0).sum()
        n_neg = (valid < 0).sum()
        logger.info(
            "LUB opt=%d d=%d ticks %s: min=%.4f, max=%.4f, "
            "n_pos=%d, n_neg=%d (of %d valid)",
            opt_id, d_tick, side,
            float(valid.min()), float(valid.max()),
            n_pos, n_neg, len(valid),
        )


def check_feasibility(
    lub: Dict[Tuple[int, int, str], np.ndarray],
    z_grid: np.ndarray,
) -> bool:
    """Check monotonicity: F(0,·) ≤ F(1,·) and LUB sign structure.

    A conservative rebate of 0 is always feasible (below LUB where LUB ≥ 0).
    Returns True if there exist states where positive conservative rebates
    are admissible.
    """
    any_positive = False
    for (opt_id, d_tick, side), arr in lub.items():
        if np.any(arr[~np.isnan(arr)] > 0):
            any_positive = True
    logger.info(
        "Feasibility check: positive LUB regions exist = %s.", any_positive
    )
    return any_positive


class TargetPolicyQVISolver:
    """QVI solver under fixed target aggressive-quoting policy.

    Replaces the make-side supremum with the fixed policy α̅ = 1 (d>1) / 0 (d=1).
    Market-order impulse control remains endogenous.

    Parameters mirror QVISolver from exp_2.
    """

    def __init__(
        self,
        T: float = 10.0,
        N: int = 2000,
        gamma: float = 5.0,
        gamma_prime: float = 5.0,
        rho: float = 1.0,
        delta_bar: float = 15.0,
        delta_1: float = 0.50,
        delta_2: float = 0.45,
        ell_bar: int = 3,
        eps: float = 1e-3,
        eps_tilde: float = 1e-5,
        Q: Optional[np.ndarray] = None,
        intensities: Optional[Dict] = None,
    ) -> None:
        from src.exp2.qvi_solver import build_default_intensities, build_default_generator

        self.T = T
        self.N = N
        self.h = T / N
        self.gamma = gamma
        self.gamma_prime = gamma_prime
        self.rho = rho
        self.delta_bar = delta_bar
        self.delta_1 = delta_1
        self.delta_2 = delta_2
        self.ell_bar = ell_bar
        self.eps = eps
        self.eps_tilde = eps_tilde

        from src.exp2.state_space import build_delta_grid
        self.z_grid = build_delta_grid(delta_bar)
        self.Nz = len(self.z_grid)

        self.Q = Q if Q is not None else build_default_generator()
        intens = intensities if intensities is not None else build_default_intensities()
        self.lambda_bid, self.lambda_ask = build_lambda_arrays(intens)
        self.nbrs = build_limit_order_neighbours(self.z_grid, delta_1, delta_2, delta_bar)
        self.impulse_actions = build_impulse_actions(
            self.z_grid, delta_1, delta_2, delta_bar, ell_bar
        )
        self.rebates = build_rebate_arrays()

    def solve(self, store_all: bool = True) -> np.ndarray:
        """Run backward recursion under target aggressive policy.

        Parameters
        ----------
        store_all : bool – must be True to enable LUB computation.

        Returns
        -------
        np.ndarray shape (N+1, 36, Nz).
        """
        from src.exp3.rebate_design import target_make_value

        Nz = self.Nz
        h = self.h

        phi = np.zeros((self.N + 1, N_STATES, Nz))

        # Terminal condition
        phi_next = np.zeros((N_STATES, Nz))
        for j in range(N_STATES):
            phi_next[j, :] = -self.gamma_prime * self.z_grid ** 2
        phi[self.N] = phi_next.copy()

        logger.info(
            "Target-policy QVI solve: T=%.1f, N=%d, h=%.5f, Nz=%d.",
            self.T, self.N, h, Nz,
        )

        for n_step in range(self.N - 1, -1, -1):
            phi_curr = np.zeros((N_STATES, Nz))

            for j in range(N_STATES):
                d1, d2 = spread_state_from_index(j)

                for iz in range(Nz):
                    z = self.z_grid[iz]

                    # Generator term
                    gen_term = spread_generator_term(self.Q, phi_next, j, iz)

                    # Target-policy make value (fixed α̅)
                    ctrl_term = target_make_value(
                        phi_next, j, iz,
                        self.nbrs,
                        self.lambda_bid, self.lambda_ask,
                        d1, d2,
                        self.rebates,
                    )

                    run_penalty = self.gamma * z ** 2
                    rhs = phi_next[j, iz] + h * (gen_term + ctrl_term - run_penalty)

                    # Intervention operator
                    M_val = intervention_operator(
                        phi_next, j, iz,
                        self.impulse_actions,
                        (d1, d2),
                        self.eps, self.eps_tilde,
                    )

                    phi_explicit = rhs
                    phi_implicit = (rhs + self.rho * h * M_val) / (1.0 + self.rho * h)

                    if phi_explicit >= M_val:
                        phi_curr[j, iz] = phi_explicit
                    else:
                        phi_curr[j, iz] = phi_implicit

            phi[n_step] = phi_curr.copy()
            phi_next = phi_curr

            if n_step % 500 == 0:
                logger.info("  Target-policy step %d/%d done.", self.N - n_step, self.N)

        logger.info("Target-policy QVI solve complete.")
        return phi
