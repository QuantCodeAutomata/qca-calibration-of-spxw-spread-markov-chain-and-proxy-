"""
Backward semi-implicit penalized QVI solver for the reduced market-making problem.

Implements steps 12–15 of the paper's exp_2 methodology:
 12. Time grid: N=2000 steps over T=10 s → h=0.005 s.
 13. Backward semi-implicit recursion.
 14. Scalar node solve (piecewise branch on penalty gap).
 15. Full backward induction over all 36 spread states and delta nodes.

Custom implementation – Context7 found no library equivalent (paper HJBQVI).
Uses vectorised NumPy operations for performance.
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
)

logger = logging.getLogger(__name__)

TICK = 0.01


def build_default_intensities(
    target_values: Optional[Dict] = None,
) -> Dict[Tuple, Optional[float]]:
    """Construct default intensity dict from paper's Table-3 targets.

    Used when calibration outputs are unavailable.

    Returns
    -------
    dict – keys (option_id, spread_tick, side, alpha), values float.
    """
    table3 = {
        # (opt_id, d_tick, side, alpha): rate
        # Option 1 (K=4225)
        (1, 1, "ask", 1): 0.1821, (1, 1, "ask", 0): 0.0800,
        (1, 1, "bid", 1): 0.1252, (1, 1, "bid", 0): 0.0550,
        (1, 2, "ask", 1): 0.0900, (1, 2, "ask", 0): 0.0400,
        (1, 2, "bid", 1): 0.0700, (1, 2, "bid", 0): 0.0300,
        (1, 3, "ask", 1): 0.0400, (1, 3, "ask", 0): 0.0150,
        (1, 3, "bid", 1): 0.0300, (1, 3, "bid", 0): 0.0120,
        (1, 4, "ask", 1): 0.0050, (1, 4, "ask", 0): 0.0020,
        (1, 4, "bid", 1): 0.0040, (1, 4, "bid", 0): 0.0015,
        (1, 5, "ask", 1): 0.0010, (1, 5, "ask", 0): 0.0004,
        (1, 5, "bid", 1): 0.0008, (1, 5, "bid", 0): 0.0003,
        (1, 6, "ask", 1): 0.0002, (1, 6, "ask", 0): 0.0001,
        (1, 6, "bid", 1): 0.0002, (1, 6, "bid", 0): 0.0001,
        # Option 2 (K=4230)
        (2, 1, "ask", 1): 0.1484, (2, 1, "ask", 0): 0.0650,
        (2, 1, "bid", 1): 0.0691, (2, 1, "bid", 0): 0.0300,
        (2, 2, "ask", 1): 0.0750, (2, 2, "ask", 0): 0.0330,
        (2, 2, "bid", 1): 0.0500, (2, 2, "bid", 0): 0.0220,
        (2, 3, "ask", 1): 0.0300, (2, 3, "ask", 0): 0.0120,
        (2, 3, "bid", 1): 0.0200, (2, 3, "bid", 0): 0.0080,
        (2, 4, "ask", 1): 0.0040, (2, 4, "ask", 0): 0.0015,
        (2, 4, "bid", 1): 0.0025, (2, 4, "bid", 0): 0.0010,
        (2, 5, "ask", 1): 0.0008, (2, 5, "ask", 0): 0.0003,
        (2, 5, "bid", 1): 0.0005, (2, 5, "bid", 0): 0.0002,
        (2, 6, "ask", 1): 0.0001, (2, 6, "ask", 0): 0.00005,
        (2, 6, "bid", 1): 0.0001, (2, 6, "bid", 0): 0.00005,
    }
    if target_values:
        table3.update(target_values)
    return table3


def build_default_generator() -> np.ndarray:
    """Construct a plausible joint spread generator Q (36×36).

    Both options' marginal spread dynamics are mean-reverting toward d=1.
    The joint generator uses independence assumption between spreads.

    Returns
    -------
    np.ndarray shape (36, 36).
    """
    q_ind = np.zeros((6, 6))
    q_up = [2.0, 1.0, 0.5, 0.3, 0.2]
    q_dn = [4.0, 3.0, 2.0, 1.5, 1.0]

    for i in range(6):
        if i < 5:
            q_ind[i, i + 1] = q_up[i]
        if i > 0:
            q_ind[i, i - 1] = q_dn[i - 1]
        q_ind[i, i] = -q_ind[i, :].sum()

    Q = np.zeros((36, 36))
    for j in range(36):
        d1, d2 = spread_state_from_index(j)
        i1, i2 = d1 - 1, d2 - 1
        for k1 in range(6):
            if k1 != i1 and abs(q_ind[i1, k1]) > 1e-12:
                Q[j, k1 * 6 + i2] += q_ind[i1, k1]
        for k2 in range(6):
            if k2 != i2 and abs(q_ind[i2, k2]) > 1e-12:
                Q[j, i1 * 6 + k2] += q_ind[i2, k2]
        Q[j, j] = -Q[j, :].sum()

    return Q


def _precompute_make_control_arrays(
    z_grid: np.ndarray,
    nbrs: Dict[str, np.ndarray],
    lambda_bid: Dict[int, Dict[int, np.ndarray]],
    lambda_ask: Dict[int, Dict[int, np.ndarray]],
    target_alpha: Optional[Dict[Tuple[int, str], int]] = None,
) -> Dict:
    """Pre-compute arrays for vectorised make-control evaluation.

    For each (option, side, alpha), builds:
      - Rate array shape (36,)
      - Neighbour mask  shape (Nz,)  True = valid neighbour
      - Neighbour index shape (Nz,)  safe (0-clamped) indices
      - Half-spread gain array shape (36,) (per-state, since d depends on j)

    Parameters
    ----------
    target_alpha : optional dict (opt_id, side) → fixed alpha (for target policy).
                   None = optimise over alpha ∈ {0,1}.
    """
    Nz = len(z_grid)

    # Precompute d1_tick and d2_tick for each joint state j
    d1_ticks = np.array([spread_state_from_index(j)[0] for j in range(N_STATES)])
    d2_ticks = np.array([spread_state_from_index(j)[1] for j in range(N_STATES)])
    d_ticks = {1: d1_ticks, 2: d2_ticks}  # shape (36,)

    arrays = {}
    for opt_id in (1, 2):
        d_arr = d_ticks[opt_id]  # shape (36,)
        d_dollar = d_arr * TICK   # shape (36,)
        at_one = d_arr == 1       # boolean shape (36,) – forced conservative

        for side in ("bid", "ask"):
            nbr_key = f"{side}_{opt_id}"
            nbr_idx = nbrs[nbr_key].copy()        # shape (Nz,)
            valid = nbr_idx >= 0                   # shape (Nz,)
            safe_nbr = np.where(valid, nbr_idx, 0) # safe for indexing, masked later

            lam_dict_b = lambda_bid[opt_id]
            lam_dict_a = lambda_ask[opt_id]
            lam_dict = lam_dict_b if side == "bid" else lam_dict_a

            if target_alpha is not None:
                # Fixed alpha for target policy
                fixed_a = target_alpha.get((opt_id, side), 1)
                # At d=1, alpha is always 0
                alpha_arr = np.where(at_one, 0, fixed_a)  # shape (36,)
                lam = np.where(at_one, lam_dict[0], lam_dict[fixed_a])  # shape (36,)
                lam = np.nan_to_num(lam, nan=0.0)  # undefined → zero rate
                # half-spread gain: d/2 - δ*alpha
                gain = d_dollar / 2.0 - TICK * alpha_arr.astype(float)
                arrays[(opt_id, side)] = {
                    "lam": lam,
                    "gain": gain,
                    "valid": valid,
                    "safe_nbr": safe_nbr,
                    "mode": "fixed",
                }
            else:
                # Optimise: choose best alpha ∈ {0, 1}
                lam0 = np.nan_to_num(lam_dict[0].copy(), nan=0.0)  # undefined → zero
                lam1 = np.nan_to_num(lam_dict[1].copy(), nan=0.0)  # undefined → zero
                gain0 = d_dollar / 2.0          # shape (36,)
                gain1 = d_dollar / 2.0 - TICK   # shape (36,)
                arrays[(opt_id, side)] = {
                    "lam0": lam0, "lam1": lam1,
                    "gain0": gain0, "gain1": gain1,
                    "at_one": at_one,
                    "valid": valid,
                    "safe_nbr": safe_nbr,
                    "mode": "opt",
                }

    return arrays


def _vectorised_make_ctrl(
    phi_next: np.ndarray,
    mc_arrays: Dict,
    add_rebates: Optional[Dict[Tuple[int, str], np.ndarray]] = None,
) -> np.ndarray:
    """Evaluate make-control term vectorised over all (j, iz) at once.

    Returns
    -------
    ctrl : np.ndarray shape (36, Nz).
    """
    Nz = phi_next.shape[1]
    ctrl = np.zeros((N_STATES, Nz))

    for (opt_id, side), ar in mc_arrays.items():
        valid = ar["valid"]           # shape (Nz,)
        safe_nbr = ar["safe_nbr"]    # shape (Nz,)

        # phi_next[:, safe_nbr]  shape (36, Nz) – gather neighbour values
        phi_nbr = phi_next[:, safe_nbr]    # shape (36, Nz)
        delta_phi = phi_nbr - phi_next     # shape (36, Nz)
        # Mask inadmissible directions
        delta_phi[:, ~valid] = -np.inf

        if ar["mode"] == "fixed":
            lam = ar["lam"][:, None]   # shape (36, 1)
            gain = ar["gain"][:, None]  # shape (36, 1)
            H = lam * (gain + delta_phi)   # shape (36, Nz)
            H[:, ~valid] = 0.0
        else:
            # Optimise over alpha ∈ {0, 1}
            lam0 = ar["lam0"][:, None]
            lam1 = ar["lam1"][:, None]
            gain0 = ar["gain0"][:, None]
            gain1 = ar["gain1"][:, None]
            at_one = ar["at_one"][:, None]  # shape (36, 1) – must use alpha=0

            H0 = lam0 * (gain0 + delta_phi)
            H1 = lam1 * (gain1 + delta_phi)
            # When at_one: force alpha=0; else take max
            H = np.where(at_one, H0, np.maximum(H0, H1))
            H[:, ~valid] = 0.0

        if add_rebates is not None and (opt_id, side) in add_rebates:
            reb = add_rebates[(opt_id, side)]  # shape (36,)
            H += reb[:, None] * (H != 0.0)   # add rebate where execution happens

        ctrl += H

    return ctrl


def _build_impulse_flat_arrays(
    impulse_actions: Dict[int, List[Tuple[int, int, int]]],
    d1_ticks: np.ndarray,
    d2_ticks: np.ndarray,
    eps: float,
    eps_tilde: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert impulse_actions dict to flat sorted arrays for vectorised reduceat.

    Pre-computes the spread-state-dependent costs so only a single fancy-index
    lookup and one pass of np.maximum.reduceat are needed per time step.

    Returns
    -------
    imp_iz_from    : int (K,) – source delta indices, grouped by iz in order.
    imp_iz_post    : int (K,) – target delta indices.
    imp_cost_jk    : float (N_STATES, K) – cost per (state, action).
    imp_unique_iz  : int (G,) – unique source indices that have ≥1 action.
    imp_group_starts : int (G,) – start index of each iz-group in flat arrays.
    """
    all_iz_from: List[int] = []
    all_iz_post: List[int] = []
    all_abs_ell1: List[int] = []
    all_abs_ell2: List[int] = []

    for iz in sorted(impulse_actions.keys()):
        for ell1, ell2, iz_post in impulse_actions[iz]:
            all_iz_from.append(iz)
            all_iz_post.append(iz_post)
            all_abs_ell1.append(abs(ell1))
            all_abs_ell2.append(abs(ell2))

    K = len(all_iz_from)
    if K == 0:
        empty = np.array([], dtype=np.int32)
        return empty, empty, np.zeros((N_STATES, 0)), empty, empty

    imp_iz_from = np.array(all_iz_from, dtype=np.int32)
    imp_iz_post = np.array(all_iz_post, dtype=np.int32)
    abs_l1 = np.array(all_abs_ell1, dtype=float)  # (K,)
    abs_l2 = np.array(all_abs_ell2, dtype=float)  # (K,)

    d1_dollar = d1_ticks * TICK   # (N_STATES,)
    d2_dollar = d2_ticks * TICK   # (N_STATES,)

    # cost[k, j] = |ℓ1|*(d1_j/2+ε)+ε̃*1_{|ℓ1|>0} + |ℓ2|*(d2_j/2+ε)+ε̃*1_{|ℓ2|>0}
    cost_k_j = (
        abs_l1[:, None] * (d1_dollar[None, :] / 2.0 + eps)
        + (abs_l1[:, None] > 0) * eps_tilde
        + abs_l2[:, None] * (d2_dollar[None, :] / 2.0 + eps)
        + (abs_l2[:, None] > 0) * eps_tilde
    )  # (K, N_STATES)

    imp_cost_jk = cost_k_j.T.copy()  # (N_STATES, K)

    imp_unique_iz, imp_group_starts = np.unique(imp_iz_from, return_index=True)
    return imp_iz_from, imp_iz_post, imp_cost_jk, imp_unique_iz, imp_group_starts


def _vectorised_intervention_fast(
    phi_next: np.ndarray,
    imp_iz_post: np.ndarray,
    imp_cost_jk: np.ndarray,
    imp_unique_iz: np.ndarray,
    imp_group_starts: np.ndarray,
) -> np.ndarray:
    """Compute M̃ φ using precomputed flat arrays – no Python loops over Nz.

    Uses np.maximum.reduceat for group-wise max over each iz's action set.

    M̃ φ[j, iz] = max_{k: iz_from[k]=iz} { φ_next[j, iz_post[k]] - cost[j,k] }

    Returns
    -------
    M_vals : np.ndarray shape (N_STATES, Nz).
    """
    if imp_iz_post.size == 0:
        return phi_next.copy()

    M_vals = phi_next.copy()  # identity action included in initialisation

    # vals[j, k] = φ_next[j, iz_post[k]] - cost[j, k]  shape (N_STATES, K)
    vals = phi_next[:, imp_iz_post] - imp_cost_jk

    # For each spread state j, compute max over each iz-group and scatter back
    for j in range(N_STATES):
        group_max = np.maximum.reduceat(vals[j], imp_group_starts)  # (G,)
        M_vals[j, imp_unique_iz] = np.maximum(M_vals[j, imp_unique_iz], group_max)

    return M_vals


# Keep the old function for reference / test compatibility
def _vectorised_intervention(
    phi_next: np.ndarray,
    impulse_actions: Dict[int, List[Tuple[int, int, int]]],
    d1_ticks: np.ndarray,
    d2_ticks: np.ndarray,
    eps: float,
    eps_tilde: float,
) -> np.ndarray:
    """Legacy loop-based intervention operator (used in unit tests only).

    M̃ φ[j, iz] = max_{ℓ admissible at iz} { -cost(ℓ, j) + φ_next[j, iz_post] }
    """
    Nz = phi_next.shape[1]
    M_vals = phi_next.copy()

    d1_dollar = d1_ticks * TICK
    d2_dollar = d2_ticks * TICK

    for iz in range(Nz):
        actions = impulse_actions[iz]
        if not actions:
            continue
        for ell1, ell2, iz_post in actions:
            cost = np.zeros(N_STATES)
            if abs(ell1) > 0:
                cost += abs(ell1) * (d1_dollar / 2.0 + eps) + eps_tilde
            if abs(ell2) > 0:
                cost += abs(ell2) * (d2_dollar / 2.0 + eps) + eps_tilde
            val = -cost + phi_next[:, iz_post]
            better = val > M_vals[:, iz]
            M_vals[better, iz] = val[better]

    return M_vals


class QVISolver:
    """Backward semi-implicit penalized QVI solver (vectorised NumPy).

    Parameters
    ----------
    T      : float – time horizon (seconds).
    N      : int   – number of time steps.
    gamma  : float – running delta-risk aversion.
    gamma_prime : float – terminal delta-risk aversion.
    rho    : float – penalty parameter.
    delta_bar : float – inventory bound.
    delta_1, delta_2 : float – option deltas.
    ell_bar : int – market-order size cap.
    eps    : float – per-unit market-order fee.
    eps_tilde : float – fixed market-order fee.
    Q      : np.ndarray shape (36, 36) – spread generator.
    intensities : dict – execution intensities from calibration.
    target_alpha : optional dict (opt_id, side) → fixed alpha for target policy.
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
        target_alpha: Optional[Dict] = None,
        rebate_arrays: Optional[Dict] = None,
    ) -> None:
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

        self.z_grid = build_delta_grid(delta_bar)
        self.Nz = len(self.z_grid)

        self.Q = Q if Q is not None else build_default_generator()

        intens = intensities if intensities is not None else build_default_intensities()
        self.lambda_bid, self.lambda_ask = build_lambda_arrays(intens)

        self.nbrs = build_limit_order_neighbours(
            self.z_grid, delta_1, delta_2, delta_bar
        )
        self.impulse_actions = build_impulse_actions(
            self.z_grid, delta_1, delta_2, delta_bar, ell_bar
        )

        # Precomputed state arrays
        self.d1_ticks = np.array([spread_state_from_index(j)[0] for j in range(N_STATES)])
        self.d2_ticks = np.array([spread_state_from_index(j)[1] for j in range(N_STATES)])

        # Pre-compute make-control arrays
        self.mc_arrays = _precompute_make_control_arrays(
            self.z_grid, self.nbrs, self.lambda_bid, self.lambda_ask,
            target_alpha=target_alpha,
        )

        # Pre-compute flat impulse arrays for vectorised intervention (eliminates
        # the nested Python loop over Nz × n_actions per time step)
        (
            self._imp_iz_from,
            self._imp_iz_post,
            self._imp_cost_jk,
            self._imp_unique_iz,
            self._imp_group_starts,
        ) = _build_impulse_flat_arrays(
            self.impulse_actions,
            self.d1_ticks,
            self.d2_ticks,
            eps,
            eps_tilde,
        )
        logger.debug(
            "Precomputed %d impulse actions across %d unique source nodes.",
            len(self._imp_iz_from), len(self._imp_unique_iz),
        )

        # Optional rebate arrays (for target policy with rebate)
        self.rebate_arrays = rebate_arrays

        self.phi_T = None
        self.phi_0 = None

    def solve(self, store_all: bool = False) -> np.ndarray:
        """Run backward semi-implicit recursion (vectorised).

        Parameters
        ----------
        store_all : bool – store all time slices (required for LUB computation).

        Returns
        -------
        phi : np.ndarray shape (N+1, 36, Nz) if store_all, else (2, 36, Nz).
        """
        Nz = self.Nz
        h = self.h
        rho_h = self.rho * h

        # Allocate
        if store_all:
            phi = np.zeros((self.N + 1, N_STATES, Nz))
        else:
            phi = np.zeros((2, N_STATES, Nz))

        # Terminal condition: φ_d(T, z) = -γ' z²
        phi_next = -self.gamma_prime * self.z_grid[None, :] ** 2 * np.ones((N_STATES, 1))

        if store_all:
            phi[self.N] = phi_next.copy()
        else:
            phi[1] = phi_next.copy()

        logger.info(
            "Starting vectorised backward QVI: T=%.1f, N=%d, h=%.5f, Nz=%d.",
            self.T, self.N, h, Nz,
        )

        # Running delta penalty: shape (1, Nz)
        run_pen = self.gamma * self.z_grid[None, :] ** 2  # shape (1, Nz)

        for n_step in range(self.N - 1, -1, -1):
            # ── Generator term: Q @ phi_next  shape (36, Nz) ─────────────────
            gen_term = self.Q @ phi_next           # shape (36, Nz)

            # ── Make-control term ─────────────────────────────────────────────
            ctrl_term = _vectorised_make_ctrl(
                phi_next, self.mc_arrays,
                add_rebates=self.rebate_arrays,
            )

            # ── RHS ──────────────────────────────────────────────────────────
            rhs = phi_next + h * (gen_term + ctrl_term - run_pen)

            # ── Intervention operator (vectorised, no Python loop over Nz) ───
            M_vals = _vectorised_intervention_fast(
                phi_next,
                self._imp_iz_post,
                self._imp_cost_jk,
                self._imp_unique_iz,
                self._imp_group_starts,
            )

            # ── Penalized node solve (vectorised branch selection) ────────────
            # Case 1 (no penalty): rhs >= M_vals  → phi_curr = rhs
            # Case 2 (penalty):    rhs < M_vals   → phi_curr = (rhs + ρh M) / (1+ρh)
            phi_explicit = rhs
            phi_implicit = (rhs + rho_h * M_vals) / (1.0 + rho_h)
            phi_curr = np.where(phi_explicit >= M_vals, phi_explicit, phi_implicit)

            phi_next = phi_curr

            if store_all:
                phi[n_step] = phi_curr
            if n_step == 0 and not store_all:
                phi[0] = phi_curr

            if n_step % 500 == 0:
                logger.info("  Step %d/%d done.", self.N - n_step, self.N)

        self.phi_T = phi[self.N if store_all else 1].copy()
        self.phi_0 = phi[0].copy()
        logger.info("QVI solve complete.")
        return phi

    def validate_terminal(self, phi: np.ndarray) -> None:
        """Assert terminal condition φ(T, z) = -γ' z²."""
        idx_T = self.N if phi.shape[0] == self.N + 1 else 1
        terminal = phi[idx_T]
        expected = -self.gamma_prime * self.z_grid[None, :] ** 2
        assert np.allclose(terminal, expected, atol=1e-8), (
            "Terminal condition violated."
        )
        logger.info("Terminal condition validated.")
