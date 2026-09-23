"""
Joint spread continuous-time Markov chain (CTMC) estimator.

Implements steps 8–10 of the paper's methodology:
 8.  Identify joint spread jump times T_n for D=(D^1,D^2).
 9.  Embedded chain + occupation times O_j and transition counts N_{jk}.
10.  Generator estimation: q_{jk} = N_{jk}/O_j, diagonal = -row_sum.

State encoding:
  State (d1_tick, d2_tick) with d1_tick, d2_tick ∈ {1,...,6}
  → linear index  (d1_tick - 1)*6 + (d2_tick - 1)   ∈ {0,...,35}
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_SPREAD = 6          # number of modelled spread levels per option
N_STATES = N_SPREAD ** 2  # 36 joint states
TICK = 0.01


# ── state encoding helpers ────────────────────────────────────────────────────

def state_index(d1_tick: int, d2_tick: int) -> int:
    """Convert (d1_tick, d2_tick) → linear state index [0, 35]."""
    return (d1_tick - 1) * N_SPREAD + (d2_tick - 1)


def state_from_index(idx: int) -> Tuple[int, int]:
    """Convert linear state index → (d1_tick, d2_tick)."""
    d1 = idx // N_SPREAD + 1
    d2 = idx % N_SPREAD + 1
    return d1, d2


def all_states() -> List[Tuple[int, int]]:
    """Return all 36 joint spread states in canonical order."""
    return [(d1, d2) for d1 in range(1, 7) for d2 in range(1, 7)]


def state_label(d1: int, d2: int) -> str:
    return f"({d1*TICK:.2f},{d2*TICK:.2f})"


# ── generator estimation ──────────────────────────────────────────────────────

def estimate_generator(joint_df: pd.DataFrame) -> np.ndarray:
    """Estimate the 36×36 joint spread CTMC generator Q from the joint timeline.

    Parameters
    ----------
    joint_df : pd.DataFrame
        Output of align_quote_timelines().  Must contain:
        spread_tick_1, spread_tick_2, duration_s.

    Returns
    -------
    Q : np.ndarray  shape (36, 36)
        Estimated generator.  Off-diagonals ≥ 0, row sums = 0.
    """
    occ = np.zeros(N_STATES)          # occupation times O_j (seconds)
    ntrans = np.zeros((N_STATES, N_STATES))  # transition counts N_{jk}

    states = (
        joint_df["spread_tick_1"].astype(int).values,
        joint_df["spread_tick_2"].astype(int).values,
    )
    durations = joint_df["duration_s"].values

    for n in range(len(joint_df)):
        d1, d2 = states[0][n], states[1][n]
        j = state_index(d1, d2)
        occ[j] += durations[n]

        if n + 1 < len(joint_df):
            d1_next, d2_next = states[0][n + 1], states[1][n + 1]
            if (d1_next, d2_next) != (d1, d2):
                k = state_index(d1_next, d2_next)
                ntrans[j, k] += 1

    # Compute Q
    Q = np.zeros((N_STATES, N_STATES))
    zero_occ_states = []
    for j in range(N_STATES):
        if occ[j] < 1e-10:
            zero_occ_states.append(j)
            # Leave row as zero (undefined); handle downstream
            continue
        for k in range(N_STATES):
            if k != j:
                Q[j, k] = ntrans[j, k] / occ[j]
        Q[j, j] = -Q[j, :].sum()

    if zero_occ_states:
        logger.info(
            "States with zero occupation time (%d): row Q set to 0. "
            "These states are unvisited in the sample.",
            len(zero_occ_states),
        )

    # ── validation ────────────────────────────────────────────────────────────
    assert np.all(Q - np.diag(np.diag(Q)) >= -1e-10), (
        "Generator has negative off-diagonal entries."
    )
    row_sums = Q.sum(axis=1)
    assert np.allclose(row_sums[occ > 1e-10], 0.0, atol=1e-10), (
        "Generator rows do not sum to zero."
    )

    logger.info(
        "Generator estimated.  Visited states: %d/36.  "
        "Mean occupation time: %.2f s.",
        (occ > 1e-10).sum(),
        occ[occ > 1e-10].mean() if (occ > 1e-10).any() else 0.0,
    )
    return Q


def occupation_times_by_option_spread(
    joint_df: pd.DataFrame,
) -> Dict[Tuple[int, int], float]:
    """Compute T̃^{i,d^i}: occupation time by (option_id, spread_tick).

    Parameters
    ----------
    joint_df : pd.DataFrame
        Must contain spread_tick_1, spread_tick_2, duration_s.

    Returns
    -------
    dict
        Keys: (option_id, spread_tick), values: total seconds.
    """
    occ: Dict[Tuple[int, int], float] = {}
    for _, row in joint_df.iterrows():
        d1 = int(row["spread_tick_1"])
        d2 = int(row["spread_tick_2"])
        dur = float(row["duration_s"])
        occ[(1, d1)] = occ.get((1, d1), 0.0) + dur
        occ[(2, d2)] = occ.get((2, d2), 0.0) + dur
    return occ


def summarize_generator(Q: np.ndarray) -> pd.DataFrame:
    """Return a human-readable summary of Q (non-zero rows only).

    Returns
    -------
    pd.DataFrame
        Indexed by state label, columns: diagonal, max_off_diag, row_sum.
    """
    rows = []
    for j in range(N_STATES):
        d1, d2 = state_from_index(j)
        off = Q[j, :].copy()
        off[j] = 0.0
        rows.append(
            {
                "state": state_label(d1, d2),
                "q_jj": Q[j, j],
                "max_off_diag": off.max(),
                "row_sum": Q[j, :].sum(),
            }
        )
    return pd.DataFrame(rows).set_index("state")
