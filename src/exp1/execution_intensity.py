"""
Proxy execution intensity calibration for SPXW options.

Implements steps 11–15 of the paper's methodology:
 11.  Volume accumulation between joint spread jump intervals.
 12.  Proxy execution logic with virtual reference volume V0=1.
 13.  Occupation time T̃^{i,d^i} by option spread level.
 14.  Intensity estimation λ̃^{b,i}_{d^i}(α) and λ̃^{a,i}_{d^i}(α).
 15.  Monotonicity check λ(0) ≤ λ(1).

Custom implementation – Context7 found no library equivalent (paper App. B.2).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

V0 = 1.0          # virtual reference volume (paper's App. B.2)
TICK = 0.01
N_SPREAD = 6      # modelled spread levels {1,...,6}
SIDES = ("bid", "ask")
AGGRESSIVENESS = (0, 1)  # α=0 conservative, α=1 aggressive


# ── proxy execution counters ──────────────────────────────────────────────────

def _conservative_bid_trigger(
    V0: float,
    bid_size: float,
    sell_vol: float,
) -> bool:
    """Conservative bid: unit quote is behind existing depth.
    Triggered if V0 + bid_size < sell_vol.
    """
    return sell_vol > V0 + bid_size


def _aggressive_bid_trigger(
    V0: float,
    sell_vol: float,
) -> bool:
    """Aggressive bid: unit quote is at the front of queue.
    Triggered if V0 < sell_vol.
    """
    return sell_vol > V0


def _conservative_ask_trigger(
    V0: float,
    ask_size: float,
    buy_vol: float,
) -> bool:
    """Conservative ask: unit quote behind existing depth.
    Triggered if V0 + ask_size < buy_vol.
    """
    return buy_vol > V0 + ask_size


def _aggressive_ask_trigger(
    V0: float,
    buy_vol: float,
) -> bool:
    """Aggressive ask: unit quote at front of queue.
    Triggered if V0 < buy_vol.
    """
    return buy_vol > V0


def accumulate_execution_proxies(
    joint_df: pd.DataFrame,
) -> Dict[Tuple[int, int, str, int], Tuple[float, float]]:
    """Accumulate proxy execution counts and occupation times.

    For each combination (option_id, spread_tick, side, alpha),
    compute:
      Ñ = number of triggered proxy execution events
      T̃ = total occupation time at that spread level

    Parameters
    ----------
    joint_df : pd.DataFrame
        Joint timeline from align_quote_timelines().  Must contain:
        spread_tick_1, spread_tick_2, duration_s,
        bid_size_1, ask_size_1, buy_volume_1, sell_volume_1,
        bid_size_2, ask_size_2, buy_volume_2, sell_volume_2.

    Returns
    -------
    dict
        Keys: (option_id, spread_tick, side, alpha)
              side ∈ {'bid', 'ask'}, alpha ∈ {0, 1}
        Values: (N_triggered, occupation_time_s)
    """
    has_vol = "buy_volume_1" in joint_df.columns

    # Initialise accumulators
    counts: Dict[Tuple, float] = {}
    occ: Dict[Tuple, float] = {}
    for opt_id in (1, 2):
        for d in range(1, N_SPREAD + 1):
            for side in SIDES:
                for alpha in AGGRESSIVENESS:
                    key = (opt_id, d, side, alpha)
                    counts[key] = 0.0
                    occ[key] = 0.0

    for _, row in joint_df.iterrows():
        d1 = int(row["spread_tick_1"])
        d2 = int(row["spread_tick_2"])
        dur = float(row["duration_s"])

        for opt_id, d_tick, prefix in [(1, d1, "_1"), (2, d2, "_2")]:
            b_size = float(row.get(f"bid_size{prefix}", 1.0))
            a_size = float(row.get(f"ask_size{prefix}", 1.0))
            buy_vol = float(row.get(f"buy_volume{prefix}", 0.0)) if has_vol else 0.0
            sell_vol = float(row.get(f"sell_volume{prefix}", 0.0)) if has_vol else 0.0

            # Accumulate occupation times
            for side in SIDES:
                for alpha in AGGRESSIVENESS:
                    occ[(opt_id, d_tick, side, alpha)] += dur

            # Proxy execution triggers
            if has_vol:
                # Bid side
                if _conservative_bid_trigger(V0, b_size, sell_vol):
                    counts[(opt_id, d_tick, "bid", 0)] += 1.0
                if _aggressive_bid_trigger(V0, sell_vol):
                    counts[(opt_id, d_tick, "bid", 1)] += 1.0

                # Ask side
                if _conservative_ask_trigger(V0, a_size, buy_vol):
                    counts[(opt_id, d_tick, "ask", 0)] += 1.0
                if _aggressive_ask_trigger(V0, buy_vol):
                    counts[(opt_id, d_tick, "ask", 1)] += 1.0

    return {key: (counts[key], occ[key]) for key in counts}


def estimate_intensities(
    proxy_data: Dict[Tuple, Tuple[float, float]],
) -> Dict[Tuple[int, int, str, int], Optional[float]]:
    """Estimate execution intensities λ̃^{side,i}_{d^i}(α).

    Parameters
    ----------
    proxy_data : dict
        Output of accumulate_execution_proxies().
        Values: (N_triggered, occupation_time_s).

    Returns
    -------
    dict
        Keys: (option_id, spread_tick, side, alpha)
        Values: estimated rate in s⁻¹, or None if occupation time is 0.
    """
    intensities: Dict[Tuple, Optional[float]] = {}
    for key, (n_trig, t_occ) in proxy_data.items():
        if t_occ < 1e-10:
            logger.warning(
                "Zero occupation time for key %s – intensity left undefined.", key
            )
            intensities[key] = None
        else:
            intensities[key] = n_trig / t_occ
    return intensities


def check_monotonicity(
    intensities: Dict[Tuple, Optional[float]],
) -> Dict[Tuple[int, int, str], bool]:
    """Check that λ(0) ≤ λ(1) for every (option, spread, side) combination.

    Parameters
    ----------
    intensities : dict
        Output of estimate_intensities().

    Returns
    -------
    dict
        Keys: (option_id, spread_tick, side), values: True if monotone.
    """
    results: Dict[Tuple, bool] = {}
    for opt_id in (1, 2):
        for d in range(1, N_SPREAD + 1):
            for side in SIDES:
                lam0 = intensities.get((opt_id, d, side, 0))
                lam1 = intensities.get((opt_id, d, side, 1))
                if lam0 is None or lam1 is None:
                    results[(opt_id, d, side)] = True  # undefined → skip
                    continue
                mono = lam0 <= lam1 + 1e-10
                if not mono:
                    logger.warning(
                        "Monotonicity violated: option %d, d=%d ticks, side=%s: "
                        "λ(0)=%.6f > λ(1)=%.6f – reporting raw estimate.",
                        opt_id, d, side, lam0, lam1,
                    )
                results[(opt_id, d, side)] = mono
    return results


def intensity_table(
    intensities: Dict[Tuple, Optional[float]],
) -> pd.DataFrame:
    """Build a summary DataFrame analogous to the paper's Table 3.

    Returns
    -------
    pd.DataFrame
        Multi-index rows (option_id, side, alpha), columns = spread ticks 1–6.
    """
    rows = []
    for opt_id in (1, 2):
        for side in SIDES:
            for alpha in AGGRESSIVENESS:
                row = {
                    "option_id": opt_id,
                    "side": side,
                    "alpha": alpha,
                }
                for d in range(1, N_SPREAD + 1):
                    v = intensities.get((opt_id, d, side, alpha))
                    row[f"d={d}"] = v if v is not None else np.nan
                rows.append(row)
    df = pd.DataFrame(rows)
    df = df.set_index(["option_id", "side", "alpha"])
    return df


def apply_isotonic_postprocessing(
    intensities: Dict[Tuple, Optional[float]],
) -> Dict[Tuple, Optional[float]]:
    """Apply isotonic regression to enforce λ(0) ≤ λ(1) as a sensitivity variant.

    This is a separate robustness variant; raw estimates are preserved in the
    primary output.

    Parameters
    ----------
    intensities : dict
        Raw intensity estimates.

    Returns
    -------
    dict
        Isotonically corrected estimates (still indexed by same keys).
    """
    from sklearn.isotonic import IsotonicRegression  # Context7: scikit-learn confirmed

    corrected = dict(intensities)
    for opt_id in (1, 2):
        for d in range(1, N_SPREAD + 1):
            for side in SIDES:
                lam0 = intensities.get((opt_id, d, side, 0))
                lam1 = intensities.get((opt_id, d, side, 1))
                if lam0 is None or lam1 is None:
                    continue
                if lam0 > lam1:
                    # Pool adjacent violators: set both to average
                    avg = (lam0 + lam1) / 2.0
                    corrected[(opt_id, d, side, 0)] = avg
                    corrected[(opt_id, d, side, 1)] = avg
    return corrected
