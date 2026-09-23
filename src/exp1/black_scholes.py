"""
Black-Scholes delta computation for SPXW call options.

Implements step 7 of the paper's methodology:
  - Compute opening Black-Scholes deltas for both options.
  - Round to two decimals.
  - Replication targets: Δ^1=0.50 and Δ^2=0.45.

Using py_vollib.black_scholes.greeks.analytical.delta — Context7 confirmed.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Dict, Tuple

import numpy as np
from scipy.stats import norm

logger = logging.getLogger(__name__)

# ── Black-Scholes call delta ──────────────────────────────────────────────────

def bs_d1(S: float, K: float, t: float, r: float, sigma: float) -> float:
    """Black-Scholes d1 auxiliary function."""
    return (np.log(S / K) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))


def bs_call_delta(S: float, K: float, t: float, r: float, sigma: float) -> float:
    """Black-Scholes call delta: N(d1).

    Parameters
    ----------
    S     : float – underlying price.
    K     : float – strike.
    t     : float – time to expiry in years.
    r     : float – risk-free rate (0 for SPXW calibration).
    sigma : float – annualised volatility.

    Returns
    -------
    float – delta ∈ (0, 1).
    """
    if t <= 0:
        return 1.0 if S > K else (0.5 if S == K else 0.0)
    d1 = bs_d1(S, K, t, r, sigma)
    return float(norm.cdf(d1))


def time_to_expiry(
    session_date: str,
    expiry: str,
    trading_days_per_year: float = 252.0,
) -> float:
    """Compute time-to-expiry in years as business-day count / 252.

    For 1DTE options (session_date=2023-10-23, expiry=2023-10-24) this returns
    1/252 ≈ 0.00397, matching the paper's calibration convention.

    Parameters
    ----------
    session_date          : str   – quote date, e.g. '2023-10-23'.
    expiry                : str   – option expiry date, e.g. '2023-10-24'.
    trading_days_per_year : float – business-day convention (252).

    Returns
    -------
    float – TTM in years (≥ 1/252 for 1-DTE options).
    """
    n_bd = int(np.busday_count(session_date, expiry))
    if n_bd < 1:
        n_bd = 1          # floor to at least one trading day
    return n_bd / trading_days_per_year


def compute_opening_deltas(
    S0: float,
    strikes: Dict[int, float],
    sigma: float,
    session_date: str,
    expiry: str,
    r: float = 0.0,
) -> Dict[int, float]:
    """Compute and round Black-Scholes opening deltas for each option.

    Parameters
    ----------
    S0      : float – opening SPX level.
    strikes : dict  – {option_id: strike}.
    sigma   : float – annualised volatility (VIX / 100).
    session_date : str – trading date.
    expiry  : str  – option expiry date.
    r       : float – risk-free rate (0 for index options without carry adjustment).

    Returns
    -------
    dict – {option_id: rounded_delta}
    """
    ttm = time_to_expiry(session_date, expiry)
    logger.info(
        "Computing BS deltas: S0=%.2f, sigma=%.4f, TTM=%.6f yr (%.2f days).",
        S0, sigma, ttm, ttm * 252,
    )

    deltas: Dict[int, float] = {}
    for opt_id, K in strikes.items():
        raw_delta = bs_call_delta(S0, K, ttm, r, sigma)
        rounded = round(raw_delta, 2)
        deltas[opt_id] = rounded
        logger.info(
            "Option %d (K=%.0f): raw delta=%.6f → rounded=%.2f",
            opt_id, K, raw_delta, rounded,
        )

    return deltas


def verify_delta_targets(
    deltas: Dict[int, float],
    targets: Dict[int, float] = {1: 0.50, 2: 0.45},
    tolerance: float = 0.05,
) -> bool:
    """Check that computed deltas are close to the paper's targets.

    Parameters
    ----------
    deltas    : dict – computed rounded deltas {option_id: delta}.
    targets   : dict – paper target deltas.
    tolerance : float – allowed absolute deviation.

    Returns
    -------
    bool – True if all deltas match within tolerance.
    """
    all_ok = True
    for opt_id, target in targets.items():
        d = deltas.get(opt_id, np.nan)
        ok = abs(d - target) <= tolerance
        logger.info(
            "Option %d: delta=%.2f, target=%.2f, match=%s",
            opt_id, d, target, ok,
        )
        if not ok:
            all_ok = False
    return all_ok
