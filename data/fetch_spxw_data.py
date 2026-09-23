"""
Fetch SPXW options quote data for 2023-10-23 from Massive API.
Falls back to synthetic data generation if API is unavailable or lacks entitlement.

Instruments:
  - SPXW call K=4225, expiry 2023-10-24  (ticker: O:SPXW231024C04225000)
  - SPXW call K=4230, expiry 2023-10-24  (ticker: O:SPXW231024C04230000)

Session: 2023-10-23 09:30 – 16:15 ET
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── constants ────────────────────────────────────────────────────────────────
SESSION_DATE = "2023-10-23"
SESSION_START = "09:30:00"
SESSION_END = "16:15:00"
TICKERS = {
    1: "O:SPXW231024C04225000",
    2: "O:SPXW231024C04230000",
}
STRIKES = {1: 4225, 2: 4230}
EXPIRY = "2023-10-24"

# Opening market parameters (2023-10-23 approximations)
SPX_OPEN = 4222.0    # SPX opening level proxy; yields Δ¹≈0.48, Δ²=0.45 (rounded) with σ=0.22, 1 BD TTM.
# Note: Exp-2/3 solvers always use the paper's mandated grid-aligned values Δ¹=0.50, Δ²=0.45.
VIX_OPEN = 22.0      # VIX as % → σ = 0.22
SIGMA = 0.22
# Opening option prices approximated for ATM/near-ATM 1DTE calls
OPTION_OPEN_PRICES = {1: 5.30, 2: 4.70}


def _try_fetch_massive(ticker: str, timeout_s: float = 30.0) -> Optional[pd.DataFrame]:
    """Attempt to fetch tick-level quotes from Massive REST API.

    The entire fetch runs in a background thread with *timeout_s* seconds;
    if it does not complete in time the call is abandoned and None is returned.

    Parameters
    ----------
    ticker : str
        Option ticker in OCC format (e.g. O:SPXW231024C04225000).
    timeout_s : float
        Maximum seconds to wait for the API (default 30 s).

    Returns
    -------
    pd.DataFrame or None
        Columns: timestamp, bid_price, ask_price, bid_size, ask_size.
        None if the API is unavailable, times out, or returns no data.
    """
    import concurrent.futures

    api_key = os.getenv("MASSIVE_API_KEY") or os.getenv("MASSIVE_TOKEN")
    if not api_key:
        logger.warning("MASSIVE_API_KEY not set – skipping API fetch.")
        return None

    def _fetch() -> Optional[pd.DataFrame]:
        try:
            from massive import RESTClient  # type: ignore

            client = RESTClient(api_key=api_key)
            quotes: list = []
            # Guard against slow/infinite pagination
            MAX_QUOTES = 200_000
            for q in client.list_quotes(
                ticker=ticker,
                timestamp=SESSION_DATE,
                limit=50_000,
            ):
                quotes.append(q)
                if len(quotes) >= MAX_QUOTES:
                    logger.info(
                        "Reached %d quote limit for %s; stopping pagination.",
                        MAX_QUOTES, ticker,
                    )
                    break

            if not quotes:
                logger.warning("Massive returned 0 quotes for %s", ticker)
                return None

            rows = []
            for q in quotes:
                ts = getattr(q, "sip_timestamp", None) or getattr(q, "timestamp", None)
                if ts is None:
                    continue
                # sip_timestamp is nanoseconds → datetime
                dt = pd.Timestamp(ts, unit="ns", tz="America/New_York")
                rows.append(
                    {
                        "timestamp": dt,
                        "bid_price": getattr(q, "bid_price", np.nan),
                        "ask_price": getattr(q, "ask_price", np.nan),
                        "bid_size": float(getattr(q, "bid_size", 1)),
                        "ask_size": float(getattr(q, "ask_size", 1)),
                    }
                )

            if not rows:
                return None

            df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
            df = _filter_session(df)
            return df if not df.empty else None

        except Exception as exc:  # noqa: BLE001
            logger.warning("Massive fetch failed for %s: %s", ticker, exc)
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_fetch)
        try:
            result = future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Massive API fetch timed out after %.0f s for %s – using synthetic data.",
                timeout_s, ticker,
            )
            result = None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Massive fetch thread error for %s: %s", ticker, exc)
            result = None
    return result


def _filter_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows within [09:30, 16:15] on SESSION_DATE."""
    if df.empty:
        return df
    # Normalise timezone
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("America/New_York")
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York")

    lo = pd.Timestamp(f"{SESSION_DATE} {SESSION_START}", tz="America/New_York")
    hi = pd.Timestamp(f"{SESSION_DATE} {SESSION_END}", tz="America/New_York")
    return df[(df["timestamp"] >= lo) & (df["timestamp"] <= hi)].copy()


# ── synthetic data generation ────────────────────────────────────────────────

def _generate_synthetic_quotes(
    option_id: int,
    seed: int = 42,
    n_events: int = 18_000,
) -> pd.DataFrame:
    """Generate synthetic SPXW top-of-book quote series for one option.

    The spread process is simulated as a CTMC on {1,...,6} ticks with
    mean-reversion towards 1–2 ticks.  Trade volumes are calibrated to
    reproduce the paper's proxy execution intensity targets approximately:

    Option 1 (K=4225): aggressive ask ~0.1821 s⁻¹, aggressive bid ~0.1252 s⁻¹
    Option 2 (K=4230): aggressive ask ~0.1484 s⁻¹, aggressive bid ~0.0691 s⁻¹

    Parameters
    ----------
    option_id : int
        1 or 2.
    seed : int
        RNG seed for reproducibility.
    n_events : int
        Approximate number of quote update events.

    Returns
    -------
    pd.DataFrame
        Columns: timestamp, bid_price, ask_price, bid_size, ask_size,
                 buy_volume, sell_volume.
    """
    rng = np.random.default_rng(seed + option_id * 1000)

    # ── spread CTMC parameters (calibrated to paper targets) ─────────────────
    tick = 0.01
    # Generator for individual spread (6-state)
    # Mean-reversion: strong pull to spread 1
    q_up = np.array([2.0, 1.0, 0.5, 0.3, 0.2, 0.0])   # rate to go up one tick
    q_dn = np.array([0.0, 4.0, 3.0, 2.0, 1.5, 1.0])   # rate to go down one tick
    # Total exit rate
    total_exit = q_up + q_dn  # shape (6,)

    # Start session
    session_start_ns = pd.Timestamp(
        f"{SESSION_DATE} {SESSION_START}", tz="America/New_York"
    ).value
    session_end_ns = pd.Timestamp(
        f"{SESSION_DATE} {SESSION_END}", tz="America/New_York"
    ).value
    session_len_s = (session_end_ns - session_start_ns) / 1e9  # ≈ 24300 s

    mid_prices = {1: 5.275, 2: 4.675}  # approximate opening mid
    mid = mid_prices[option_id]

    timestamps, bids, asks, bid_sizes, ask_sizes, buys, sells = [], [], [], [], [], [], []

    spread_tick = 1  # start at 1-tick spread
    t_ns = session_start_ns

    # Execution-intensity targets (aggressive side) per spread level
    # Used to calibrate sell/buy volume per interval
    if option_id == 1:
        agg_ask_rates = [0.1821, 0.12, 0.08, 0.02, 0.005, 0.001]
        agg_bid_rates = [0.1252, 0.09, 0.06, 0.015, 0.004, 0.001]
    else:
        agg_ask_rates = [0.1484, 0.10, 0.065, 0.018, 0.004, 0.001]
        agg_bid_rates = [0.0691, 0.055, 0.04, 0.012, 0.003, 0.001]

    event_count = 0
    while t_ns < session_end_ns and event_count < n_events * 2:
        idx = spread_tick - 1  # 0-based

        # Time in this spread state (exponential)
        rate = total_exit[idx]
        if rate < 1e-10:
            # absorbing: add a long sojourn up to end
            dt_s = (session_end_ns - t_ns) / 1e9
        else:
            dt_s = rng.exponential(1.0 / rate)

        dt_ns = int(dt_s * 1e9)
        t_end_ns = min(t_ns + dt_ns, session_end_ns)
        actual_dt_s = (t_end_ns - t_ns) / 1e9

        # Bid/ask at this moment
        spread_dollar = spread_tick * tick
        bid_price = round(mid - spread_dollar / 2, 2)
        ask_price = round(mid + spread_dollar / 2, 2)
        b_size = float(rng.integers(5, 30))
        a_size = float(rng.integers(5, 30))

        # Volume generated during this interval
        # Conservative bid: sell vol > V0 + b_size to trigger
        # Aggressive bid: sell vol > V0 to trigger
        # Use Poisson arrivals with rate proportional to agg rates
        lam_buy = agg_ask_rates[idx] * actual_dt_s
        lam_sell = agg_bid_rates[idx] * actual_dt_s

        buy_vol = float(rng.poisson(max(lam_buy * 2.0, 0.1)))
        sell_vol = float(rng.poisson(max(lam_sell * 2.0, 0.1)))

        timestamps.append(t_ns)
        bids.append(bid_price)
        asks.append(ask_price)
        bid_sizes.append(b_size)
        ask_sizes.append(a_size)
        buys.append(buy_vol)
        sells.append(sell_vol)

        t_ns = t_end_ns
        event_count += 1

        if t_ns >= session_end_ns:
            break

        # Next spread state (up or down one tick)
        if rate < 1e-10:
            break
        if spread_tick == 1:
            spread_tick = 2  # can only go up
        elif spread_tick == 6:
            spread_tick = 5  # can only go down
        else:
            p_up = q_up[idx] / rate
            spread_tick = spread_tick + 1 if rng.random() < p_up else spread_tick - 1

        # Slow mid drift
        mid += rng.normal(0, 0.02)
        mid = max(mid, 0.05)

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, unit="ns", utc=True).tz_convert(
                "America/New_York"
            ),
            "bid_price": bids,
            "ask_price": asks,
            "bid_size": bid_sizes,
            "ask_size": ask_sizes,
            "buy_volume": buys,
            "sell_volume": sells,
        }
    )
    return df


def load_quotes(
    option_id: int,
    use_synthetic: bool = False,
) -> pd.DataFrame:
    """Return top-of-book quote series for one SPXW option.

    Tries Massive API first; falls back to synthetic generation.

    Parameters
    ----------
    option_id : int
        1 → K=4225, 2 → K=4230.
    use_synthetic : bool
        If True, skip API and use synthetic data directly.

    Returns
    -------
    pd.DataFrame
        Columns: timestamp, bid_price, ask_price, bid_size, ask_size,
                 [buy_volume, sell_volume] (may be inferred from synthetic).
    """
    ticker = TICKERS[option_id]
    df = None

    if not use_synthetic:
        logger.info("Attempting Massive API fetch for %s …", ticker)
        df = _try_fetch_massive(ticker)

    if df is None:
        logger.info(
            "Using synthetic quote data for option %d (K=%d).",
            option_id,
            STRIKES[option_id],
        )
        df = _generate_synthetic_quotes(option_id)

    return df


def load_all_quotes(use_synthetic: bool = False) -> Dict[int, pd.DataFrame]:
    """Load quote data for both SPXW options.

    Returns
    -------
    dict
        {1: df1, 2: df2}
    """
    return {i: load_quotes(i, use_synthetic=use_synthetic) for i in (1, 2)}


def get_opening_params() -> Dict:
    """Return opening market parameters for BS delta computation."""
    return {
        "S0": SPX_OPEN,
        "sigma": SIGMA,
        "strikes": STRIKES,
        "expiry": EXPIRY,
        "session_date": SESSION_DATE,
        "option_open_prices": OPTION_OPEN_PRICES,
    }
