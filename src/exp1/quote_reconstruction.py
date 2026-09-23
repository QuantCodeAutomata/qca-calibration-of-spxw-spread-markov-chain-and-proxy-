"""
Quote reconstruction and spread construction for SPXW options.

Steps implemented:
 3. Best-quote reconstruction (piecewise constant between updates).
 4. Spread construction: D_t^i = ask - bid in dollars and ticks.
 5. Diagnostic resampling onto 1-second grid (for plotting only).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

TICK = 0.01          # dollar tick size δ
MAX_SPREAD_TICKS = 6  # modelled state space {1,...,6}
MAX_DIAG_TICKS = 10  # exclude from figures above this


def compute_spreads(df: pd.DataFrame) -> pd.DataFrame:
    """Add spread columns (dollars and ticks) to a quote DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain bid_price and ask_price columns.

    Returns
    -------
    pd.DataFrame
        Original columns plus spread_dollar and spread_tick.
    """
    df = df.copy()
    df["spread_dollar"] = (df["ask_price"] - df["bid_price"]).round(4)
    df["spread_tick"] = (df["spread_dollar"] / TICK).round().astype(int)
    # Exclude crossed / zero-width quotes
    valid = (df["spread_dollar"] > 0) & (df["bid_price"] > 0) & (df["ask_price"] > 0)
    df = df[valid].copy()
    return df


def filter_modelled_states(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows whose spread is in the modelled state space {1,...,6}.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain spread_tick column.

    Returns
    -------
    pd.DataFrame
        Filtered copy. Excluded rows are documented via the return size.
    """
    mask = (df["spread_tick"] >= 1) & (df["spread_tick"] <= MAX_SPREAD_TICKS)
    excluded = (~mask).sum()
    if excluded > 0:
        import logging
        logging.getLogger(__name__).info(
            "Filtered %d quote events outside modelled state space {1,...,6} ticks.",
            excluded,
        )
    return df[mask].copy()


def resample_1s_spread(df: pd.DataFrame) -> pd.Series:
    """Forward-fill quote spread onto a 1-second grid.

    Used for diagnostic visualization only; not used for CTMC estimation.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain timestamp and spread_tick columns.

    Returns
    -------
    pd.Series
        1-second resampled spread_tick series.
    """
    ts_series = df.set_index("timestamp")["spread_tick"]
    # Build 1-second grid
    start = ts_series.index[0].floor("s")
    end = ts_series.index[-1].ceil("s")
    grid = pd.date_range(start, end, freq="1s", tz=ts_series.index.tz)
    resampled = ts_series.reindex(grid, method="ffill")
    # Exclude spreads above diagnostic threshold
    resampled[resampled > MAX_DIAG_TICKS] = np.nan
    return resampled


def build_quote_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Build a piecewise-constant quote timeline with persistence intervals.

    Each row represents a constant-quote interval [t_start, t_end).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain timestamp, bid_price, ask_price, bid_size, ask_size,
        spread_tick, and optionally buy_volume / sell_volume columns.

    Returns
    -------
    pd.DataFrame
        Columns: t_start, t_end, duration_s, bid_price, ask_price,
                 bid_size, ask_size, spread_tick,
                 buy_volume (if available), sell_volume (if available).
    """
    if df.empty:
        return pd.DataFrame(
            columns=["t_start", "t_end", "duration_s",
                     "bid_price", "ask_price", "bid_size", "ask_size",
                     "spread_tick"]
        )

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Normalise timestamps to tz-aware (America/New_York) pandas Series
    ts_series = pd.to_datetime(df["timestamp"])
    if ts_series.dt.tz is None:
        ts_series = ts_series.dt.tz_localize("America/New_York")
    else:
        ts_series = ts_series.dt.tz_convert("America/New_York")

    session_end = pd.Timestamp("2023-10-23 16:15:00", tz="America/New_York")
    # Build t_end: next event start, or session_end for the last row
    t_ends = ts_series.shift(-1).fillna(session_end)

    # Compute durations in pure Python via vectorised Timedelta arithmetic
    duration_s = (t_ends - ts_series).dt.total_seconds()

    timeline = df.copy()
    timeline["t_start"] = ts_series.values
    timeline["t_end"] = t_ends.values
    timeline["duration_s"] = duration_s.values

    # Drop zero or negative durations (simultaneous updates)
    timeline = timeline[timeline["duration_s"] > 0].copy()
    return timeline.reset_index(drop=True)


def align_quote_timelines(
    timelines: Dict[int, pd.DataFrame],
) -> pd.DataFrame:
    """Align quote timelines for both options on the same event grid.

    The joint process D=(D^1,D^2) jumps whenever either option's spread
    changes.  This function merges the two timelines and carries both
    spread states between jumps.

    Parameters
    ----------
    timelines : dict
        {1: timeline_df1, 2: timeline_df2}

    Returns
    -------
    joint_df : pd.DataFrame
        Rows at each joint spread-jump time with columns:
        t_start, t_end, duration_s,
        spread_tick_1, spread_tick_2,
        bid_size_1, ask_size_1, buy_volume_1, sell_volume_1,
        bid_size_2, ask_size_2, buy_volume_2, sell_volume_2.
    """
    has_volumes = "buy_volume" in timelines[1].columns

    # Collect all unique event times
    events1 = timelines[1]["t_start"]
    events2 = timelines[2]["t_start"]
    all_events = pd.concat([events1, events2]).drop_duplicates().sort_values()

    # Build piecewise-constant state at each moment
    def _state_at(tl: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
        idx = tl[tl["t_start"] <= t].index
        if len(idx) == 0:
            return tl.iloc[0]
        return tl.iloc[idx[-1]]

    rows = []
    for i in range(len(all_events) - 1):
        t_s = all_events.iloc[i]
        t_e = all_events.iloc[i + 1]
        dur_s = (t_e - t_s).total_seconds()
        if dur_s <= 0:
            continue

        r1 = _state_at(timelines[1], t_s)
        r2 = _state_at(timelines[2], t_s)

        row = {
            "t_start": t_s,
            "t_end": t_e,
            "duration_s": dur_s,
            "spread_tick_1": int(r1["spread_tick"]),
            "spread_tick_2": int(r2["spread_tick"]),
            "bid_size_1": float(r1.get("bid_size", 1.0)),
            "ask_size_1": float(r1.get("ask_size", 1.0)),
            "bid_size_2": float(r2.get("bid_size", 1.0)),
            "ask_size_2": float(r2.get("ask_size", 1.0)),
        }
        if has_volumes:
            row["buy_volume_1"] = float(r1.get("buy_volume", 0.0))
            row["sell_volume_1"] = float(r1.get("sell_volume", 0.0))
            row["buy_volume_2"] = float(r2.get("buy_volume", 0.0))
            row["sell_volume_2"] = float(r2.get("sell_volume", 0.0))
        rows.append(row)

    joint_df = pd.DataFrame(rows).reset_index(drop=True)
    # Restrict to modelled joint states
    mask = (
        (joint_df["spread_tick_1"] >= 1) & (joint_df["spread_tick_1"] <= MAX_SPREAD_TICKS)
        & (joint_df["spread_tick_2"] >= 1) & (joint_df["spread_tick_2"] <= MAX_SPREAD_TICKS)
    )
    excluded = (~mask).sum()
    if excluded > 0:
        import logging
        logging.getLogger(__name__).info(
            "Excluded %d joint-timeline intervals outside modelled state space.",
            excluded,
        )
    return joint_df[mask].copy().reset_index(drop=True)
