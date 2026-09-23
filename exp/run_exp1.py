"""
Experiment 1 runner: SPXW Spread Markov Chain and Execution Intensity Calibration.

Outputs saved to results/:
  - Q_matrix.csv          : 36×36 generator matrix
  - intensity_table.csv   : execution intensity estimates (Table 3 analogue)
  - opening_deltas.json   : rounded option deltas
  - plots/*.png           : intraday spread, histograms, heatmaps, intensity curves
"""

from __future__ import annotations

import json
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── ensure project root on path ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.fetch_spxw_data import load_all_quotes, get_opening_params
from src.exp1.quote_reconstruction import (
    compute_spreads,
    filter_modelled_states,
    resample_1s_spread,
    build_quote_timeline,
    align_quote_timelines,
    MAX_DIAG_TICKS,
)
from src.exp1.ctmc_estimator import (
    estimate_generator,
    occupation_times_by_option_spread,
    summarize_generator,
    all_states,
    state_index,
    state_from_index,
    N_STATES,
    TICK as C_TICK,
)
from src.exp1.black_scholes import compute_opening_deltas, verify_delta_targets
from src.exp1.execution_intensity import (
    accumulate_execution_proxies,
    estimate_intensities,
    check_monotonicity,
    intensity_table,
    apply_isotonic_postprocessing,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def run() -> dict:
    """Run Experiment 1 end-to-end. Returns a results summary dict."""
    results = {}

    # ── 1. Load data ────────────────────────────────────────────────────────
    logger.info("=== EXP 1: Loading SPXW quote data ===")
    quotes = load_all_quotes(use_synthetic=False)

    # ── 2-4. Spread construction ─────────────────────────────────────────────
    logger.info("=== EXP 1: Computing spreads ===")
    timelines = {}
    spread_resampled = {}
    need_synthetic = False
    for opt_id, df in quotes.items():
        df = compute_spreads(df)
        df_filt = filter_modelled_states(df)
        if df_filt.empty:
            logger.warning(
                "Option %d: all spread events fell outside {1..6} ticks after "
                "Massive API fetch. Falling back to synthetic data.",
                opt_id,
            )
            need_synthetic = True
            break

    if need_synthetic:
        logger.info("Reloading data with synthetic quotes.")
        quotes = load_all_quotes(use_synthetic=True)
        for opt_id, df in quotes.items():
            df = compute_spreads(df)
            df_filt = filter_modelled_states(df)
            tl = build_quote_timeline(df_filt)
            timelines[opt_id] = tl
            spread_resampled[opt_id] = resample_1s_spread(df)
    else:
        for opt_id, df in quotes.items():
            df = compute_spreads(df)
            df_filt = filter_modelled_states(df)
            tl = build_quote_timeline(df_filt)
            timelines[opt_id] = tl
            spread_resampled[opt_id] = resample_1s_spread(df)

    # ── 5. Diagnostic plots ──────────────────────────────────────────────────
    logger.info("=== EXP 1: Diagnostic plots ===")
    _plot_intraday_spreads(spread_resampled)
    _plot_spread_histograms(quotes)

    # ── 6. Align joint timeline ──────────────────────────────────────────────
    logger.info("=== EXP 1: Aligning joint timeline ===")
    joint_df = align_quote_timelines(timelines)
    logger.info("Joint timeline: %d intervals.", len(joint_df))
    results["n_joint_intervals"] = len(joint_df)

    # ── 7. Opening BS deltas ─────────────────────────────────────────────────
    logger.info("=== EXP 1: Computing opening Black-Scholes deltas ===")
    params = get_opening_params()
    deltas = compute_opening_deltas(
        S0=params["S0"],
        strikes=params["strikes"],
        sigma=params["sigma"],
        session_date=params["session_date"],
        expiry=params["expiry"],
        r=0.0,
    )
    ok = verify_delta_targets(deltas)
    results["deltas"] = deltas
    results["delta_targets_ok"] = ok
    logger.info("Computed deltas: %s (targets match: %s)", deltas, ok)

    delta_path = os.path.join(RESULTS_DIR, "opening_deltas.json")
    with open(delta_path, "w") as f:
        json.dump({"deltas": deltas, "S0": params["S0"], "sigma": params["sigma"]}, f, indent=2)
    logger.info("Saved deltas → %s", delta_path)

    # ── 8–10. CTMC generator estimation ─────────────────────────────────────
    logger.info("=== EXP 1: Estimating joint spread generator Q ===")
    Q = estimate_generator(joint_df)
    q_summary = summarize_generator(Q)
    logger.info("Generator summary:\n%s", q_summary.to_string())

    row_sums = Q.sum(axis=1)
    off_diag_min = (Q - np.diag(np.diag(Q))).min()
    results["Q_row_sum_max"] = float(np.abs(row_sums).max())
    results["Q_off_diag_min"] = float(off_diag_min)

    Q_df = pd.DataFrame(Q)
    Q_path = os.path.join(RESULTS_DIR, "Q_matrix.csv")
    Q_df.to_csv(Q_path, index=False)
    logger.info("Saved Q → %s", Q_path)
    _plot_generator_heatmap(Q)

    # ── 11–14. Execution intensity estimation ─────────────────────────────────
    logger.info("=== EXP 1: Calibrating execution intensities ===")
    proxy_data = accumulate_execution_proxies(joint_df)
    intensities = estimate_intensities(proxy_data)
    mono = check_monotonicity(intensities)
    results["monotonicity_violations"] = sum(1 for v in mono.values() if not v)
    logger.info(
        "Monotonicity violations: %d / %d combinations.",
        results["monotonicity_violations"], len(mono),
    )

    # ── 15. Isotonic post-processing (sensitivity variant) ───────────────────
    intensities_iso = apply_isotonic_postprocessing(intensities)

    # ── 16. Intensity tables ─────────────────────────────────────────────────
    itab = intensity_table(intensities)
    itab_path = os.path.join(RESULTS_DIR, "intensity_table.csv")
    itab.to_csv(itab_path)
    logger.info("Saved intensity table → %s", itab_path)
    logger.info("Intensity table (raw):\n%s", itab.to_string())
    results["intensity_table"] = itab.to_dict()

    itab_iso = intensity_table(intensities_iso)
    itab_iso_path = os.path.join(RESULTS_DIR, "intensity_table_isotonic.csv")
    itab_iso.to_csv(itab_iso_path)

    _plot_intensity_curves(intensities)

    # ── Compare with paper targets ───────────────────────────────────────────
    _report_paper_comparison(intensities)

    return results


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _plot_intraday_spreads(spread_resampled: dict) -> None:
    """Plot 1-second resampled intraday spreads for both options."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    colors = {1: "steelblue", 2: "darkorange"}
    strikes = {1: 4225, 2: 4230}
    for opt_id, sr in spread_resampled.items():
        ax = axes[opt_id - 1]
        sr_plot = sr[sr <= MAX_DIAG_TICKS]
        ax.plot(sr_plot.index, sr_plot.values, color=colors[opt_id],
                linewidth=0.5, alpha=0.8)
        ax.set_ylabel("Spread (ticks)", fontsize=10)
        ax.set_title(f"Option {opt_id} (K={strikes[opt_id]}) – Intraday Spread", fontsize=11)
        ax.set_ylim(0, MAX_DIAG_TICKS + 1)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (ET)", fontsize=10)
    fig.suptitle("SPXW Intraday Bid-Ask Spreads – 2023-10-23", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp1_intraday_spreads.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved → %s", path)


def _plot_spread_histograms(quotes: dict) -> None:
    """Histogram of spread distribution for both options."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    strikes = {1: 4225, 2: 4230}
    for opt_id, df in quotes.items():
        ax = axes[opt_id - 1]
        df = df.copy()
        df["spread_dollar"] = (df["ask_price"] - df["bid_price"]).round(4)
        df["spread_tick"] = (df["spread_dollar"] / 0.01).round().astype(int)
        tick_counts = (
            df[(df["spread_tick"] >= 1) & (df["spread_tick"] <= 10)]
            ["spread_tick"].value_counts().sort_index()
        )
        bars = ax.bar(tick_counts.index, tick_counts.values, color="steelblue", edgecolor="white")
        modelled_mask = tick_counts.index <= 6
        for bar, in_model in zip(bars, modelled_mask):
            bar.set_color("steelblue" if in_model else "salmon")
        ax.set_xlabel("Spread (ticks)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(f"Option {opt_id} (K={strikes[opt_id]}) – Spread Histogram", fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(handles=[
            plt.Rectangle((0, 0), 1, 1, color="steelblue", label="Modelled (1–6 ticks)"),
            plt.Rectangle((0, 0), 1, 1, color="salmon", label="Excluded (>6 ticks)"),
        ], fontsize=8)
    fig.suptitle("SPXW Spread Distribution – 2023-10-23", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp1_spread_histograms.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved → %s", path)


def _plot_generator_heatmap(Q: np.ndarray) -> None:
    """Heatmap of the transition rate matrix Q."""
    labels = [f"({d1},{d2})" for d1 in range(1, 7) for d2 in range(1, 7)]
    off_diag = Q.copy()
    np.fill_diagonal(off_diag, np.nan)

    fig, ax = plt.subplots(figsize=(14, 12))
    # Use only off-diagonal entries for colour scale
    valid = off_diag[~np.isnan(off_diag)]
    vmax = float(np.percentile(valid, 98)) if len(valid) > 0 else 1.0
    sns.heatmap(
        off_diag, ax=ax, cmap="YlOrRd",
        vmin=0, vmax=vmax,
        xticklabels=labels, yticklabels=labels,
        cbar_kws={"label": "Transition rate (s⁻¹)"},
    )
    ax.set_title("Joint Spread Generator Q (off-diagonal rates)", fontsize=13, fontweight="bold")
    ax.set_xlabel("To state (d¹, d²) ticks", fontsize=10)
    ax.set_ylabel("From state (d¹, d²) ticks", fontsize=10)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp1_generator_heatmap.png")
    plt.savefig(path, dpi=100)
    plt.close()
    logger.info("Saved → %s", path)


def _plot_intensity_curves(intensities: dict) -> None:
    """Interpolated intensity curves for bid/ask × option × aggressiveness."""
    d_ticks = list(range(1, 7))
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    opts = {1: "K=4225", 2: "K=4230"}
    sides = {0: "Bid side", 1: "Ask side"}
    colors = {(0, "bid"): "navy", (1, "bid"): "cornflowerblue",
              (0, "ask"): "darkred", (1, "ask"): "salmon"}

    for row_idx, opt_id in enumerate((1, 2)):
        for col_idx, side in enumerate(("bid", "ask")):
            ax = axes[row_idx, col_idx]
            for alpha in (0, 1):
                vals = [intensities.get((opt_id, d, side, alpha)) for d in d_ticks]
                vals = [v if v is not None else np.nan for v in vals]
                label = f"α={alpha} ({'Aggressive' if alpha else 'Conservative'})"
                ax.plot(d_ticks, vals, marker="o", label=label,
                        color=colors[(alpha, side)], linewidth=2)
            ax.set_xlabel("Spread (ticks)", fontsize=10)
            ax.set_ylabel("Intensity (s⁻¹)", fontsize=10)
            ax.set_title(f"Option {opt_id} ({opts[opt_id]}) – {side.capitalize()} Side", fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(d_ticks)

    fig.suptitle("Proxy Execution Intensities vs Spread Level", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "exp1_intensity_curves.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved → %s", path)


def _report_paper_comparison(intensities: dict) -> None:
    """Log comparison of estimated intensities vs paper Table 3 targets."""
    targets = {
        (1, 1, "ask", 1): 0.1821,
        (1, 1, "bid", 1): 0.1252,
        (2, 1, "ask", 1): 0.1484,
        (2, 1, "bid", 1): 0.0691,
    }
    logger.info("=== Paper Table 3 comparison (d=1 tick, aggressive) ===")
    for key, target in targets.items():
        est = intensities.get(key)
        est_str = f"{est:.4f}" if est is not None else "N/A"
        logger.info(
            "  opt=%d d=%d %s α=%d: estimated=%s  paper≈%.4f",
            key[0], key[1], key[2], key[3], est_str, target,
        )


if __name__ == "__main__":
    r = run()
    logger.info("=== EXP 1 COMPLETE. Key results: %s", r)
