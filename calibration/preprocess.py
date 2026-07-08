"""Cleaning, binning, and trade-time series construction.

Produces the two datasets everything downstream consumes:
  bins   -- clock-time bins for the impact regression (Sec 4.3)
  trades -- cleaned trade-time series for the propagator (Sec 4.4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CalibConfig


def clean_trades(raw: pd.DataFrame) -> pd.DataFrame:
    """Basic hygiene: positive price/qty, time-sorted, dedup timestamps kept
    (aggTrades already aggregate same-price fills)."""
    df = raw[(raw["price"] > 0) & (raw["qty"] > 0)].sort_values("ts")
    return df.reset_index(drop=True)


def make_bins(trades: pd.DataFrame, cfg: CalibConfig) -> pd.DataFrame:
    """Aggregate trades into clock-time bins per day.

    Bin-level fields (paper notation):
        Q      : signed volume imbalance  sum(sign * qty)
        V      : total volume             sum(qty)
        rho    : participation proxy      |Q| / V
        dp     : price change over bin    log(p_last) - log(p_first)
        sigma_bin : per-day realized vol at bin scale (normalizer sigma_Delta)
    """
    df = trades.copy()
    df["bin"] = df["ts"] // (cfg.bin_seconds * 1000)

    g = df.groupby(["date", "bin"])
    bins = pd.DataFrame({
        "Q": g.apply(lambda x: float((x["sign"] * x["qty"]).sum()),
                     include_groups=False),
        "V": g["qty"].sum(),
        "n_trades": g.size(),
        "p_first": g["price"].first(),
        "p_last": g["price"].last(),
    }).reset_index()

    bins["dp"] = np.log(bins["p_last"]) - np.log(bins["p_first"])
    bins["rho"] = bins["Q"].abs() / bins["V"]

    # per-day vol at the bin scale, used to normalize dp in the fit
    sig = (bins.groupby("date")["dp"]
               .apply(lambda s: float(np.sqrt(np.mean(s**2))))
               .rename("sigma_bin"))
    bins = bins.merge(sig, on="date")

    # filters: enough trades, non-degenerate imbalance
    keep = ((bins["n_trades"] >= cfg.min_trades_per_bin)
            & (bins["rho"] >= cfg.min_participation))
    out = bins[keep].reset_index(drop=True)
    print(f"[preprocess] {len(out):,} usable bins "
          f"({(~keep).mean():.1%} dropped)")
    return out


def trade_time_series(trades: pd.DataFrame) -> pd.DataFrame:
    """Per-day trade-time series (sign eps_t, log-price p_t) for the
    propagator estimation. Index within day = event time."""
    df = trades.copy()
    df["logp"] = np.log(df["price"])
    df["k"] = df.groupby("date").cumcount()
    return df[["date", "k", "sign", "logp"]]
