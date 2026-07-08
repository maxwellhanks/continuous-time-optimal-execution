"""Sec 4.2 -- realized volatility and the signature plot.

sigma-hat feeds the simulator; the signature plot justifies the sampling
scale (flat region => microstructure noise negligible).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import CalibConfig


def realized_vol(trades: pd.DataFrame, scale_s: int) -> float:
    """Annualization-free: returns per-SECOND vol so the simulator can use
    any horizon T in seconds. RV computed per day then averaged."""
    daily = []
    for _, day in trades.groupby("date"):
        p = _sample_logprice(day, scale_s)
        r = np.diff(p)
        if len(r) < 10:
            continue
        # sum of squared returns over the day / seconds in the sample
        span_s = (day["ts"].iloc[-1] - day["ts"].iloc[0]) / 1000.0
        daily.append(np.sqrt(np.sum(r**2) / span_s))
    return float(np.mean(daily))


def signature_plot(trades: pd.DataFrame, cfg: CalibConfig) -> pd.DataFrame:
    """Realized vol vs sampling scale; saves Figure: signature.png."""
    rows = [{"scale_s": s, "sigma": realized_vol(trades, s)}
            for s in cfg.signature_scales_s]
    tab = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tab["scale_s"], tab["sigma"], "o-")
    ax.axvline(cfg.vol_scale_s, ls="--", c="gray",
               label=f"chosen scale = {cfg.vol_scale_s}s")
    ax.set(xscale="log", xlabel="sampling interval (s)",
           ylabel=r"realized vol (per $\sqrt{s}$)",
           title="Volatility signature plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "signature.png", dpi=200)
    plt.close(fig)
    return tab


def _sample_logprice(day: pd.DataFrame, scale_s: int) -> np.ndarray:
    """Last trade price in each scale_s grid cell (previous-tick sampling)."""
    grid = day["ts"] // (scale_s * 1000)
    return np.log(day.groupby(grid)["price"].last().to_numpy())
