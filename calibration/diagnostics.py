"""Sec 4.5 -- residual diagnostics and day-by-day stability.

Persistent residual autocorrelation is a FINDING, not a failure: it is the
empirical motivation for the transient-impact (propagator) extension.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.diagnostic import acorr_ljungbox

from .config import CalibConfig
from .impact import ImpactFit


def residual_diagnostics(fit: ImpactFit, cfg: CalibConfig,
                         n_lags: int = 20) -> pd.DataFrame:
    """Residual ACF (within-day, averaged across days) + Ljung-Box table.
    Saves Figure: residual_acf.png. Returns the Ljung-Box table."""
    acfs = []
    for _, day in fit.residuals.groupby("date"):
        r = day.sort_values("bin")["resid"].to_numpy()
        if len(r) > 2 * n_lags:
            acfs.append(_acf(r, n_lags))
    acf_mean = np.mean(acfs, axis=0)
    n_eff = int(np.mean([len(d) for _, d in fit.residuals.groupby("date")]))

    lb = acorr_ljungbox(
        fit.residuals.sort_values(["date", "bin"])["resid"].to_numpy(),
        lags=[5, 10, 20], return_df=True,
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, n_lags + 1), acf_mean[1:], width=0.6)
    band = 1.96 / np.sqrt(n_eff)
    ax.axhline(band, ls="--", c="gray")
    ax.axhline(-band, ls="--", c="gray")
    ax.set(xlabel="lag (bins)", ylabel="ACF",
           title="Impact-fit residual autocorrelation (day-avg)")
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "residual_acf.png", dpi=200)
    plt.close(fig)

    print("[diagnostics] Ljung-Box:\n", lb)
    return lb


def stability_plot(fit: ImpactFit, cfg: CalibConfig) -> None:
    """Figure: per-day (Y, beta) estimates -- parameter stability check."""
    days = fit.per_day["date"].str[-2:]  # day-of-month from YYYY-MM-DD
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True)
    for ax, col, ref in ((axes[0], "beta", 0.5), (axes[1], "Y", None)):
        ax.plot(days, fit.per_day[col], "o-")
        if ref is not None:
            ax.axhline(ref, ls="--", c="gray", label=f"{col}={ref}")
            ax.legend()
        ax.set(title=f"Daily {col}", xlabel="day of month")
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "daily_stability.png", dpi=200)
    plt.close(fig)


def _acf(x: np.ndarray, n_lags: int) -> np.ndarray:
    x = x - x.mean()
    denom = np.dot(x, x)
    return np.array([1.0] + [np.dot(x[:-l], x[l:]) / denom
                             for l in range(1, n_lags + 1)])
