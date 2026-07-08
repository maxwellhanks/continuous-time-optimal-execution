"""Sec 4.3 -- temporary impact vs participation rate.

Model fit (paper eq.):   dp_i = sgn(Q_i) * Y * sigma_bin * rho_i^beta + eta_i

Estimation is on the SIGNED response r_i = sgn(Q_i) * dp_i / sigma_bin via
nonlinear least squares. Fitting log|dp| instead would bias beta toward zero
whenever the impact signal is below the bin-scale volatility (the noise floor
of |dp| is flat in rho); with the signed response the noise averages out.

Mapping into the control model:  delta = 1 + beta,  kappa from the prefactor.
CIs by DAY-LEVEL bootstrap (bins within a day are dependent).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from .config import CalibConfig


@dataclass
class ImpactFit:
    Y: float
    beta: float
    delta: float                 # = 1 + beta
    ci_Y: tuple
    ci_beta: tuple
    ci_delta: tuple
    residuals: pd.DataFrame      # date, bin, resid (for diagnostics)
    per_day: pd.DataFrame        # day-by-day (Y, beta) stability table


def fit_impact(bins: pd.DataFrame, cfg: CalibConfig) -> ImpactFit:
    Y, beta, resid_s = _ols(bins)
    resid = (bins.loc[resid_s.index, ["date", "bin"]]
                 .assign(resid=resid_s.to_numpy()))

    # ---- day-level bootstrap ----
    rng = np.random.default_rng(cfg.seed)
    days = bins["date"].unique()
    boot = []
    for _ in range(cfg.n_bootstrap):
        sample_days = rng.choice(days, size=len(days), replace=True)
        bs = pd.concat([bins[bins["date"] == d] for d in sample_days])
        try:
            y_b, b_b, _ = _ols(bs)
            boot.append((y_b, b_b))
        except (np.linalg.LinAlgError, RuntimeError):
            continue
    boot = np.array(boot)
    lo, hi = (1 - cfg.ci_level) / 2, 1 - (1 - cfg.ci_level) / 2
    ci = lambda col: tuple(float(q) for q in np.quantile(boot[:, col], [lo, hi]))

    per_day = (bins.groupby("date")
                   .apply(lambda d: pd.Series(dict(zip(["Y", "beta"], _ols(d)[:2]))),
                          include_groups=False)
                   .reset_index())

    fit = ImpactFit(
        Y=Y, beta=beta, delta=1 + beta,
        ci_Y=ci(0), ci_beta=ci(1),
        ci_delta=tuple(1 + np.array(ci(1))),
        residuals=resid, per_day=per_day,
    )
    print(f"[impact] Y={Y:.3f} {fit.ci_Y}, beta={beta:.3f} {fit.ci_beta} "
          f"=> delta={fit.delta:.3f}")
    return fit


def _ols(bins: pd.DataFrame):
    """Nonlinear LS of the signed response on participation.

        r_i = sgn(Q_i) * dp_i / sigma_bin  ~  Y * rho_i^beta

    Returns (Y, beta, resid) where resid is a Series indexed like the input
    (so callers can join back onto date/bin; per-day groups need not carry
    those columns).
    """
    d = bins[(bins["sigma_bin"] > 0) & (bins["rho"] > 0)]
    x = d["rho"].to_numpy()
    r = (np.sign(d["Q"]) * d["dp"] / d["sigma_bin"]).to_numpy()

    (Y, beta), _ = curve_fit(
        lambda x_, Y_, b_: Y_ * x_ ** b_,
        x, r, p0=[0.5, 0.5],
        bounds=([1e-8, 0.05], [np.inf, 2.0]),
        maxfev=10_000,
    )
    resid = pd.Series(r - Y * x ** beta, index=d.index)
    return float(Y), float(beta), resid


def map_to_model(fit: ImpactFit, sigma_per_sqrt_s: float,
                 adv_per_s: float, bin_seconds: int) -> dict:
    """Convert (Y, beta) into simulator parameters (kappa, delta).

    Cost-rate model: c(v) = kappa * |v|^delta, v in shares/second.
    Marginal displacement h(v) = Y * sigma_dt * (v/adv)^beta per bin of
    length dt  =>  cost rate v*h(v)/dt. Matching prefactors:

        kappa = Y * sigma_per_sqrt_s * sqrt(bin_seconds)
                  / (bin_seconds * adv_per_s**beta)

    Document this unit conversion explicitly in the paper (Sec 4.5) --
    it is where calibrations silently go wrong.
    """
    sigma_bin = sigma_per_sqrt_s * np.sqrt(bin_seconds)
    kappa = fit.Y * sigma_bin / (bin_seconds * adv_per_s ** fit.beta)
    return {"kappa": float(kappa), "delta": float(fit.delta),
            "sigma": float(sigma_per_sqrt_s)}


def plot_impact_curve(bins: pd.DataFrame, fit: ImpactFit,
                      cfg: CalibConfig) -> None:
    """Figure: empirical impact curve vs fitted power law (log-log),
    with the square-root-law reference slope 1/2."""
    d = bins[(bins["sigma_bin"] > 0) & (bins["rho"] > 0)]
    x = d["rho"].to_numpy()
    y = (np.sign(d["Q"]) * d["dp"] / d["sigma_bin"]).to_numpy()

    # quantile-binned means of the SIGNED response (matches the estimator);
    # individual bins are noise-dominated, so only the means are meaningful
    q = pd.qcut(np.log(x), 12, duplicates="drop")
    prof = pd.DataFrame({"x": x, "y": y}).groupby(q, observed=True).mean()
    pos = prof["y"] > 0  # log axis: negative means (pure noise) not drawable

    xs = np.geomspace(x.min(), x.max(), 100)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(prof["x"][pos], prof["y"][pos], "o", color="C0",
            label="quantile-bin means")
    ax.plot(xs, fit.Y * xs**fit.beta, "-", color="C1",
            label=rf"fit: $\beta$={fit.beta:.2f}")
    ax.plot(xs, fit.Y * xs**0.5, "--", color="C2", alpha=0.7,
            label=r"$\beta=1/2$ reference")
    ax.set(xscale="log", yscale="log",
           xlabel=r"participation rate $\rho$",
           ylabel=r"$\mathrm{sgn}(Q)\,\Delta p / \sigma_\Delta$",
           title="Temporary impact vs participation (signed response)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "impact_curve.png", dpi=200)
    plt.close(fig)
