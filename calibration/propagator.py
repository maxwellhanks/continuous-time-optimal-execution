"""Sec 4.4 -- response function, sign autocorrelation, decay kernel.

Empirical objects (trade time, per day then averaged):
    R(l) = E[ eps_t * (p_{t+l} - p_t) ]     response function
    C(l) = E[ eps_t * eps_{t+l} ]           sign autocorrelation

Propagator model p_t = sum_{s<t} G(t-s) eps_s + noise links them via
    R(l) = sum_{0<s<=l} G(s) C(l-s) + sum_{s>0} [G(s+l) - G(s)] C(s),
solved as a truncated linear system for G(1..L) (Bouchaud et al. 2004).
Then fit G(l) ~ g0 * l^{-zeta}.

NOTE: this is the fragile half of Sec 4 with only 5-10 days. If the
inversion is unstable, ship R(l) and C(l) only and move G to further work.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import CalibConfig


@dataclass
class PropagatorFit:
    lags: np.ndarray
    R: np.ndarray
    C: np.ndarray
    G: np.ndarray
    zeta: float          # decay exponent of G
    alpha: float         # decay exponent of C (long-memory check)


def estimate_propagator(tt: pd.DataFrame, cfg: CalibConfig) -> PropagatorFit:
    L = cfg.max_lag_trades
    R = np.zeros(L + 1)
    C = np.zeros(L + 1)
    n_days = 0

    for _, day in tt.groupby("date"):
        eps = day["sign"].to_numpy(dtype=float)
        p = day["logp"].to_numpy()
        if len(eps) <= L + 1:
            continue
        R += _response(eps, p, L)
        C += _sign_acf(eps, L)
        n_days += 1
    R /= n_days
    C /= n_days
    C[0] = 1.0

    G = _invert_kernel(R, C, L)
    zeta = _powerlaw_exponent(G, cfg.kernel_fit_range)
    alpha = _powerlaw_exponent(C, cfg.kernel_fit_range)

    print(f"[propagator] zeta={zeta:.3f}, alpha={alpha:.3f} "
          f"(diffusivity check: zeta ~ (1-alpha)/2 = {(1-alpha)/2:.3f})")
    return PropagatorFit(np.arange(L + 1), R, C, G, zeta, alpha)


def _response(eps: np.ndarray, p: np.ndarray, L: int) -> np.ndarray:
    n = len(eps)
    out = np.zeros(L + 1)
    for l in range(1, L + 1):
        out[l] = np.mean(eps[: n - l] * (p[l:] - p[: n - l]))
    return out


def _sign_acf(eps: np.ndarray, L: int) -> np.ndarray:
    n = len(eps)
    out = np.zeros(L + 1)
    out[0] = 1.0
    for l in range(1, L + 1):
        out[l] = np.mean(eps[: n - l] * eps[l:])
    return out


def _invert_kernel(R: np.ndarray, C: np.ndarray, L: int) -> np.ndarray:
    """Truncated linear system M @ G = R for G(1..L).

    Truncation: drop the boundary sum over s > L (standard; induces edge
    bias at the largest lags -- fit zeta well inside [1, L]).
    """
    M = np.zeros((L, L))
    for l in range(1, L + 1):
        for s in range(1, L + 1):
            if s <= l:
                M[l - 1, s - 1] += C[l - s]
            if s + l <= L:
                M[l - 1, s + l - 1] += C[s]
            M[l - 1, s - 1] -= C[s] if s <= L else 0.0
    # mild ridge for conditioning with short samples
    G, *_ = np.linalg.lstsq(M + 1e-6 * np.eye(L), R[1:], rcond=None)
    return np.concatenate([[np.nan], G])


def _powerlaw_exponent(y: np.ndarray, fit_range: tuple) -> float:
    lo, hi = fit_range
    l = np.arange(lo, hi)
    v = y[lo:hi]
    m = v > 0
    slope = np.polyfit(np.log(l[m]), np.log(v[m]), 1)[0]
    return float(-slope)


def plot_propagator(fit: PropagatorFit, cfg: CalibConfig) -> None:
    """Figure: R(l) and G(l) log-log with power-law fits."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    lo, hi = cfg.kernel_fit_range
    l = fit.lags[1:]

    axes[0].loglog(l, np.abs(fit.R[1:]), ".", ms=3, label=r"$R(\ell)$")
    axes[0].set(xlabel=r"lag $\ell$ (trades)", title="Response function")
    axes[0].legend()

    g = fit.G[1:]
    axes[1].loglog(l, np.abs(g), ".", ms=3, label=r"$G(\ell)$")
    ref = np.abs(g[lo]) * (l / lo) ** (-fit.zeta)
    axes[1].loglog(l, ref, "--", label=rf"$\ell^{{-{fit.zeta:.2f}}}$ fit")
    axes[1].set(xlabel=r"lag $\ell$ (trades)", title="Decay kernel")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(cfg.fig_dir / "propagator.png", dpi=200)
    plt.close(fig)
