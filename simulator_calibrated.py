"""Calibrated execution simulator (closes paper Sec 4; feeds Sec 5+).

Consumes outputs/tables/calibrated_params.json produced by run_calibration.py
and compares, at the CALIBRATED (kappa, delta, sigma):

    1. TWAP                        -- industry baseline
    2. Almgren-Chriss / LQ schedule -- closed form, quadratic-cost benchmark
    3. Grid dynamic programming     -- numerical optimum under |v|^delta cost

Outputs:
    outputs/figures/calibrated_comparison.png
    outputs/tables/calibrated_costs.csv / .tex

Usage:
    python simulator_calibrated.py

Units note. Prices are LOG-prices, so sigma is per sqrt(second) in log-return
units and all costs below are in fractional (relative) terms: cost 1e-4 = 1bp
of the notional traded. kappa converts (shares/s)^delta into a per-second
relative cost rate; see impact.map_to_model for the derivation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PARAMS = ROOT / "outputs" / "tables" / "calibrated_params.json"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"


@dataclass
class Scenario:
    """Execution scenario, sized in participation terms so it is meaningful
    for any instrument. lam is a PREFERENCE, not a calibrated quantity:
    sweep it or justify a choice in the paper (Sec 5)."""
    horizon_s: float = 4 * 3600.0     # T: 4 hours
    participation: float = 0.05       # avg rate = 5% of market volume
    lam: float = 5e-7                 # risk aversion (units: 1/(shares^2 s) in cost terms)
    alpha: float = 10.0               # terminal penalty coefficient
    n_t: int = 400                    # time grid
    n_x: int = 300                    # inventory grid (DP)
    n_v: int = 400                    # control grid (DP)


def load_params() -> dict:
    p = json.loads(PARAMS.read_text())
    print(f"[simulator] calibrated params: {p}")
    return p


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------

def twap_schedule(q: float, T: float, t: np.ndarray) -> np.ndarray:
    return q * (1 - t / T)


def ac_schedule(q: float, T: float, kappa2: float, lam: float,
                sigma: float, t: np.ndarray) -> np.ndarray:
    """Closed-form LQ/AC schedule with EFFECTIVE quadratic kappa2.

    The calibrated cost is kappa*|v|^delta with delta != 2, so the LQ
    benchmark needs an effective quadratic coefficient. We match the cost
    RATE at the TWAP reference rate v_ref = q/T:

        kappa2 * v_ref^2 = kappa * v_ref^delta
        => kappa2 = kappa * v_ref^(delta - 2)

    This is the fair 'closed-form extrapolation' a practitioner would use;
    its suboptimality vs grid DP is the Sec 4->5 punchline figure.
    """
    gamma = np.sqrt(lam * sigma**2 / kappa2)
    return q * np.sinh(gamma * (T - t)) / np.sinh(gamma * T)


# --------------------------------------------------------------------------
# Grid dynamic programming under kappa |v|^delta (deterministic 1D state)
# --------------------------------------------------------------------------

def grid_dp(q: float, T: float, kappa: float, delta: float, lam: float,
            sigma: float, alpha: float, n_t: int, n_x: int, n_v: int):
    """Backward induction for
        min sum [kappa|v|^delta + lam sigma^2 x^2] dt + alpha x_T^2,
    x on [0, q], v on [0, v_max]. Returns (t, x_grid, policy, V0).

    Validation hook: with delta=2 and kappa2 passed as kappa, the induced
    trajectory must reproduce ac_schedule to grid tolerance (unit test).
    """
    dt = T / n_t
    x = np.linspace(0.0, q, n_x)
    v_max = 4.0 * q / T                       # generous envelope of rates
    v = np.linspace(0.0, v_max, n_v)          # sell-only controls

    V = alpha * x**2                          # terminal condition
    policy = np.zeros((n_t, n_x))

    # x' = x - v dt for all (x, v) pairs; interpolate V at x'
    xp = x[:, None] - v[None, :] * dt         # (n_x, n_v)
    xp = np.clip(xp, 0.0, q)
    run = kappa * v**delta * dt               # (n_v,)

    for n in range(n_t - 1, -1, -1):
        Vp = np.interp(xp, x, V)              # (n_x, n_v)
        total = run[None, :] + lam * sigma**2 * x[:, None]**2 * dt + Vp
        idx = np.argmin(total, axis=1)
        policy[n] = v[idx]
        V = total[np.arange(n_x), idx]

    return x, policy, float(np.interp(q, x, V))


def rollout(q: float, T: float, t: np.ndarray, x_grid: np.ndarray,
            policy: np.ndarray) -> np.ndarray:
    """Forward pass through the DP policy."""
    dt = t[1] - t[0]
    X = np.empty_like(t)
    X[0] = q
    for n in range(len(t) - 1):
        v = np.interp(X[n], x_grid, policy[n])
        X[n + 1] = max(X[n] - v * dt, 0.0)
    return X


def schedule_cost(X: np.ndarray, dt: float, kappa: float, delta: float,
                  lam: float, sigma: float, alpha: float) -> float:
    """Deterministic cost of a schedule under the CALIBRATED model."""
    v = -np.diff(X) / dt
    run = np.sum(kappa * np.abs(v)**delta * dt)
    inv = np.sum(lam * sigma**2 * X[:-1]**2 * dt)
    return float(run + inv + alpha * X[-1]**2)


# --------------------------------------------------------------------------
# Main experiment
# --------------------------------------------------------------------------

def main() -> None:
    p = load_params()
    sc = Scenario()
    kappa, delta, sigma = p["kappa"], p["delta"], p["sigma"]

    T = sc.horizon_s
    q = sc.participation * p["adv_per_s"] * T   # shares
    v_ref = q / T
    kappa2 = kappa * v_ref ** (delta - 2)       # effective quadratic coeff

    t = np.linspace(0.0, T, sc.n_t + 1)
    dt = t[1] - t[0]

    X_twap = twap_schedule(q, T, t)
    X_ac = ac_schedule(q, T, kappa2, sc.lam, sigma, t)
    x_grid, policy, V0 = grid_dp(q, T, kappa, delta, sc.lam, sigma,
                                 sc.alpha, sc.n_t, sc.n_x, sc.n_v)
    X_dp = rollout(q, T, t, x_grid, policy)

    cost = lambda X: schedule_cost(X, dt, kappa, delta, sc.lam, sigma, sc.alpha)
    rows = [("TWAP", cost(X_twap)),
            ("Almgren-Chriss (LQ, effective kappa)", cost(X_ac)),
            ("Grid DP (calibrated delta)", cost(X_dp))]
    base = rows[2][1]

    # ---- table ----
    lines = ["schedule,cost,excess_vs_DP_pct"]
    for name, c in rows:
        lines.append(f"{name},{c:.6e},{100 * (c / base - 1):.2f}")
    (TABLE_DIR / "calibrated_costs.csv").write_text("\n".join(lines))

    tex = ["\\begin{tabular}{lrr}", "\\hline",
           "Schedule & Cost & Excess vs DP (\\%) \\\\", "\\hline"]
    for name, c in rows:
        tex.append(f"{name} & {c:.3e} & {100 * (c / base - 1):.2f} \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    (TABLE_DIR / "calibrated_costs.tex").write_text("\n".join(tex))

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for X, lab in ((X_twap, "TWAP"), (X_ac, "AC (LQ)"), (X_dp, "grid DP")):
        axes[0].plot(t / 3600, X / q, label=lab)
    axes[0].set(xlabel="time (h)", ylabel="inventory fraction $X_t/q$",
                title=rf"Schedules at calibrated $\delta$={delta:.2f}")
    axes[0].legend()

    names = [r[0].split(" (")[0] for r in rows]
    excess = [100 * (r[1] / base - 1) for r in rows]
    axes[1].bar(names, excess, color=["C2", "C1", "C0"])
    axes[1].set(ylabel="excess cost vs grid DP (%)",
                title="Suboptimality under calibrated impact")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibrated_comparison.png", dpi=200)
    plt.close(fig)

    print(f"[simulator] q = {q:,.0f} shares over {T/3600:.1f}h "
          f"({sc.participation:.0%} participation)")
    for name, c in rows:
        print(f"  {name:<40s} cost={c:.4e}  (+{100*(c/base-1):.2f}% vs DP)")
    print(f"[simulator] DP value at x=q: {V0:.4e} "
          f"(should match rolled-out DP cost to grid tolerance)")
    print(f"[simulator] wrote calibrated_comparison.png, calibrated_costs.csv/.tex")


if __name__ == "__main__":
    main()
