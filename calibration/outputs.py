"""Parameter table writers: CSV for the repo, LaTeX for the paper (Sec 4.5)."""
from __future__ import annotations

import json

import pandas as pd

from .config import CalibConfig
from .impact import ImpactFit


def write_parameter_table(fit: ImpactFit, sigma: float, model: dict,
                          zeta: float | None, alpha: float | None,
                          cfg: CalibConfig) -> pd.DataFrame:
    rows = [
        ("$\\hat\\sigma$ (per $\\sqrt{s}$)", sigma, "", "realized vol, "
         f"{cfg.vol_scale_s}s scale"),
        ("$\\hat Y$", fit.Y, _ci(fit.ci_Y), "impact prefactor"),
        ("$\\hat\\beta$", fit.beta, _ci(fit.ci_beta), "impact exponent"),
        ("$\\hat\\delta = 1+\\hat\\beta$", fit.delta, _ci(fit.ci_delta),
         "cost-rate exponent"),
        ("$\\hat\\kappa$", model["kappa"], "", "simulator units, see Sec 4.5"),
    ]
    if zeta is not None:
        rows.append(("$\\hat\\zeta$", zeta, "", "kernel decay $G\\sim\\ell^{-\\zeta}$"))
    if alpha is not None:
        rows.append(("$\\hat\\alpha$", alpha, "", "sign ACF decay"))

    tab = pd.DataFrame(rows, columns=["parameter", "estimate", "95% CI", "notes"])
    tab.to_csv(cfg.table_dir / "impact_parameters.csv", index=False)

    # hand-rolled LaTeX (avoids the pandas Styler/jinja2 dependency)
    body = "\n".join(
        f"        {r.parameter} & {r.estimate:.4g} & {r[2]} & {r.notes} \\\\"
        for r in tab.itertuples(index=False)
    )
    latex = (
        "\\begin{table}[htbp]\n"
        "    \\centering\n"
        "    \\begin{tabular}{llll}\n"
        "        \\hline\n"
        "        Parameter & Estimate & 95\\% CI & Notes \\\\\n"
        "        \\hline\n"
        f"{body}\n"
        "        \\hline\n"
        "    \\end{tabular}\n"
        "    \\caption{Estimated impact parameters with day-level bootstrap "
        f"CIs ({cfg.symbol}, {cfg.n_days} days from {cfg.start_date}).}}\n"
        "    \\label{tab:impact-params}\n"
        "\\end{table}\n"
    )
    (cfg.table_dir / "impact_parameters.tex").write_text(latex)

    # machine-readable calibrated simulator config (consumed by Week 3/4 code)
    (cfg.table_dir / "calibrated_params.json").write_text(
        json.dumps(model, indent=2))
    print(f"[outputs] table + calibrated_params.json -> {cfg.table_dir}")
    return tab


def _ci(ci: tuple) -> str:
    return f"[{ci[0]:.3g}, {ci[1]:.3g}]"
