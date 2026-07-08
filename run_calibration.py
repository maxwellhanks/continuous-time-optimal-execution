"""End-to-end calibration run (paper Section 4).

    python run_calibration.py

Outputs:
    outputs/figures/signature.png        -- vol signature (Sec 4.2)
    outputs/figures/impact_curve.png     -- empirical vs fitted impact (4.3)
    outputs/figures/propagator.png       -- R(l), G(l) with fits (4.4)
    outputs/figures/residual_acf.png     -- misspecification check (4.5)
    outputs/figures/daily_stability.png  -- per-day (Y, beta) (4.5)
    outputs/tables/impact_parameters.{csv,tex}
    outputs/tables/calibrated_params.json  -- feeds the simulator
"""
from calibration.config import CalibConfig
from calibration import loaders, preprocess, volatility, impact
from calibration import propagator, diagnostics, outputs

RUN_PROPAGATOR = True  # set False if the kernel inversion is unstable


def main() -> None:
    cfg = CalibConfig()

    # 1. collect 5-10 days of signed trades (cached after first run)
    raw = loaders.load_all_days(cfg)
    trades = preprocess.clean_trades(raw)

    # 2. volatility + signature plot
    volatility.signature_plot(trades, cfg)
    sigma = volatility.realized_vol(trades, cfg.vol_scale_s)
    print(f"sigma_hat = {sigma:.3e} per sqrt(s)")

    # 3. temporary impact fit (Y, beta) with day-bootstrap CIs
    bins = preprocess.make_bins(trades, cfg)
    fit = impact.fit_impact(bins, cfg)
    impact.plot_impact_curve(bins, fit, cfg)

    # 4. decay kernel (optional / fragile with few days)
    zeta = alpha = None
    if RUN_PROPAGATOR:
        tt = preprocess.trade_time_series(trades)
        prop = propagator.estimate_propagator(tt, cfg)
        propagator.plot_propagator(prop, cfg)
        zeta, alpha = prop.zeta, prop.alpha

    # 5. diagnostics
    diagnostics.residual_diagnostics(fit, cfg)
    diagnostics.stability_plot(fit, cfg)

    # 6. map to simulator units and write the deliverables
    adv = cfg.adv_override or float(
        trades.groupby("date")["qty"].sum().mean() / 86_400)  # shares/s
    model = impact.map_to_model(fit, sigma, adv, cfg.bin_seconds)
    model["adv_per_s"] = adv  # needed by the simulator to size scenarios
    outputs.write_parameter_table(fit, sigma, model, zeta, alpha, cfg)

    print("\nCalibrated simulator parameters:", model)


if __name__ == "__main__":
    main()
