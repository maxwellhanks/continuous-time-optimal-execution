# Empirical impact calibration (paper Section 4)

Estimates `(sigma, Y, beta => delta, kappa)` and optionally the decay kernel
`G(l) ~ l^{-zeta}` from 5-10 days of signed trade data, and writes a
calibrated parameter set for the execution simulator.

## Run

```
pip install -r requirements.txt
python run_calibration.py
```

Configuration (symbol, dates, bin size, bootstrap) lives in
`calibration/config.py`. Data is cached per-day under `data/` after the first
fetch, so re-runs are offline.

## Pipeline

| Step | Module | Paper |
|---|---|---|
| Fetch/cache signed trades (Binance aggTrades; LOBSTER stub) | `loaders.py` | 4.1 |
| Clean, bin (5-min), trade-time series | `preprocess.py` | 4.1 |
| Realized vol + signature plot | `volatility.py` | 4.2 |
| Impact power-law fit, day-bootstrap CIs | `impact.py` | 4.3 |
| Response function, kernel inversion | `propagator.py` | 4.4 |
| Residual ACF, Ljung-Box, daily stability | `diagnostics.py` | 4.5 |
| LaTeX/CSV table, `calibrated_params.json` | `outputs.py` | 4.5 |

## Outputs

- `outputs/figures/`: `signature.png`, `impact_curve.png`, `propagator.png`,
  `residual_acf.png`, `daily_stability.png`
- `outputs/tables/`: `impact_parameters.tex` (paste into the paper),
  `impact_parameters.csv`, `calibrated_params.json` (consumed by the
  simulator / neural policy training)

## Scope notes

- Public data measures the market-wide response to aggregate order flow, a
  *proxy* for private execution impact. State this in the paper.
- The kernel inversion (`propagator.py`) is fragile with only ~10 days; set
  `RUN_PROPAGATOR = False` in `run_calibration.py` to ship the impact
  exponent only.
