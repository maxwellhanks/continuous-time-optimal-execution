"""Empirical impact calibration package (paper Section 4).

Pipeline:
    loaders     -- fetch/cache 5-10 days of signed trade data
    preprocess  -- clean, sign, and bin trades; build trade-time sign series
    volatility  -- realized volatility and signature plot          (Sec 4.2)
    impact      -- temporary impact power-law fit, bootstrap CIs   (Sec 4.3)
    propagator  -- response function and decay-kernel estimation   (Sec 4.4)
    diagnostics -- residual ACF, Ljung-Box, day-by-day stability   (Sec 4.5)
    outputs     -- LaTeX/CSV parameter table writers
"""
