"""Central configuration for the calibration run.

Edit this file only; every other module reads from CalibConfig.
"""
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


@dataclass
class CalibConfig:
    # ---- data window (keep to 5-10 trading days as per project scope) ----
    source: str = "binance"          # "binance" | "lobster"
    symbol: str = "BTCUSDT"          # liquid instrument; for lobster e.g. "AAPL"
    start_date: str = "2026-06-01"   # inclusive, UTC
    n_days: int = 30                  # 5 <= n_days <= 30

    # ---- binning (Sec 4.3: temporary impact regression) ----
    bin_seconds: int = 300           # 5-minute bins
    min_trades_per_bin: int = 20     # drop illiquid bins
    min_participation: float = 1e-4  # drop bins with ~zero imbalance (log fit)

    # ---- volatility (Sec 4.2) ----
    signature_scales_s: tuple = (5, 15, 30, 60, 120, 300, 600, 900)
    vol_scale_s: int = 300           # sampling scale used for sigma-hat
                                     # (choose from flat region of signature plot)

    # ---- propagator (Sec 4.4) ----
    max_lag_trades: int = 500        # L: max lag (in trade time) for R, C, G
    kernel_fit_range: tuple = (5, 200)  # lags used for the power-law fit of G

    # ---- inference ----
    n_bootstrap: int = 2000          # day-level bootstrap resamples
    ci_level: float = 0.95
    seed: int = 0

    # ---- unit mapping into the simulator (see impact.map_to_model) ----
    # Model cost rate: kappa * |v|^delta with v in [shares/second].
    # ADV proxy is estimated from the data itself unless overridden here.
    adv_override: float | None = None

    data_dir: Path = field(default=DATA_DIR)
    fig_dir: Path = field(default=FIG_DIR)
    table_dir: Path = field(default=TABLE_DIR)

    def __post_init__(self):
        assert 5 <= self.n_days <= 30, "Project scope: use 5-30 days only."
        for d in (self.data_dir, self.fig_dir, self.table_dir):
            Path(d).mkdir(parents=True, exist_ok=True)
