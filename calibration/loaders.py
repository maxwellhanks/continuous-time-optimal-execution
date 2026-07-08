"""Data collection: 5-10 days of signed trades, cached one parquet per day.

Binance aggTrades are used as the primary (free) source because the aggressor
flag gives trade signs without Lee-Ready classification. A LOBSTER loader stub
is provided for US equities; it expects the academic sample CSVs.

Output schema (both sources), one row per trade:
    ts     : int64, epoch milliseconds (UTC)
    price  : float64
    qty    : float64, absolute size
    sign   : int8, +1 buyer-initiated / -1 seller-initiated
    date   : str, YYYY-MM-DD (partition key = "day" for bootstrap)
"""
from __future__ import annotations

import datetime as dt
import time

import pandas as pd
import requests

from .config import CalibConfig

BINANCE_URL = "https://api.binance.com/api/v3/aggTrades"


def trading_dates(cfg: CalibConfig) -> list[str]:
    d0 = dt.date.fromisoformat(cfg.start_date)
    return [(d0 + dt.timedelta(days=i)).isoformat() for i in range(cfg.n_days)]


def load_all_days(cfg: CalibConfig) -> pd.DataFrame:
    """Load (fetching + caching if needed) all days, concatenated."""
    frames = []
    for date in trading_dates(cfg):
        cache = cfg.data_dir / f"{cfg.source}_{cfg.symbol}_{date}.parquet"
        if cache.exists():
            df = pd.read_parquet(cache)
        else:
            if cfg.source == "binance":
                df = _fetch_binance_day(cfg.symbol, date)
            elif cfg.source == "lobster":
                df = _load_lobster_day(cfg, date)
            else:
                raise ValueError(f"unknown source {cfg.source!r}")
            df.to_parquet(cache, index=False)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True).sort_values("ts")
    print(f"[loaders] {len(out):,} trades over {out['date'].nunique()} days")
    return out


# --------------------------------------------------------------------------
# Binance
# --------------------------------------------------------------------------

def _fetch_binance_day(symbol: str, date: str) -> pd.DataFrame:
    """Paginate aggTrades over one UTC day. ~1-5 min per day for BTCUSDT."""
    day = dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc)
    start_ms = int(day.timestamp() * 1000)
    end_ms = start_ms + 86_400_000

    rows, cursor = [], start_ms
    while cursor < end_ms:
        resp = requests.get(
            BINANCE_URL,
            params={"symbol": symbol, "startTime": cursor,
                    "endTime": end_ms, "limit": 1000},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1]["T"] + 1  # advance past last trade timestamp
        time.sleep(0.05)             # stay well inside rate limits

    df = pd.DataFrame(rows)
    # isBuyerMaker=True => aggressor was a SELLER => sign -1
    out = pd.DataFrame({
        "ts": df["T"].astype("int64"),
        "price": df["p"].astype("float64"),
        "qty": df["q"].astype("float64"),
        "sign": (~df["m"].astype(bool)).map({True: 1, False: -1}).astype("int8"),
        "date": date,
    })
    print(f"[loaders] fetched {date}: {len(out):,} trades")
    return out


# --------------------------------------------------------------------------
# LOBSTER (stub -- fill in when using the equity sample files)
# --------------------------------------------------------------------------

def _load_lobster_day(cfg: CalibConfig, date: str) -> pd.DataFrame:
    """Parse LOBSTER message + orderbook files for one day.

    Expected files (LOBSTER naming) under data_dir/lobster/:
        {SYMBOL}_{date}_*_message_*.csv
        {SYMBOL}_{date}_*_orderbook_*.csv

    Steps to implement:
      1. Keep message type 4/5 (executions).
      2. Sign via the 'direction' column (LOBSTER reports the LIMIT side:
         direction=1 (buy limit) executed => aggressor SELLER => sign=-1).
      3. Restrict to continuous session, drop first/last 15 min (auction
         contamination), convert seconds-after-midnight to epoch ms.
    """
    raise NotImplementedError("LOBSTER loader: see docstring for steps.")
