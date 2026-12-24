"""Fetch 10 years of real daily log-returns for major US ETFs via yfinance."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import yfinance as yf

TICKERS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "HYG"]


def main() -> None:
    df = yf.download(TICKERS, period="10y", auto_adjust=True, progress=False)["Close"]
    df = df[TICKERS].dropna()
    log_rets = np.log(df / df.shift(1)).dropna()

    out_path = Path("data/us_etf_returns.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date"] + TICKERS)
        for dt, row in log_rets.iterrows():
            writer.writerow([dt.strftime("%Y-%m-%d")] + [f"{float(row[t]):.6f}" for t in TICKERS])

    print(
        f"Saved {len(log_rets)} trading days ({log_rets.index[0].strftime('%Y-%m-%d')} to "
        f"{log_rets.index[-1].strftime('%Y-%m-%d')}) to {out_path}"
    )


if __name__ == "__main__":
    main()
