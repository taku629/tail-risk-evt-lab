"""Tests for GARCH/GJR-GARCH, EVT GPD VaR/ES, Kupiec/Christoffersen backtests, and CoVaR/MES."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from evtlab.backtest import christoffersen_test, compute_systemic_risk, kupiec_pof_test
from evtlab.evt import evt_var_es, fit_gpd_pot, hill_tail_index, run_rolling_var_comparison
from evtlab.garch import fit_garch11, fit_gjr_garch11


def _load_real_etf_data() -> tuple[list[str], np.ndarray]:
    p = Path(__file__).resolve().parents[1] / "data" / "us_etf_returns.csv"
    rows = []
    with p.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        tickers = next(reader)[1:]
        for r in reader:
            rows.append([float(x) for x in r[1:]])
    return tickers, np.array(rows, dtype=float)


def test_gjr_garch_beats_symmetric_garch_on_real_spy() -> None:
    _, mat = _load_real_etf_data()
    spy = mat[:, 0]
    garch = fit_garch11(spy)
    gjr = fit_gjr_garch11(spy)

    # Equity leverage effect: negative shocks raise variance more (gamma > 0) and improve log-likelihood
    assert gjr.gamma > 0.05
    assert gjr.log_likelihood > garch.log_likelihood + 10.0
    assert 0.85 < gjr.persistence < 0.999


def test_evt_gpd_tail_and_rolling_var_backtest() -> None:
    _, mat = _load_real_etf_data()
    spy = mat[:, 0]
    gjr = fit_gjr_garch11(spy)
    z_losses = -gjr.std_resid

    gpd = fit_gpd_pot(z_losses, threshold_quantile=0.90)
    var99, es99 = evt_var_es(gpd, alpha=0.99)
    var999, es999 = evt_var_es(gpd, alpha=0.999)
    assert es99 > var99 > 2.0
    assert es999 > var999 > var99
    assert hill_tail_index(z_losses) > 0.0

    # Dynamic GJR-GARCH-EVT must have far fewer clustered breaches than Static Normal
    series = {s.model: s for s in run_rolling_var_comparison(spy, train_window=500, alpha=0.99)}
    static_lr, _ = kupiec_pof_test(series["Static Normal"].breaches, alpha=0.99)
    evt_lr, evt_p = kupiec_pof_test(series["GJR-GARCH-EVT (GPD)"].breaches, alpha=0.99)
    c_ind, _ = christoffersen_test(series["GJR-GARCH-EVT (GPD)"].breaches, alpha=0.99)
    assert evt_lr < static_lr
    assert c_ind >= 0.0
    assert evt_p > 0.01


def test_systemic_risk_mes_and_delta_covar() -> None:
    tickers, mat = _load_real_etf_data()
    rows = {r.ticker: r for r in compute_systemic_risk(tickers, mat, market_col=0)}

    # High-beta equities (QQQ, IWM) have much larger positive MES than safe-haven Treasuries/Gold (TLT, GLD)
    assert rows["QQQ"].mes_5pct > 2.0
    assert rows["IWM"].mes_5pct > 2.0
    assert rows["TLT"].mes_5pct < rows["QQQ"].mes_5pct
    assert rows["GLD"].mes_5pct < rows["QQQ"].mes_5pct
    assert rows["HYG"].delta_covar_95_pct > 1.0
