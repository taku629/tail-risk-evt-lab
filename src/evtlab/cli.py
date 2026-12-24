"""Command-line interface for tail-risk-evt-lab."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evtlab.backtest import (
    VaRBacktestResult,
    christoffersen_test,
    compute_systemic_risk,
    kupiec_pof_test,
)
from evtlab.evt import evt_var_es, fit_gpd_pot, hill_tail_index, run_rolling_var_comparison
from evtlab.garch import fit_garch11, fit_gjr_garch11
from evtlab.plots import save_all_figures


def _load_returns_csv(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    dates: list[str] = []
    rows: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        tickers = header[1:]
        for row in reader:
            dates.append(row[0])
            rows.append([float(x) for x in row[1:]])
    return dates, tickers, np.array(rows, dtype=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evtlab",
        description="GARCH/GJR-GARCH, EVT GPD VaR/ES, Kupiec/Christoffersen backtests & CoVaR/MES.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Run full real-ETF tail-risk & FRTB pipeline")
    run_p.add_argument("--csv", type=str, default="data/us_etf_returns.csv")
    run_p.add_argument("--train-window", type=int, default=500)
    run_p.add_argument("--figures-dir", type=str, default="docs/figures")
    run_p.add_argument("--out", type=str, default="results")

    args = parser.parse_args(argv)
    if args.cmd != "run":
        return 1

    dates, tickers, ret_mat = _load_returns_csv(args.csv)
    spy_r = ret_mat[:, 0]

    # 1. Full-sample GARCH(1,1) vs GJR-GARCH(1,1) leverage effect comparison
    garch = fit_garch11(spy_r)
    gjr = fit_gjr_garch11(spy_r)

    # 2. EVT GPD fit & Hill tail index on standardized GJR-GARCH losses
    z_losses = -gjr.std_resid
    gpd = fit_gpd_pot(z_losses, threshold_quantile=0.90)
    z_var99, z_es99 = evt_var_es(gpd, alpha=0.99)
    z_var999, z_es999 = evt_var_es(gpd, alpha=0.999)
    hill_xi = hill_tail_index(z_losses, k_frac=0.05)

    # 3. Causal out-of-sample 99% VaR/ES backtests (Kupiec POF + Christoffersen CC)
    var_series = run_rolling_var_comparison(spy_r, train_window=args.train_window, alpha=0.99)
    bt_rows: list[VaRBacktestResult] = []
    for vs in var_series:
        k_lr, k_p = kupiec_pof_test(vs.breaches, alpha=0.99)
        c_ind, c_cc_p = christoffersen_test(vs.breaches, alpha=0.99)
        n_obs = len(vs.breaches)
        n_br = int(np.sum(vs.breaches))
        bt_rows.append(
            VaRBacktestResult(
                model=vs.model,
                n_obs=n_obs,
                n_breaches=n_br,
                expected_breaches=0.01 * n_obs,
                breach_rate_pct=100.0 * n_br / n_obs,
                kupiec_lr=k_lr,
                kupiec_pvalue=k_p,
                christoffersen_ind_lr=c_ind,
                christoffersen_cc_pvalue=c_cc_p,
                mean_var_pct=float(np.mean(vs.var_99) * 100.0),
                mean_es_pct=float(np.mean(vs.es_99) * 100.0),
            )
        )

    # 4. Multi-asset systemic tail risk (MES & Delta-CoVaR)
    sys_rows = compute_systemic_risk(tickers, ret_mat, market_col=0)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = save_all_figures(dates, spy_r, gjr, gpd, var_series, bt_rows, sys_rows, args.figures_dir)

    summary = {
        "sample": {"start": dates[0], "end": dates[-1], "n_days": len(dates), "tickers": tickers},
        "garch": {"alpha": garch.alpha, "beta": garch.beta, "ll": garch.log_likelihood},
        "gjr_garch": {
            "alpha": gjr.alpha,
            "gamma_leverage": gjr.gamma,
            "beta": gjr.beta,
            "persistence": gjr.persistence,
            "ll": gjr.log_likelihood,
        },
        "evt_gpd": {
            "xi": gpd.xi,
            "beta": gpd.beta,
            "hill_xi": hill_xi,
            "z_var99": z_var99,
            "z_es99": z_es99,
            "z_var999": z_var999,
            "z_es999": z_es999,
        },
        "backtests": [b.__dict__ for b in bt_rows],
        "systemic_risk": [r.__dict__ for r in sys_rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== tail-risk-evt-lab Summary ===")
    print(f"Real US ETF Panel ({dates[0]}..{dates[-1]}, {len(dates)} trading days): {', '.join(tickers)}")
    print(
        f"GARCH(1,1) LL={garch.log_likelihood:.1f} vs GJR-GARCH(1,1) LL={gjr.log_likelihood:.1f} "
        f"(alpha={gjr.alpha:.3f}, leverage gamma={gjr.gamma:.3f}, beta={gjr.beta:.3f})"
    )
    print(
        f"EVT GPD Tail Fit: xi={gpd.xi:.3f} (Hill={hill_xi:.3f}) | "
        f"z_VaR99={z_var99:.2f}, z_ES99={z_es99:.2f} | z_VaR99.9={z_var999:.2f}, z_ES99.9={z_es999:.2f}"
    )
    print("Out-of-Sample 99% VaR Backtests (Target Breach Rate = 1.00%):")
    for b in bt_rows:
        print(
            f"  - {b.model:<20s}: Breaches={b.n_breaches:3d}/{b.n_obs} ({b.breach_rate_pct:4.2f}%) | "
            f"Kupiec p={b.kupiec_pvalue:.3f} | Christoffersen CC p={b.christoffersen_cc_pvalue:.3f} | "
            f"Mean ES99={b.mean_es_pct:.2f}%"
        )
    print("Multi-Asset Systemic Risk vs SPY (5% Stress):")
    for r in sys_rows:
        print(
            f"  - {r.ticker:<4s}: VaR95={r.standalone_var_95_pct:4.2f}% | "
            f"MES={r.mes_5pct:+5.2f}% | Delta-CoVaR={r.delta_covar_95_pct:+5.2f}% | TailCorr={r.tail_corr:+.2f}"
        )
    print(f"Saved {len(figs)} SVG figures to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
