"""Publication-quality SVG figures for tail-risk-evt-lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import genpareto, norm

from evtlab.backtest import SystemicRiskRow, VaRBacktestResult
from evtlab.evt import GPDResult, RollingVaRSeries
from evtlab.garch import GARCHFit


def save_all_figures(
    dates: list[str],
    spy_returns: np.ndarray,
    gjr: GARCHFit,
    gpd: GPDResult,
    var_series: list[RollingVaRSeries],
    bt_rows: list[VaRBacktestResult],
    sys_rows: list[SystemicRiskRow],
    out_dir: str | Path,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. GJR-GARCH Conditional Volatility & EVT GPD Tail Fit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    idx = np.arange(len(spy_returns))
    ax1.plot(idx, gjr.cond_vol * np.sqrt(252.0) * 100.0, color="#1f77b4", lw=1.4, label="GJR-GARCH Annualized Vol (%)")
    ax1.set_title(
        f"Real SPY GJR-GARCH(1,1) Volatility (α={gjr.alpha:.3f}, γ={gjr.gamma:.3f}, β={gjr.beta:.3f})"
    )
    ax1.set_xlabel("Trading Day (10Y Real SPY)")
    ax1.set_ylabel("Annualized Volatility (%)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    z_losses = -gjr.std_resid
    exc = np.sort(z_losses[z_losses > gpd.threshold] - gpd.threshold)
    emp_surv = 1.0 - (np.arange(1, len(exc) + 1) - 0.5) / len(exc)
    gpd_surv = 1.0 - genpareto.cdf(exc, gpd.xi, loc=0.0, scale=gpd.beta)
    norm_surv = (1.0 - norm.cdf(gpd.threshold + exc)) / (1.0 - norm.cdf(gpd.threshold))

    ax2.semilogy(gpd.threshold + exc, emp_surv, "o", ms=3.5, color="#111111", alpha=0.7, label="Empirical Tail Exceedances")
    ax2.semilogy(gpd.threshold + exc, gpd_surv, color="#d62728", lw=2.2, label=f"EVT GPD Fit (ξ={gpd.xi:.3f})")
    ax2.semilogy(gpd.threshold + exc, np.maximum(norm_surv, 1e-6), color="#1f77b4", lw=1.8, ls="--", label="Gaussian Tail")
    ax2.set_title("Standardized Loss Tail: EVT GPD vs Gaussian")
    ax2.set_xlabel("Standardized Loss (-z_t)")
    ax2.set_ylabel("Conditional Tail Prob P(Z > z | Z > u)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    p1 = out / "garch_evt_tail.svg"
    fig.tight_layout()
    fig.savefig(p1, format="svg")
    plt.close(fig)
    saved.append(p1)

    # 2. Out-of-Sample 99% VaR Backtest (Static Normal vs GJR-GARCH-EVT)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    static_s = var_series[0]
    evt_s = var_series[-1]
    t_oos = np.arange(len(evt_s.losses))

    ax1.plot(t_oos, evt_s.losses * 100.0, color="#999999", lw=0.7, alpha=0.7, label="Realized SPY Daily Loss (%)")
    ax1.plot(t_oos, static_s.var_99 * 100.0, color="#ff7f0e", lw=1.4, ls="--", label=f"Static Normal VaR99 ({int(np.sum(static_s.breaches))} breaches)")
    ax1.plot(t_oos, evt_s.var_99 * 100.0, color="#d62728", lw=1.6, label=f"GJR-GARCH-EVT VaR99 ({int(np.sum(evt_s.breaches))} breaches)")
    breach_idx = np.where(evt_s.breaches)[0]
    ax1.scatter(breach_idx, evt_s.losses[breach_idx] * 100.0, color="#d62728", s=22, zorder=5)
    ax1.set_ylim(-4.0, max(10.0, float(np.max(evt_s.losses) * 105.0)))
    ax1.set_title("Out-of-Sample 99% VaR Forecasts on Real SPY")
    ax1.set_xlabel("Out-of-Sample Trading Day")
    ax1.set_ylabel("Daily Loss (%)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8)

    names = [b.model.replace("GJR-GARCH ", "GJR-\n").replace("Static ", "Static\n") for b in bt_rows]
    rates = [b.breach_rate_pct for b in bt_rows]
    x = np.arange(len(names))
    ax2.bar(x, rates, color=["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"], width=0.55)
    ax2.axhline(1.0, color="#d62728", lw=1.6, ls="--", label="Target 1.00% (99% VaR)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.set_title("OOS 99% VaR Breach Rate vs Target (FRTB Calibration)")
    ax2.set_ylabel("Breach Rate (%)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    p2 = out / "var_backtest_oos.svg"
    fig.tight_layout()
    fig.savefig(p2, format="svg")
    plt.close(fig)
    saved.append(p2)

    # 3. Systemic Tail Risk: MES & Delta-CoVaR across US Multi-Asset ETFs
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    tks = [r.ticker for r in sys_rows]
    x = np.arange(len(tks))
    w = 0.27
    ax.bar(x - w, [r.standalone_var_95_pct for r in sys_rows], w, color="#1f77b4", label="Standalone 95% VaR (%)")
    ax.bar(x, [r.mes_5pct for r in sys_rows], w, color="#d62728", label="MES (Loss | SPY worst 5%)")
    ax.bar(x + w, [r.delta_covar_95_pct for r in sys_rows], w, color="#2ca02c", label="ΔCoVaR (SPY stress | Asset worst 5%)")
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(tks, fontsize=10)
    ax.set_title("Multi-Asset Systemic Tail Risk: Standalone VaR vs MES & ΔCoVaR (Real 10Y ETFs)")
    ax.set_ylabel("Daily Loss / Contagion (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    p3 = out / "systemic_covar_mes.svg"
    fig.tight_layout()
    fig.savefig(p3, format="svg")
    plt.close(fig)
    saved.append(p3)

    return saved
