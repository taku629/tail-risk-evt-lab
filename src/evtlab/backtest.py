"""FRTB VaR backtests (Kupiec POF, Christoffersen Independence) & Systemic Risk (MES, Delta-CoVaR)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class VaRBacktestResult:
    """Kupiec POF and Christoffersen Conditional Coverage VaR backtest statistics."""

    model: str
    n_obs: int
    n_breaches: int
    expected_breaches: float
    breach_rate_pct: float
    kupiec_lr: float
    kupiec_pvalue: float
    christoffersen_ind_lr: float
    christoffersen_cc_pvalue: float
    mean_var_pct: float
    mean_es_pct: float


@dataclass(frozen=True)
class SystemicRiskRow:
    """Systemic tail-risk contribution of an asset relative to the market benchmark (SPY)."""

    ticker: str
    standalone_var_95_pct: float
    mes_5pct: float  # Marginal Expected Shortfall: E[-r_i | SPY in worst 5%]
    delta_covar_95_pct: float  # Adrian-Brunnermeier Delta-CoVaR of SPY given asset in worst 5%
    tail_corr: float  # Correlation conditional on SPY worst 10% days


def kupiec_pof_test(breaches: np.ndarray, alpha: float = 0.99) -> tuple[float, float]:
    """Kupiec (1995) Proportion-of-Failures Likelihood Ratio test."""
    b = np.asarray(breaches, dtype=int)
    n = len(b)
    x = int(np.sum(b))
    p = 1.0 - alpha
    p_hat = np.clip(x / max(n, 1), 1e-10, 1.0 - 1e-10)
    ll_null = (n - x) * np.log(1.0 - p) + x * np.log(p)
    ll_alt = (n - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
    lr = max(float(-2.0 * (ll_null - ll_alt)), 0.0)
    pval = float(1.0 - chi2.cdf(lr, df=1))
    return lr, pval


def christoffersen_test(breaches: np.ndarray, alpha: float = 0.99) -> tuple[float, float]:
    """Christoffersen (1998) Independence LR and Conditional Coverage (df=2) p-value."""
    b = np.asarray(breaches, dtype=int)
    b0, b1 = b[:-1], b[1:]
    n00 = int(np.sum((b0 == 0) & (b1 == 0)))
    n01 = int(np.sum((b0 == 0) & (b1 == 1)))
    n10 = int(np.sum((b0 == 1) & (b1 == 0)))
    n11 = int(np.sum((b0 == 1) & (b1 == 1)))

    pi0 = np.clip(n01 / max(n00 + n01, 1), 1e-10, 1.0 - 1e-10)
    pi1 = np.clip(n11 / max(n10 + n11, 1), 1e-10, 1.0 - 1e-10)
    pi = np.clip((n01 + n11) / max(n00 + n01 + n10 + n11, 1), 1e-10, 1.0 - 1e-10)

    ll_ind = (n00 + n10) * np.log(1.0 - pi) + (n01 + n11) * np.log(pi)
    ll_dep = (
        n00 * np.log(1.0 - pi0)
        + n01 * np.log(pi0)
        + n10 * np.log(1.0 - pi1)
        + n11 * np.log(pi1)
    )
    lr_ind = max(float(-2.0 * (ll_ind - ll_dep)), 0.0)
    lr_pof, _ = kupiec_pof_test(b, alpha=alpha)
    cc_pval = float(1.0 - chi2.cdf(lr_pof + lr_ind, df=2))
    return lr_ind, cc_pval


def compute_systemic_risk(
    tickers: list[str],
    returns_mat: np.ndarray,
    market_col: int = 0,
) -> list[SystemicRiskRow]:
    """Compute Marginal Expected Shortfall (MES) and Delta-CoVaR vs market (SPY)."""
    mkt_loss = -returns_mat[:, market_col]
    q95_mkt = float(np.quantile(mkt_loss, 0.95))
    q90_mkt = float(np.quantile(mkt_loss, 0.90))
    stress_mkt = mkt_loss >= q95_mkt
    tail_mkt = mkt_loss >= q90_mkt

    rows: list[SystemicRiskRow] = []
    for j, ticker in enumerate(tickers):
        loss_i = -returns_mat[:, j]
        var95_i = float(np.quantile(loss_i, 0.95))
        med_i = float(np.median(loss_i))
        mes = float(np.mean(loss_i[stress_mkt]))

        # Empirical Delta-CoVaR: E[mkt_loss | asset in worst 5%] - E[mkt_loss | asset near median]
        stress_i = loss_i >= var95_i
        calm_i = np.abs(loss_i - med_i) <= float(np.std(loss_i)) * 0.25
        covar_stress = float(np.mean(mkt_loss[stress_i]))
        covar_med = float(np.mean(mkt_loss[calm_i])) if np.any(calm_i) else float(np.median(mkt_loss))
        delta_covar = covar_stress - covar_med

        if j == market_col:
            t_corr = 1.0
        else:
            t_corr = float(np.corrcoef(loss_i[tail_mkt], mkt_loss[tail_mkt])[0, 1])

        rows.append(
            SystemicRiskRow(
                ticker=ticker,
                standalone_var_95_pct=var95_i * 100.0,
                mes_5pct=mes * 100.0,
                delta_covar_95_pct=delta_covar * 100.0,
                tail_corr=t_corr,
            )
        )
    return rows
