"""Extreme Value Theory (Peaks-Over-Threshold GPD, Hill tail index) & Dynamic GARCH-EVT VaR / ES."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import genpareto, norm
from scipy.stats import t as student_t

from evtlab.garch import fit_gjr_garch11


@dataclass(frozen=True)
class GPDResult:
    """Peaks-Over-Threshold Generalized Pareto Distribution fit on tail losses."""

    threshold: float  # u
    xi: float  # shape parameter (tail heaviness; >0 = heavy-tailed Fréchet)
    beta: float  # scale parameter (>0)
    n_total: int
    n_exceed: int
    exceed_prob: float  # N_u / N


@dataclass(frozen=True)
class RollingVaRSeries:
    """Out-of-sample daily VaR & Expected Shortfall forecasts for a risk model."""

    model: str
    losses: np.ndarray  # realized out-of-sample losses (-r_t)
    var_99: np.ndarray  # 99% VaR forecast (positive loss convention)
    es_99: np.ndarray  # 99% Expected Shortfall forecast
    breaches: np.ndarray  # boolean array: losses > var_99


def fit_gpd_pot(losses: np.ndarray, threshold_quantile: float = 0.90) -> GPDResult:
    """Fit Generalized Pareto Distribution (GPD) to losses exceeding threshold u."""
    x = np.asarray(losses, dtype=float)
    u = float(np.quantile(x, threshold_quantile))
    exc = x[x > u] - u
    if len(exc) < 15:
        raise ValueError("Insufficient tail exceedances for GPD fit")
    xi, _, beta = genpareto.fit(exc, floc=0.0)
    return GPDResult(
        threshold=u,
        xi=float(xi),
        beta=float(beta),
        n_total=len(x),
        n_exceed=len(exc),
        exceed_prob=float(len(exc) / len(x)),
    )


def evt_var_es(gpd: GPDResult, alpha: float = 0.99) -> tuple[float, float]:
    """Closed-form EVT Value-at-Risk and Expected Shortfall at confidence level `alpha`."""
    tail_p = 1.0 - alpha
    ratio = gpd.exceed_prob / tail_p
    xi, beta, u = gpd.xi, gpd.beta, gpd.threshold
    if abs(xi) < 1e-6:
        var = u + beta * np.log(ratio)
        es = var + beta
    else:
        var = u + (beta / xi) * (ratio**xi - 1.0)
        if xi < 0.95:
            es = (var + beta - xi * u) / (1.0 - xi)
        else:
            es = float("inf")
    return float(var), float(es)


def hill_tail_index(losses: np.ndarray, k_frac: float = 0.05) -> float:
    """Hill (1975) tail index estimator xi_Hill = (1/k) * sum log(X_(n-i+1) / X_(n-k))."""
    x = np.sort(np.asarray(losses, dtype=float))
    x_pos = x[x > 0.0]
    k = max(10, int(round(k_frac * len(x_pos))))
    k = min(k, len(x_pos) - 1)
    top_k = x_pos[-k:]
    thresh = x_pos[-(k + 1)]
    return float(np.mean(np.log(top_k / thresh)))


def run_rolling_var_comparison(
    returns: np.ndarray,
    train_window: int = 500,
    alpha: float = 0.99,
) -> list[RollingVaRSeries]:
    """Compare static Normal, GJR-GARCH Normal, GJR-GARCH Student-t, and GJR-GARCH-EVT (McNeil-Frey).

    Fits GJR-GARCH on the initial `train_window` and forecasts 1-step-ahead conditional volatility
    causally over the out-of-sample period.
    """
    r = np.asarray(returns, dtype=float)
    r_train = r[:train_window]
    r_test = r[train_window:]
    test_losses = -r_test
    n_test = len(r_test)

    # Fit GJR-GARCH strictly on training sample (no look-ahead!)
    gjr = fit_gjr_garch11(r_train)
    mu_train = float(np.mean(r_train))
    std_train = float(np.std(r_train, ddof=1))

    # Calibrate tail quantiles on training standardized losses (-z_t)
    z_loss_train = -gjr.std_resid
    gpd_z = fit_gpd_pot(z_loss_train, threshold_quantile=0.90)
    z_var_evt, z_es_evt = evt_var_es(gpd_z, alpha=alpha)

    df_t, loc_t, scale_t = student_t.fit(z_loss_train)
    z_var_t = float(student_t.ppf(alpha, df_t, loc=loc_t, scale=scale_t))
    # Numerical ES for Student-t
    u_grid = np.linspace(alpha, 0.9999, 200)
    z_es_t = float(np.mean(student_t.ppf(u_grid, df_t, loc=loc_t, scale=scale_t)))

    z_var_norm = float(norm.ppf(alpha))
    z_es_norm = float(norm.pdf(z_var_norm) / (1.0 - alpha))

    # Causal 1-step-ahead GJR-GARCH volatility forecast across out-of-sample window
    sigma_oos = np.empty(n_test, dtype=float)
    prev_var = float(gjr.cond_vol[-1] ** 2)
    prev_eps = float(r_train[-1] - mu_train)
    for t in range(n_test):
        neg = 1.0 if prev_eps < 0.0 else 0.0
        cur_var = gjr.omega + (gjr.alpha + gjr.gamma * neg) * (prev_eps**2) + gjr.beta * prev_var
        sigma_oos[t] = float(np.sqrt(max(cur_var, 1e-12)))
        prev_var = cur_var
        prev_eps = float(r_test[t] - mu_train)

    # 1. Static Normal VaR/ES
    v_stat = np.full(n_test, -mu_train + std_train * z_var_norm)
    e_stat = np.full(n_test, -mu_train + std_train * z_es_norm)
    # 2. GJR-GARCH Normal
    v_gn = -mu_train + sigma_oos * z_var_norm
    e_gn = -mu_train + sigma_oos * z_es_norm
    # 3. GJR-GARCH Student-t
    v_gt = -mu_train + sigma_oos * z_var_t
    e_gt = -mu_train + sigma_oos * z_es_t
    # 4. GJR-GARCH-EVT (McNeil & Frey 2000)
    v_gevt = -mu_train + sigma_oos * z_var_evt
    e_gevt = -mu_train + sigma_oos * z_es_evt

    return [
        RollingVaRSeries("Static Normal", test_losses, v_stat, e_stat, test_losses > v_stat),
        RollingVaRSeries("GJR-GARCH Normal", test_losses, v_gn, e_gn, test_losses > v_gn),
        RollingVaRSeries("GJR-GARCH Student-t", test_losses, v_gt, e_gt, test_losses > v_gt),
        RollingVaRSeries("GJR-GARCH-EVT (GPD)", test_losses, v_gevt, e_gevt, test_losses > v_gevt),
    ]
