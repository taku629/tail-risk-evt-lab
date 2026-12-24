"""GARCH(1,1) and asymmetric GJR-GARCH(1,1) volatility models via quasi-MLE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class GARCHFit:
    """Estimated GARCH(1,1) or GJR-GARCH(1,1) parameters and conditional volatility series."""

    model: str
    omega: float
    alpha: float
    gamma: float  # 0.0 for symmetric GARCH(1,1); >0 for leverage effect in GJR-GARCH
    beta: float
    persistence: float
    log_likelihood: float
    cond_vol: np.ndarray  # daily conditional volatility sigma_t
    std_resid: np.ndarray  # z_t = (r_t - mu) / sigma_t


def _filter_variance(
    eps: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
) -> np.ndarray:
    n = len(eps)
    var = np.empty(n, dtype=float)
    var[0] = float(np.var(eps))
    for t in range(1, n):
        neg = 1.0 if eps[t - 1] < 0.0 else 0.0
        var[t] = omega + (alpha + gamma * neg) * (eps[t - 1] ** 2) + beta * var[t - 1]
    return np.maximum(var, 1e-12)


def fit_garch11(returns: np.ndarray) -> GARCHFit:
    """Fit symmetric GARCH(1,1) via Gaussian QMLE (returns in decimal, scaled internally x100)."""
    r = np.asarray(returns, dtype=float)
    eps = (r - np.mean(r)) * 100.0
    v0 = float(np.var(eps))

    def nll(x: np.ndarray) -> float:
        omega, alpha, beta = float(x[0]), float(x[1]), float(x[2])
        if omega <= 1e-7 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.998:
            return 1e12
        var = _filter_variance(eps, omega, alpha, 0.0, beta)
        return float(0.5 * np.sum(np.log(2.0 * np.pi * var) + (eps**2) / var))

    res = minimize(
        nll,
        x0=np.array([0.05 * v0, 0.08, 0.88]),
        method="L-BFGS-B",
        bounds=[(1e-6, 10.0), (1e-5, 0.50), (1e-5, 0.995)],
    )
    omega, alpha, beta = float(res.x[0]), float(res.x[1]), float(res.x[2])
    var = _filter_variance(eps, omega, alpha, 0.0, beta)
    sigma = np.sqrt(var) / 100.0
    z = (r - np.mean(r)) / sigma
    return GARCHFit(
        model="GARCH(1,1)",
        omega=omega / 1e4,
        alpha=alpha,
        gamma=0.0,
        beta=beta,
        persistence=alpha + beta,
        log_likelihood=float(-res.fun),
        cond_vol=sigma,
        std_resid=z,
    )


def fit_gjr_garch11(returns: np.ndarray) -> GARCHFit:
    """Fit Glosten-Jagannathan-Runkle asymmetric GJR-GARCH(1,1) capturing the leverage effect."""
    r = np.asarray(returns, dtype=float)
    eps = (r - np.mean(r)) * 100.0
    v0 = float(np.var(eps))

    def nll(x: np.ndarray) -> float:
        omega, alpha, gamma, beta = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        if omega <= 1e-7 or alpha < 0.0 or gamma < -alpha or beta < 0.0 or alpha + 0.5 * gamma + beta >= 0.998:
            return 1e12
        var = _filter_variance(eps, omega, alpha, gamma, beta)
        return float(0.5 * np.sum(np.log(2.0 * np.pi * var) + (eps**2) / var))

    res = minimize(
        nll,
        x0=np.array([0.04 * v0, 0.02, 0.12, 0.88]),
        method="L-BFGS-B",
        bounds=[(1e-6, 10.0), (0.0, 0.40), (-0.10, 0.50), (1e-5, 0.995)],
    )
    omega, alpha, gamma, beta = float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3])
    var = _filter_variance(eps, omega, alpha, gamma, beta)
    sigma = np.sqrt(var) / 100.0
    z = (r - np.mean(r)) / sigma
    return GARCHFit(
        model="GJR-GARCH(1,1)",
        omega=omega / 1e4,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        persistence=alpha + 0.5 * gamma + beta,
        log_likelihood=float(-res.fun),
        cond_vol=sigma,
        std_resid=z,
    )
