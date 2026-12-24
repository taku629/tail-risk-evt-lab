# tail-risk-evt-lab

**Extreme tail risk & Basel FRTB engine on 10 years of real US ETF returns (`SPY, QQQ, IWM, TLT, GLD, HYG`): GARCH / GJR-GARCH leverage effect, Extreme Value Theory (POT-GPD) VaR & Expected Shortfall, Kupiec/Christoffersen backtests, and MES / $\Delta\text{CoVaR}$ systemic contagion.**

## Modules

| Module | What it implements |
|---|---|
| `evtlab.garch` | Symmetric **GARCH(1,1)** and asymmetric **GJR-GARCH(1,1)** quasi-MLE capturing equity volatility clustering and the leverage effect ($\gamma > 0$). |
| `evtlab.evt` | **Peaks-Over-Threshold Generalized Pareto Distribution (GPD)** MLE, closed-form EVT 99% / 99.9% **VaR & Expected Shortfall (ES)**, **Hill tail index**, and causal out-of-sample **McNeil-Frey GJR-GARCH-EVT** forecasting. |
| `evtlab.backtest` | **Kupiec (1995) POF** and **Christoffersen (1998) Independence & Conditional Coverage** VaR backtests, plus **Marginal Expected Shortfall (MES)** and **Adrian-Brunnermeier $\Delta\text{CoVaR}$**. |

## Verified Results (Real 10Y US ETFs: `2016-12-28` to `2026-12-23`, 2,511 trading days)

Reproduce all tables and figures:

```bash
evtlab run --csv data/us_etf_returns.csv --figures-dir docs/figures --out results
```

### 1. GARCH vs GJR-GARCH & EVT Tail Fit (Real SPY)

- **GJR-GARCH(1,1)** improves log-likelihood by `+42.5` over symmetric GARCH(1,1) (`-3249.4` vs `-3291.9`) with strong leverage effect ($\alpha=0.040, \gamma=0.222, \beta=0.820$).
- **EVT GPD on Standardized Losses**: $\xi=0.115$ (Hill `0.326`), `z_VaR99 = 2.98`, `z_ES99 = 3.95`, `z_VaR99.9 = 5.25`, `z_ES99.9 = 6.51` (vs Gaussian `2.33` / `3.09`).

![GARCH and EVT Tail](docs/figures/garch_evt_tail.svg)

### 2. Causal Out-of-Sample 99% VaR Backtests (2,011 OOS days, Target = 1.00%)

| Model | Breaches / 2,011 | Breach Rate | Kupiec POF $p$ | Christoffersen CC $p$ | Mean 99% ES |
|---|---:|---:|---:|---:|---:|
| Static Normal | 93 | 4.62% | 0.000 (Fail) | 0.000 (Fail) | 2.06% |
| GJR-GARCH Normal | 53 | 2.64% | 0.000 (Fail) | 0.000 (Fail) | 2.57% |
| GJR-GARCH Student-$t$ | 41 | 2.04% | 0.000 (Fail) | 0.000 (Fail) | 3.48% |
| **GJR-GARCH-EVT (GPD)** | **25** | **1.24%** | **0.291 (Pass)** | **0.418 (Pass)** | **4.04%** |

![VaR Backtest OOS](docs/figures/var_backtest_oos.svg)

### 3. Multi-Asset Systemic Tail Risk vs SPY (5% Market Stress)

| ETF | Standalone 95% VaR | MES (Loss \| SPY worst 5%) | $\Delta\text{CoVaR}$ (SPY \| ETF worst 5%) | Tail Corr |
|---|---:|---:|---:|---:|
| `SPY` | 1.72% | +2.84% | +2.90% | +1.00 |
| `QQQ` | 2.37% | +3.30% | +2.76% | +0.88 |
| `IWM` | 2.17% | +3.09% | +2.67% | +0.87 |
| `HYG` | 0.66% | +0.90% | **+2.19%** | +0.76 |
| `GLD` | 1.65% | +0.07% | +0.49% | +0.11 |
| `TLT` | 1.48% | **-0.41%** | +0.14% | -0.19 |

![Systemic CoVaR and MES](docs/figures/systemic_covar_mes.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
evtlab run --csv data/us_etf_returns.csv --figures-dir docs/figures --out results
```
