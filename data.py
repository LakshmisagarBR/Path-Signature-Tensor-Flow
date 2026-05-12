"""
MODULE 1 — Data generation.
Calibrated GARCH(1,1) Cholesky-correlated synthetic returns for a 30-stock,
6-sector S&P 500 universe with three embedded stress regimes.

Key design: the GARCH recursion runs on the BASE (unstressed) innovations
so that sigma2 remains stationary (alpha + beta = 0.98 < 1). The stress
multiplier is applied only to the OUTPUT returns, preventing the feedback
loop that would otherwise make alpha*mult^2 + beta > 1 and blow up variance.
"""

import numpy as np
import pandas as pd
from config import CONFIG


def _build_correlation_matrix(n_assets=30, n_sectors=6, stocks_per_sector=5,
                              rho_within=0.50, rho_between=0.18):
    corr = np.full((n_assets, n_assets), rho_between)
    for s in range(n_sectors):
        lo = s * stocks_per_sector
        hi = lo + stocks_per_sector
        corr[lo:hi, lo:hi] = rho_within
    np.fill_diagonal(corr, 1.0)
    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() < 1e-8:
        corr += np.eye(n_assets) * (1e-8 - eigvals.min())
    return corr


def _get_stress_multiplier(day, stress_list):
    for start, end, mult in stress_list:
        if start <= day < end:
            return mult
    return 1.0


def generate_market_data(config=CONFIG):
    """
    Generate the full synthetic market dataset.

    Returns
    -------
    returns   : pd.DataFrame (T_DAYS x N_ASSETS)
    dates     : pd.DatetimeIndex
    vol_proxy : np.ndarray (T_DAYS,)
    tickers   : list[str]
    stress    : list of (start, end, multiplier)
    """
    T = config["T_DAYS"]
    N = config["N_ASSETS"]
    seed = config["SEED"]
    stress = config["STRESS"]
    omega, alpha, beta = config["GARCH"]["omega"], config["GARCH"]["alpha"], config["GARCH"]["beta"]

    rng = np.random.default_rng(seed)
    corr = _build_correlation_matrix(N)
    L = np.linalg.cholesky(corr)

    tickers = [
        "AAPL", "MSFT", "GOOGL", "NVDA", "META",
        "JPM",  "BAC",  "GS",   "MS",   "WFC",
        "JNJ",  "UNH",  "PFE",  "ABBV", "MRK",
        "XOM",  "CVX",  "COP",  "SLB",  "EOG",
        "AMZN", "TSLA", "HD",   "NKE",  "MCD",
        "CAT",  "DE",   "BA",   "GE",   "HON",
    ]

    sigma2_long = omega / (1.0 - alpha - beta)
    base_eps = np.zeros((T, N))
    sigma2 = np.full((T, N), sigma2_long)
    returns = np.zeros((T, N))

    for t in range(1, T):
        # Base GARCH recursion on unstressed innovations — stays stationary
        sigma2[t] = omega + alpha * base_eps[t - 1] ** 2 + beta * sigma2[t - 1]
        z = rng.standard_normal(N)
        z_corr = L @ z
        # Base innovation (fed back into GARCH)
        base_eps[t] = np.sqrt(sigma2[t]) * z_corr
        # Stress multiplier applied only to output, not to GARCH state
        vol_mult = _get_stress_multiplier(t, stress)
        returns[t] = base_eps[t] * vol_mult

    dates = pd.bdate_range(start="2023-01-03", periods=T, freq="B")
    ret_df = pd.DataFrame(returns, index=dates, columns=tickers)

    vol_proxy = np.zeros(T)
    for t in range(T):
        lo = max(0, t - 20)
        vol_proxy[t] = returns[lo:t + 1].std(axis=0).mean() * np.sqrt(252)

    return ret_df, dates, vol_proxy, tickers, stress