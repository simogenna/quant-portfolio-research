"""Risk measures: VaR, Expected Shortfall, drawdowns and GARCH(1,1) volatility.

Losses are reported as positive numbers: a 95% VaR of 0.05 means a loss
of 5% or more is expected with 5% probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


def var_historical(returns, level: float = 0.95) -> float:
    return float(-np.quantile(np.asarray(returns), 1 - level))


def es_historical(returns, level: float = 0.95) -> float:
    r = np.asarray(returns)
    return float(-r[r <= np.quantile(r, 1 - level)].mean())


def var_parametric(returns, level: float = 0.95) -> float:
    r = np.asarray(returns)
    return float(-(r.mean() + norm.ppf(1 - level) * r.std(ddof=1)))


def es_parametric(returns, level: float = 0.95) -> float:
    r = np.asarray(returns)
    z = norm.ppf(1 - level)
    return float(-(r.mean() - r.std(ddof=1) * norm.pdf(z) / (1 - level)))


def drawdowns(returns: pd.Series) -> pd.Series:
    """Drawdown from the running peak of cumulative wealth (<= 0)."""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(-drawdowns(returns).min())


@dataclass
class GARCHResult:
    omega: float
    alpha: float
    beta: float
    mu: float
    cond_vol: np.ndarray

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_vol(self) -> float:
        return float(np.sqrt(self.omega / (1 - self.persistence)))

    def forecast(self, horizon: int) -> np.ndarray:
        """Volatility forecasts for the next `horizon` periods."""
        last_var = self.cond_vol[-1] ** 2
        lr = self.long_run_vol**2
        h = np.arange(1, horizon + 1)
        return np.sqrt(lr + self.persistence ** (h - 1) * (last_var - lr))


def _garch_variance(params, eps):
    omega, alpha, beta = params
    var = np.empty_like(eps)
    var[0] = eps.var()
    for t in range(1, len(eps)):
        var[t] = omega + alpha * eps[t - 1] ** 2 + beta * var[t - 1]
    return var


def fit_garch(returns) -> GARCHResult:
    """Gaussian maximum-likelihood GARCH(1,1) with constant mean."""
    r = np.asarray(returns, dtype=float)
    mu = r.mean()
    eps = r - mu
    v = eps.var()

    def nll(params):
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        var = _garch_variance(params, eps)
        return 0.5 * np.sum(np.log(var) + eps**2 / var)

    x0 = [v * 0.05, 0.08, 0.87]
    res = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-10,
                                                            "fatol": 1e-10})
    omega, alpha, beta = res.x
    vol = np.sqrt(_garch_variance(res.x, eps))
    return GARCHResult(float(omega), float(alpha), float(beta), float(mu), vol)


def simulate_garch(n: int, omega: float, alpha: float, beta: float,
                   seed: int | None = 0) -> np.ndarray:
    """Simulate a GARCH(1,1) series (for tests and examples)."""
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    var = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(var) * rng.standard_normal()
        var = omega + alpha * r[t] ** 2 + beta * var
    return r
