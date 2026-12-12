"""Portfolio construction: mean-variance, risk parity, Black-Litterman.

All optimisers are long-only and fully invested unless stated otherwise.
Inputs are expected returns `mu` and covariance `cov` in the same units
(e.g. both annualised).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

_FULLY_INVESTED = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)


def _solve(objective, n: int, max_weight: float = 1.0) -> np.ndarray:
    res = minimize(objective, np.full(n, 1.0 / n), method="SLSQP",
                   bounds=[(0.0, max_weight)] * n, constraints=_FULLY_INVESTED,
                   options={"ftol": 1e-12, "maxiter": 500})
    if not res.success:
        raise RuntimeError(f"optimisation failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    """Global minimum-variance portfolio."""
    cov = np.asarray(cov)
    return _solve(lambda w: w @ cov @ w, len(cov), max_weight)


def max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float = 0.0,
               max_weight: float = 1.0) -> np.ndarray:
    """Tangency portfolio: maximum Sharpe ratio."""
    mu, cov = np.asarray(mu), np.asarray(cov)

    def neg_sharpe(w):
        return -(w @ mu - rf) / np.sqrt(w @ cov @ w)

    return _solve(neg_sharpe, len(mu), max_weight)


def mean_variance(mu: np.ndarray, cov: np.ndarray, risk_aversion: float = 2.5,
                  max_weight: float = 1.0) -> np.ndarray:
    """Maximise w'mu - (risk_aversion / 2) w'Sw, long-only and fully invested.

    With Black-Litterman equilibrium returns and no views this recovers the
    market weights, which makes it the natural optimiser for BL.
    """
    mu, cov = np.asarray(mu), np.asarray(cov)
    return _solve(lambda w: -(w @ mu) + 0.5 * risk_aversion * w @ cov @ w, len(mu), max_weight)


def target_return(mu: np.ndarray, cov: np.ndarray, target: float) -> np.ndarray:
    """Minimum-variance portfolio for a given expected return."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    n = len(mu)
    cons = _FULLY_INVESTED + ({"type": "eq", "fun": lambda w: w @ mu - target},)
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0, 1)] * n, constraints=cons, options={"ftol": 1e-12})
    return np.clip(res.x, 0, None) / np.clip(res.x, 0, None).sum()


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, n_points: int = 30):
    """Return arrays (volatility, expected return) along the long-only frontier."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    w_min = min_variance(cov)
    targets = np.linspace(w_min @ mu, mu.max(), n_points)
    vols, rets = [], []
    for t in targets:
        w = target_return(mu, cov, t)
        vols.append(np.sqrt(w @ cov @ w))
        rets.append(w @ mu)
    return np.array(vols), np.array(rets)


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of total portfolio variance coming from each asset (sums to 1)."""
    w, cov = np.asarray(w), np.asarray(cov)
    return w * (cov @ w) / (w @ cov @ w)


def risk_parity(cov: np.ndarray, budget: np.ndarray | None = None) -> np.ndarray:
    """Equal (or budgeted) risk contribution portfolio.

    Solves min 0.5 w'Sw - sum_i b_i log(w_i) over w > 0 and rescales; the
    solution has risk contributions proportional to the budget b
    (Maillard, Roncalli & Teiletche, 2010).
    """
    cov = np.asarray(cov)
    n = len(cov)
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget) / np.sum(budget)

    def obj(y):
        return 0.5 * y @ cov @ y - b @ np.log(y)

    def grad(y):
        return cov @ y - b / y

    res = minimize(obj, np.full(n, 1.0), jac=grad, method="L-BFGS-B",
                   bounds=[(1e-10, None)] * n, options={"ftol": 1e-15, "gtol": 1e-12})
    return res.x / res.x.sum()


@dataclass
class BLResult:
    prior: np.ndarray        # equilibrium returns implied by market weights
    posterior: np.ndarray    # returns after blending in the views
    cov: np.ndarray          # posterior covariance of returns


def implied_returns(cov: np.ndarray, w_mkt: np.ndarray, risk_aversion: float = 2.5,
                    rf: float = 0.0) -> np.ndarray:
    """Reverse optimisation: returns that make `w_mkt` optimal."""
    return rf + risk_aversion * np.asarray(cov) @ np.asarray(w_mkt)


def black_litterman(cov: np.ndarray, w_mkt: np.ndarray, P: np.ndarray, Q: np.ndarray,
                    omega: np.ndarray | None = None, tau: float = 0.05,
                    risk_aversion: float = 2.5, rf: float = 0.0) -> BLResult:
    """Black-Litterman posterior (He & Litterman, 1999 formulation).

    P: (k, n) pick matrix, one row per view; Q: (k,) view returns.
    omega: (k, k) view uncertainty; default is diag(P tau S P'), i.e.
    views as uncertain as the prior.
    """
    cov, P, Q = np.asarray(cov), np.atleast_2d(P), np.asarray(Q, dtype=float)
    pi = implied_returns(cov, w_mkt, risk_aversion, rf)
    ts = tau * cov
    if omega is None:
        omega = np.diag(np.diag(P @ ts @ P.T))
    middle = np.linalg.inv(P @ ts @ P.T + omega)
    posterior = pi + ts @ P.T @ middle @ (Q - P @ pi)
    post_cov = cov + ts - ts @ P.T @ middle @ P @ ts
    return BLResult(prior=pi, posterior=posterior, cov=post_cov)
