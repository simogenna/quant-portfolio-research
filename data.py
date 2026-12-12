"""Multi-asset return data.

`simulate_returns` produces monthly returns for a representative
multi-asset universe with fat tails (Student-t shocks) and realistic
correlations, so every result in the repository can be reproduced
without proprietary data. `load_returns` reads real data from a CSV
(dates in the first column, one column per asset).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# annual expected return, annual volatility
ASSETS: dict[str, tuple[float, float]] = {
    "Global Equity": (0.075, 0.16),
    "EM Equity": (0.085, 0.22),
    "Gov Bonds": (0.030, 0.06),
    "IG Credit": (0.040, 0.07),
    "HY Credit": (0.055, 0.10),
    "Commodities": (0.040, 0.18),
    "Gold": (0.040, 0.15),
    "REITs": (0.065, 0.19),
}

_CORR = np.array([
    #  GE    EM    Gov   IG    HY    Cmd   Gold  REIT
    [1.00, 0.80, -0.10, 0.25, 0.65, 0.35, 0.05, 0.70],
    [0.80, 1.00, -0.05, 0.25, 0.60, 0.45, 0.15, 0.60],
    [-0.10, -0.05, 1.00, 0.70, 0.10, -0.10, 0.30, 0.10],
    [0.25, 0.25, 0.70, 1.00, 0.55, 0.05, 0.25, 0.35],
    [0.65, 0.60, 0.10, 0.55, 1.00, 0.35, 0.10, 0.60],
    [0.35, 0.45, -0.10, 0.05, 0.35, 1.00, 0.35, 0.30],
    [0.05, 0.15, 0.30, 0.25, 0.10, 0.35, 1.00, 0.10],
    [0.70, 0.60, 0.10, 0.35, 0.60, 0.30, 0.10, 1.00],
])


def simulate_returns(n_months: int = 360, dof: float = 6.0, garch: tuple[float, float] = (0.12, 0.83),
                     seed: int | None = 0) -> pd.DataFrame:
    """Monthly returns with Student-t shocks and common volatility clustering.

    A GARCH(1,1) multiplier, driven by the equity shock, scales the
    volatility of every asset, so calm and turbulent periods alternate as
    in real markets. Unconditional volatilities match `ASSETS`.
    Set garch=(0, 0) for constant volatility.
    """
    rng = np.random.default_rng(seed)
    mu = np.array([v[0] for v in ASSETS.values()]) / 12
    vol = np.array([v[1] for v in ASSETS.values()]) / np.sqrt(12)
    chol = np.linalg.cholesky(_CORR)
    # multivariate t: normal / sqrt(chi2 / dof), rescaled to unit variance
    z = rng.standard_normal((n_months, len(mu))) @ chol.T
    w = np.sqrt(rng.chisquare(dof, (n_months, 1)) / dof)
    shocks = z / w * np.sqrt((dof - 2) / dof)
    a, b = garch
    m2 = np.ones(n_months)  # variance multiplier, long-run mean 1
    for t in range(1, n_months):
        m2[t] = (1 - a - b) + a * m2[t - 1] * shocks[t - 1, 0] ** 2 + b * m2[t - 1]
    dates = pd.date_range("1996-01-31", periods=n_months, freq="ME")
    return pd.DataFrame(mu + shocks * np.sqrt(m2)[:, None] * vol, index=dates,
                        columns=list(ASSETS))


def load_returns(path: str | Path) -> pd.DataFrame:
    """Load a CSV of returns (decimal, not %), dates in the first column."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.abs().mean().mean() > 1:
        raise ValueError("returns look like percentages: divide by 100 first")
    return df.sort_index().dropna()
