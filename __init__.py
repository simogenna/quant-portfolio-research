"""Quantitative portfolio research: construction, risk and robust backtesting."""

from qpr.backtest import backtest, performance_summary, purged_kfold
from qpr.data import load_returns, simulate_returns
from qpr.optimization import (
    black_litterman,
    efficient_frontier,
    implied_returns,
    max_sharpe,
    mean_variance,
    min_variance,
    risk_contributions,
    risk_parity,
)
from qpr.risk import (
    es_historical,
    es_parametric,
    fit_garch,
    max_drawdown,
    var_historical,
    var_parametric,
)

__all__ = [
    "backtest",
    "black_litterman",
    "efficient_frontier",
    "es_historical",
    "es_parametric",
    "fit_garch",
    "implied_returns",
    "load_returns",
    "max_drawdown",
    "max_sharpe",
    "mean_variance",
    "min_variance",
    "performance_summary",
    "purged_kfold",
    "risk_contributions",
    "risk_parity",
    "simulate_returns",
    "var_historical",
    "var_parametric",
]
__version__ = "0.1.0"
