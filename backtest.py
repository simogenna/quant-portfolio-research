"""Walk-forward backtesting and purged cross-validation.

The backtest re-estimates weights on a rolling window using only past
data, rebalances on a fixed schedule and charges transaction costs on
turnover. Weights drift with returns between rebalances.

`purged_kfold` implements the purging and embargo of Lopez de Prado
(2018, Advances in Financial Machine Learning, ch. 7) for time-series
models whose labels overlap in time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import pairwise

import numpy as np
import pandas as pd

WeightFn = Callable[[pd.DataFrame], np.ndarray]


def backtest(returns: pd.DataFrame, weight_fn: WeightFn, lookback: int = 60,
             rebalance_every: int = 3, cost_bps: float = 10.0) -> pd.DataFrame:
    """Simulate a strategy out of sample.

    weight_fn receives the last `lookback` rows of returns and returns
    target weights. Returns a DataFrame with the net portfolio return and
    the turnover at each date.
    """
    r = returns.to_numpy()
    n_obs, n_assets = r.shape
    if n_obs <= lookback:
        raise ValueError("not enough data for the lookback window")
    w = np.zeros(n_assets)
    rows = []
    for t in range(lookback, n_obs):
        turnover = 0.0
        if (t - lookback) % rebalance_every == 0:
            target = np.asarray(weight_fn(returns.iloc[t - lookback:t]))
            turnover = float(np.abs(target - w).sum())
            w = target
        gross = float(w @ r[t])
        net = gross - turnover * cost_bps / 1e4
        rows.append((returns.index[t], net, turnover))
        w = w * (1 + r[t]) / (1 + gross)  # drift
    out = pd.DataFrame(rows, columns=["date", "return", "turnover"]).set_index("date")
    return out


def performance_summary(returns: pd.Series, periods_per_year: int = 12) -> dict[str, float]:
    """Annualised return, volatility, Sharpe (rf = 0), max drawdown, Calmar."""
    r = pd.Series(returns)
    ann_ret = float((1 + r).prod() ** (periods_per_year / len(r)) - 1)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    wealth = (1 + r).cumprod()
    mdd = float(-(wealth / wealth.cummax() - 1).min())
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol else np.nan,
        "max_drawdown": mdd,
        "calmar": ann_ret / mdd if mdd else np.nan,
    }


def purged_kfold(n: int, k: int = 5, label_horizon: int = 0,
                 embargo: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) for contiguous folds with purging and embargo.

    label_horizon: periods spanned by each label (a label at t uses data up
    to t + label_horizon); training points whose label overlaps the test
    block are purged. embargo: extra periods dropped after the test block.
    """
    if k < 2 or n < k:
        raise ValueError("need 2 <= k <= n")
    bounds = np.linspace(0, n, k + 1).astype(int)
    idx = np.arange(n)
    for start, stop in pairwise(bounds):
        test = idx[start:stop]
        before = idx[: max(0, start - label_horizon)]
        after = idx[min(n, stop + embargo):]
        yield np.concatenate([before, after]), test
