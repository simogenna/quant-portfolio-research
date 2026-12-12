import numpy as np
import pandas as pd
import pytest

from qpr import (
    backtest,
    black_litterman,
    es_historical,
    es_parametric,
    fit_garch,
    implied_returns,
    max_drawdown,
    max_sharpe,
    mean_variance,
    min_variance,
    performance_summary,
    purged_kfold,
    risk_contributions,
    risk_parity,
    simulate_returns,
    var_historical,
    var_parametric,
)
from qpr.risk import simulate_garch


@pytest.fixture(scope="module")
def rets():
    return simulate_returns(n_months=360, seed=1)


@pytest.fixture(scope="module")
def cov(rets):
    return rets.cov().to_numpy() * 12

# ---------- optimisation ----------


def test_weights_long_only_and_fully_invested(rets, cov):
    mu = rets.mean().to_numpy() * 12
    for w in (min_variance(cov), max_sharpe(mu, cov), risk_parity(cov)):
        assert w.sum() == pytest.approx(1.0)
        assert (w >= -1e-12).all()


def test_min_variance_beats_equal_weight(cov):
    w = min_variance(cov)
    ew = np.full(len(cov), 1 / len(cov))
    assert w @ cov @ w <= ew @ cov @ ew


def test_risk_parity_equalises_contributions(cov):
    rc = risk_contributions(risk_parity(cov), cov)
    np.testing.assert_allclose(rc, np.full(len(cov), 1 / len(cov)), atol=1e-6)


def test_black_litterman_without_views_strength_returns_prior(cov):
    w_mkt = np.full(len(cov), 1 / len(cov))
    P = np.eye(len(cov))[:1]
    pi = implied_returns(cov, w_mkt)
    # view equal to the prior: posterior must not move
    res = black_litterman(cov, w_mkt, P, P @ pi)
    np.testing.assert_allclose(res.posterior, pi, atol=1e-12)


def test_black_litterman_view_moves_returns(cov):
    w_mkt = np.full(len(cov), 1 / len(cov))
    P = np.zeros((1, len(cov)))
    P[0, 0], P[0, 2] = 1, -1                      # asset 0 outperforms asset 2
    pi = implied_returns(cov, w_mkt)
    res = black_litterman(cov, w_mkt, P, [P[0] @ pi + 0.05])
    assert (res.posterior[0] - res.posterior[2]) > (pi[0] - pi[2])

# ---------- risk ----------


def test_var_es_ordering_and_normal_case():
    r = np.random.default_rng(0).normal(0, 0.01, 200_000)
    assert var_historical(r) == pytest.approx(0.01645, rel=0.02)
    assert es_historical(r) > var_historical(r)
    assert var_parametric(r) == pytest.approx(var_historical(r), rel=0.02)
    assert es_parametric(r) == pytest.approx(es_historical(r), rel=0.02)


def test_max_drawdown_simple():
    r = pd.Series([0.10, -0.50, 0.20])
    assert max_drawdown(r) == pytest.approx(0.50)


def test_garch_recovers_parameters():
    r = simulate_garch(5000, omega=1e-5, alpha=0.08, beta=0.90, seed=3)
    g = fit_garch(r)
    assert g.alpha == pytest.approx(0.08, abs=0.03)
    assert g.beta == pytest.approx(0.90, abs=0.04)
    f = g.forecast(500)
    assert f[-1] == pytest.approx(g.long_run_vol, rel=0.01)

# ---------- backtest ----------


def test_backtest_equal_weight_no_costs(rets):
    n = rets.shape[1]
    out = backtest(rets, lambda w: np.full(n, 1 / n), lookback=12,
                   rebalance_every=1, cost_bps=0)
    expected = rets.iloc[12:].mean(axis=1)
    np.testing.assert_allclose(out["return"], expected)


def test_costs_reduce_returns(rets):
    cov_fn = lambda w: min_variance(w.cov().to_numpy())
    free = backtest(rets, cov_fn, lookback=60, cost_bps=0)["return"].sum()
    costly = backtest(rets, cov_fn, lookback=60, cost_bps=50)["return"].sum()
    assert costly < free


def test_performance_summary_keys(rets):
    s = performance_summary(rets.iloc[:, 0])
    assert set(s) == {"ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar"}


def test_purged_kfold_no_leakage():
    n, h, e = 100, 3, 2
    for train, test in purged_kfold(n, k=5, label_horizon=h, embargo=e):
        assert not set(train) & set(test)
        lo, hi = test.min(), test.max()
        # no training point whose label reaches into the test block
        assert not any(lo - h <= t < lo for t in train)
        # embargo after the test block
        assert not any(hi < t <= hi + e for t in train)


def test_mean_variance_recovers_market_weights(cov):
    w_mkt = np.array([0.35, 0.08, 0.20, 0.15, 0.05, 0.05, 0.05, 0.07])
    pi = implied_returns(cov, w_mkt, risk_aversion=2.5)
    np.testing.assert_allclose(mean_variance(pi, cov, 2.5), w_mkt, atol=1e-4)


def test_simulated_data_has_volatility_clustering():
    r = simulate_returns(n_months=3000, seed=5)["Global Equity"].to_numpy()
    sq = (r - r.mean()) ** 2
    assert np.corrcoef(sq[1:], sq[:-1])[0, 1] > 0.05
