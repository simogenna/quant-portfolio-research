# Quant Portfolio Research

![tests](https://github.com/simogenna/quant-portfolio-research/actions/workflows/tests.yml/badge.svg)

Portfolio construction, risk modelling and robust backtesting for a multi-asset
investor: the toolkit behind a strategic and tactical asset allocation process.

## Modules

| Module | What it does |
|---|---|
| `qpr.data` | Simulated multi-asset returns with fat tails and volatility clustering; CSV loader for real data |
| `qpr.optimization` | Minimum variance, maximum Sharpe, mean-variance utility, efficient frontier, risk parity, Black-Litterman |
| `qpr.risk` | Historical and parametric VaR and Expected Shortfall, drawdowns, GARCH(1,1) by maximum likelihood |
| `qpr.backtest` | Walk-forward backtest with drifting weights and transaction costs; purged k-fold cross-validation |

```bash
pip install -e ".[dev]"
pytest -q                      # 14 tests
python examples/showcase.py    # charts and tables below
```

## 1. Portfolio construction

![Frontier](docs/frontier.png)

The left panel shows the long-only frontier of an eight-asset universe and four
portfolios. The right panel shows why weights alone are misleading: the minimum-variance
portfolio takes 75% of its risk from government bonds, the max-Sharpe portfolio more than
60% from global equity, while risk parity spreads risk evenly by construction
(Maillard, Roncalli & Teiletche, 2010).

## 2. Black-Litterman

Equilibrium returns are reverse-engineered from market weights, then blended with
investor views in proportion to their confidence (He & Litterman, 1999). Optimising the
posterior with mean-variance utility gives back the market portfolio when there are no
views, so every change in weights traces back to a view.

Two views: EM equity beats global equity by 2%, government bonds earn a 0.5% excess return.

| Asset | Market weight | Implied return | Posterior return | BL weight |
|---|---|---|---|---|
| Global Equity | 35.0% | 2.2% | 2.2% | 11.1% |
| EM Equity | 8.0% | 3.0% | 3.6% | 28.3% |
| Gov Bonds | 20.0% | 0.2% | 0.3% | 25.6% |
| IG Credit | 15.0% | 0.6% | 0.8% | 14.7% |
| HY Credit | 5.0% | 1.3% | 1.5% | 2.2% |
| Commodities | 5.0% | 1.2% | 1.4% | 2.6% |
| Gold | 5.0% | 0.8% | 1.1% | 6.2% |
| REITs | 7.0% | 2.6% | 2.9% | 9.5% |

A relative view of just over one percentage point moves 20 points of weight from global to
emerging equity. In practice the view confidence (Ω) and position limits matter as much as
the views themselves.

## 3. Out-of-sample backtest

![Backtest](docs/backtest.png)

Weights are re-estimated every quarter on the previous 60 months only, drift with returns
between rebalances and pay 10 bp on turnover.

| Strategy | Return | Volatility | Sharpe | Max drawdown | Annual turnover |
|---|---|---|---|---|---|
| Equal weight | 2.9% | 8.4% | 0.34 | 37.3% | 0.20 |
| Min variance | 2.5% | 4.7% | 0.52 | 13.6% | 0.45 |
| Risk parity | 2.6% | 6.3% | 0.41 | 25.9% | 0.27 |
| Max Sharpe (estimated) | 4.3% | 7.4% | 0.58 | 26.3% | 1.39 |

**Read with care.** The simulated returns have constant expected values, so estimating
means from past data works better here than in real markets. On historical data, DeMiguel,
Garlappi & Uppal (2009) find that estimated mean-variance portfolios rarely beat equal
weight out of sample; the robust result is the lower drawdown of minimum variance and risk
parity. Max Sharpe also trades about seven times as much as equal weight.

## 4. Volatility and tail risk

![GARCH](docs/garch.png)

GARCH(1,1) estimated by maximum likelihood captures volatility clustering: after a shock,
conditional volatility jumps and decays towards its long-run level at a speed set by the
persistence α + β. Volatility forecasts feed position sizing and VaR. `qpr.risk` also
compares historical and normal VaR and Expected Shortfall: with fat-tailed returns the
normal model understates tail losses.

## 5. Robust validation

`purged_kfold` splits a time series into contiguous folds, removes training observations
whose labels overlap the test period, and adds an embargo after it (López de Prado, 2018).
Without purging, a model trained on overlapping returns leaks future information and looks
better in validation than it will be in production.

## Data

Simulated data by default, so every number is reproducible. To use real data, pass a CSV
of monthly returns to `qpr.load_returns`. See [`data/README.md`](data/README.md).

## References

- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal Versus Naive Diversification.
  *Review of Financial Studies*, 22(5).
- He, G. & Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios.
  Goldman Sachs Investment Management Research.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Maillard, S., Roncalli, T. & Teiletche, J. (2010). The Properties of Equally Weighted
  Risk Contribution Portfolios. *Journal of Portfolio Management*, 36(4).
- Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity.
  *Journal of Econometrics*, 31(3).

## Author

**Simone Genna**, Investment Analyst, Private Markets & Quant ·
[LinkedIn](https://www.linkedin.com/in/simone-genna)

