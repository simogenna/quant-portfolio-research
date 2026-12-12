"""Generate the charts and tables shown in the README (simulated data only).

Run from the repository root:  python examples/showcase.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qpr import (
    backtest,
    black_litterman,
    efficient_frontier,
    fit_garch,
    max_sharpe,
    mean_variance,
    min_variance,
    performance_summary,
    risk_contributions,
    risk_parity,
    simulate_returns,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"
DOCS.mkdir(exist_ok=True)
INK, TEAL, ORANGE, GREY, PLUM = "#1f2933", "#2f6f73", "#c06c34", "#9aa5b1", "#6b4c7a"

rets = simulate_returns(n_months=360, seed=0)
assets = list(rets.columns)
mu = rets.mean().to_numpy() * 12
cov = rets.cov().to_numpy() * 12

# 1. Efficient frontier and portfolios ------------------------------------
vols, frontier = efficient_frontier(mu, cov)
ports = {
    "Equal weight": np.full(len(assets), 1 / len(assets)),
    "Min variance": min_variance(cov),
    "Risk parity": risk_parity(cov),
    "Max Sharpe": max_sharpe(mu, cov),
}
colors = dict(zip(ports, [GREY, TEAL, ORANGE, PLUM], strict=True))

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
ax.plot(vols, frontier, color=INK, lw=2, label="Long-only efficient frontier")
ax.scatter(np.sqrt(np.diag(cov)), mu, color=GREY, s=18, zorder=3)
for a, x, y in zip(assets, np.sqrt(np.diag(cov)), mu, strict=True):
    ax.annotate(a, (x, y), fontsize=7, xytext=(4, 2), textcoords="offset points", color=INK)
for name, w in ports.items():
    ax.scatter(np.sqrt(w @ cov @ w), w @ mu, color=colors[name], s=70, zorder=4, label=name)
ax.set_xlabel("Volatility (annual)")
ax.set_ylabel("Expected return (annual)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_title("Efficient frontier (simulated data)", fontsize=10)

# weights vs risk contributions
names = ["Min variance", "Risk parity", "Max Sharpe"]
x = np.arange(len(assets))
for i, name in enumerate(names):
    ax2.barh(x + (i - 1) * 0.27, risk_contributions(ports[name], cov), height=0.27,
             color=colors[name], label=name)
ax2.set_yticks(x, assets, fontsize=8)
ax2.invert_yaxis()
ax2.set_xlabel("Share of portfolio risk")
ax2.spines[["top", "right"]].set_visible(False)
ax2.legend(frameon=False, fontsize=8)
ax2.set_title("Where the risk comes from", fontsize=10)
fig.tight_layout()
fig.savefig(DOCS / "frontier.png", dpi=150)

# 2. Out-of-sample backtest -----------------------------------------------
n = len(assets)
strategies = {
    "Equal weight": lambda w: np.full(n, 1 / n),
    "Min variance": lambda w: min_variance(w.cov().to_numpy()),
    "Risk parity": lambda w: risk_parity(w.cov().to_numpy()),
    "Max Sharpe (estimated)": lambda w: max_sharpe(w.mean().to_numpy(), w.cov().to_numpy()),
}
results = {k: backtest(rets, f, lookback=60, rebalance_every=3, cost_bps=10)
           for k, f in strategies.items()}

fig, ax = plt.subplots(figsize=(9, 4.6))
for (name, res), c in zip(results.items(), [GREY, TEAL, ORANGE, PLUM], strict=True):
    ax.plot((1 + res["return"]).cumprod(), color=c, lw=1.8, label=name)
ax.set_ylabel("Growth of 1 (net of 10 bp costs)")
ax.set_title("Walk-forward backtest on simulated data: 60-month window, quarterly rebalancing",
             fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(DOCS / "backtest.png", dpi=150)

summary = pd.DataFrame({k: performance_summary(v["return"]) for k, v in results.items()}).T
summary["turnover"] = [v["turnover"].sum() / (len(v) / 12) for v in results.values()]
print("Out-of-sample performance")
print(summary.round(3).to_string())

# 3. GARCH volatility ------------------------------------------------------
eq = rets["Global Equity"]
g = fit_garch(eq)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(eq.index, np.abs(eq), color=GREY, lw=0.8, label="|monthly return|")
ax.plot(eq.index, g.cond_vol, color=TEAL, lw=1.8, label="GARCH(1,1) conditional volatility")
ax.axhline(g.long_run_vol, color=ORANGE, ls="--", lw=1.2, label="Long-run volatility")
ax.set_title(f"Simulated Global Equity  |  alpha={g.alpha:.2f}, beta={g.beta:.2f}, "
             f"persistence={g.persistence:.2f}", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(DOCS / "garch.png", dpi=150)

# 4. Black-Litterman --------------------------------------------------------
w_mkt = np.array([0.35, 0.08, 0.20, 0.15, 0.05, 0.05, 0.05, 0.07])
P = np.zeros((2, n))
P[0, assets.index("EM Equity")], P[0, assets.index("Global Equity")] = 1, -1
P[1, assets.index("Gov Bonds")] = 1
bl = black_litterman(cov, w_mkt, P, Q=[0.02, 0.005])
w_bl = mean_variance(bl.posterior, cov)
table = pd.DataFrame({"Market weight": w_mkt, "Implied return": bl.prior,
                      "Posterior return": bl.posterior, "BL weight": w_bl}, index=assets)
print("\nBlack-Litterman: EM beats Global Equity by 2%, Gov Bonds excess return 0.5%")
print((table * 100).round(1).to_string())
print(f"\nGARCH: alpha={g.alpha:.3f} beta={g.beta:.3f} long-run vol={g.long_run_vol:.4f}")
