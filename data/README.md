# Data

Results in this repository use **simulated data** (`qpr.simulate_returns`) so that
every number can be reproduced. No proprietary or client data is used.

To run the same analysis on real markets, save monthly total returns as a CSV
(dates in the first column, one column per asset, decimals not percentages) and load it
with `qpr.load_returns("data/raw/returns.csv")`.

Free sources:
- Kenneth French Data Library: equity factor and portfolio returns
- FRED: interest rates and bond index yields
- MSCI and FTSE index factsheets: index-level monthly returns

Raw downloads go in `data/raw/`, which is git-ignored.
