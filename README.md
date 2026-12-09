# Driftline - stock scenario lab

A fintech-style dashboard for **stock analysis, Monte Carlo simulation, GBM forecasting, interactive charts and risk analysis**.
Python/Flask backend (all maths in NumPy/pandas) + a dependency-free frontend (custom canvas charts, works fully offline).

> Forecast ranges are hypothetical model scenarios, **not predictions or investment advice**.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # open http://127.0.0.1:5000
pip install -r requirements-dev.txt                    # only needed to run the tests (SciPy reference distributions)
python -W ignore -m unittest discover -s tests -v      # 53 tests (21 single-asset + 32 portfolio)
```

## Features
| Page | What it does |
|---|---|
| **Overview** | 20 PSX stocks (2008-2026 daily history bundled): price, 1D/1M/1Y change, sparkline, sector filter, sorting |
| **Analysis** | Line/candlestick chart, SMA 20/50, volume, 1D/1W/1M frames, 1Y-All periods; return, volatility, GBM mu/sigma, drawdown, skew, kurtosis; return histogram vs normal curve, rolling volatility, drawdown chart |
| **Simulator** | GBM Monte Carlo (100-10,000 paths), fan chart (5-95%, 25-75%, median, sample paths), scenario cards, final-price distribution, summary table, seed, mu/sigma/start overrides, CSV export |
| **Risk** | Probability of loss, VaR and Expected Shortfall (95/99%), simulated max drawdown, probability of reaching a target price |
| **Backtest** | Walk-forward test: how often the real price landed inside the predicted 5-95% range (no look-ahead) |

Also: upload your own CSV (`Date, Close` required; `Open, High, Low, Volume` optional; max 2 MB), light/dark theme, mobile layout.

## Portfolio Risk & Value-at-Risk Simulator (multi-asset module)
Six extra pages (left menu, "Portfolio" section) turn Driftline into a multi-asset risk simulator. Single-asset pages above are unchanged.

| Page | Content |
|---|---|
| **Portfolio** | Select 2-10 PSX stocks; weights (%) or amounts (PKR); validation; allocation; buy-and-hold vs periodic rebalancing (weekly/monthly/quarterly/daily); historical performance; data-quality and provenance panel |
| **Matrices** | Correlation heatmap, annualised covariance matrix, per-asset statistics |
| **Monte Carlo** | Correlated GBM (1k-10k paths, 1W-1Y horizon, optional seed): portfolio fan chart, per-asset price fans, return distribution, **correlated Brownian motion** paths for any two assets, target vs simulated correlation |
| **VaR / ES** | VaR and Expected Shortfall at 95% and 99% (in % of value **and** PKR), probability of loss, expected return, volatility, max drawdown, risk contribution (volatility share and ES share), CSV and printable-HTML report download |
| **VaR test** | Walk-forward backtest, no look-ahead: exceptions, coverage rate, Kupiec POF and Christoffersen tests; historical-simulation benchmark |
| **Method** | Formulas and assumptions |

### Mathematics added
* Correlated Brownian motion: `dW = L Z sqrt(dt)`, `L L' = rho` (Cholesky of the estimated correlation matrix); a non-positive-definite matrix is repaired by eigenvalue clipping and the repair is reported.
* Multi-asset GBM: `S_i(t+dt) = S_i(t) exp[(mu_i - sigma_i^2/2) dt + sigma_i dW_i]`, exact discretisation, dt = 1/252.
* Portfolio value: buy-and-hold `V_t = sum n_i S_i(t)`; or weights reset to target every m days. Per-asset P&L attribution sums exactly to portfolio P&L.
* VaR/ES: quantile / tail mean of simulated horizon returns; reported as % of starting value and in PKR (positive = loss). ES contributions = mean asset P&L in the tail scenarios (sum exactly to portfolio ES). Volatility contributions use the Euler decomposition `w_i (Sigma w)_i / w'Sigma w`.
* Backtest: for day t, calibrate only on days before t, forecast 1-day VaR with the same correlated-GBM Monte Carlo (common random numbers, fixed seed), compare with the realised portfolio return of day t.

### Data handling (important)
The bundled closes are **not split/bonus-adjusted** (e.g. MARI shows a +8,665% one-day "return" on 2010-02-22). The portfolio module therefore: computes returns per asset, aligns on common dates by inner join (no forward-filling), removes days where any asset moves more than 25% (adjustable), and removes days when every asset is unchanged (holidays stored as flat rows). Every removal is listed in the UI. The existing single-asset pages still use the raw closes, so their statistics for tickers with such jumps (e.g. MARI, ABL, AKBL, BAFL, MEBL, LUCK) are distorted; prefer the portfolio pages for those.
Provenance of the bundled database is not verified. The `Demo series` and all simulated paths are synthetic.

### Reports
`POST /api/portfolio/report` with `"format": "csv"|"html"`. The HTML report is self-contained; use the browser's Print -> Save as PDF.

### API
`POST /api/portfolio/analyze | simulate | backtest | report`. Body: `tickers`, `mode` (`weights`|`amounts`), `values`, `total_value`, `rebalance`, `window_years`, `n_sims`, `horizon_days`, `seed`. Errors are JSON `{"error": ...}` with HTTP 400.

### Deployment (Vercel)
`vercel.json` routes everything to `app.py` (`@vercel/python`) and bundles `static/` and `data/`. SciPy is **not** a runtime dependency (only tests), to stay under Vercel's function-size limit. On a read-only filesystem CSV uploads fall back to the OS temp dir (they do not persist across serverless invocations). Not verified on a live Vercel deployment from the development sandbox.

## Mathematics (single-asset)
* GBM (exact discretisation): `S(t+dt) = S(t)·exp[(mu - sigma^2/2)·dt + sigma·sqrt(dt)·Z]`, `Z ~ N(0,1)`; mu, sigma annualised; dt = 1/252 (day), 5/252 (week), 21/252 (month).
* Calibration: `sigma = sd(log returns)·sqrt(252)`, `mu = mean(log returns)·252 + sigma^2/2`, so that `E[S_T] = S0·exp(mu·T)`.
* VaR = -(100-c)th percentile of simulated returns; Expected Shortfall = mean loss at or beyond VaR; both reported as % of start price and per share.
* Max drawdown = largest peak-to-trough fall, computed on history and on every simulated path.
* The tests check the simulator against closed-form moments (mean, median, log-variance), VaR/probability of loss against the exact lognormal quantile, calibration recovery, time-step independence, drawdown on hand-computed paths, and that the backtest covers ~90% on data that really is GBM.

## Layout
```
app.py            Flask API + static hosting        core/gbm.py, montecarlo.py, risk.py, analytics.py, backtest.py
data/store.py     SQLite access, CSV cleaning       data/market.db  (daily_bars)     data/stocks.json
static/           index.html, css/style.css, js/app.js, js/charts.js (chart engine)
portfolio_api.py  multi-asset endpoints      core/portfolio.py, corrgbm.py, portfolio_risk.py, var_backtest.py
manage.py         status | sync | import-db         tests/test_core.py, tests/test_portfolio.py
```
API: `GET /api/meta, /api/watchlist, /api/dataset, /api/backtest` · `POST /api/simulate, /api/export, /api/upload`.

## Data
`python manage.py status` shows coverage. `python manage.py sync` (needs `pip install yfinance` and internet) merges newer history; history only grows, nothing is deleted. Add stocks by editing `data/stocks.json`.
Caveats: the bundled history contains weekday rows where the price did not change (about 12% zero-return days for some stocks, likely market holidays), which makes estimated volatility slightly low. The `Demo series` is synthetic.

## Limits of the model
Constant drift and volatility, normal log-returns, no jumps, dividends, costs or liquidity. Real returns have fatter tails, so real outcomes will escape the 5-95% range more often than 10% of the time in turbulent periods.
