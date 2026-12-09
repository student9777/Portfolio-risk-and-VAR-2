"""Multi-asset data preparation, allocation parsing and covariance estimation.

Data policy (documented, applied identically everywhere):
  1. Returns are computed on each asset's OWN price series first, then dates are aligned by INNER JOIN
     (a date is kept only if every selected asset has a valid return). No forward-filling of missing data.
  2. Dates where any asset moves more than `max_abs_return` in one day are removed: the bundled closes are not
     split/bonus-adjusted, so such jumps are corporate-action / data artefacts, not market risk.
  3. Dates where EVERY asset is exactly unchanged are removed (market holidays stored as flat weekday rows).
Everything is reported back to the user (see `report`).
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
MAX_ASSETS = 10
REBALANCE = {"none": 0, "daily": 1, "weekly": 5, "monthly": 21, "quarterly": 63}
MIN_OBS = 60


class PortfolioError(ValueError):
    """User-facing portfolio input / data problem."""


def prepare_returns(frames, window_years=None, max_abs_return=0.25, drop_flat_days=True):
    """frames: {ticker: DataFrame[Date, Close]}. Returns (simple_returns DataFrame, report dict)."""
    if not frames:
        raise PortfolioError("Select at least one asset.")
    if not 0 < max_abs_return <= 1:
        raise PortfolioError("Jump filter threshold must be in (0, 1].")
    series = {t: df.drop_duplicates("Date", keep="last").set_index("Date")["Close"].astype(float).sort_index() for t, df in frames.items()}
    union = sorted(set().union(*[set(s.index) for s in series.values()]))
    # Reindex every asset to the union of dates, THEN take returns: a return that would span a date missing for
    # that asset becomes NaN (and is dropped), so all assets in a row always share the same 1-trading-day horizon.
    R = pd.DataFrame({t: s.reindex(union).pct_change(fill_method=None) for t, s in series.items()})
    rep = {"rows_before_alignment": int(len(R)),
           "first_dates": {t: str(s.index[0].date()) for t, s in series.items()}}
    R = R.replace([np.inf, -np.inf], np.nan).dropna(how="any")           # inner join, no forward fill
    rep["rows_after_alignment"] = int(len(R))
    rep["rows_dropped_missing"] = rep["rows_before_alignment"] - rep["rows_after_alignment"] - 1   # -1: first row has no return
    if len(R) == 0:
        raise PortfolioError("The selected assets share no common trading dates.")
    if window_years:
        R = R[R.index >= R.index[-1] - pd.Timedelta(days=int(float(window_years) * 365.25))]
    big = R.abs() > max_abs_return
    flagged = big.any(axis=1)
    rep["jump_days_removed"] = int(flagged.sum())
    rep["jump_examples"] = [{"date": str(d.date()), "ticker": c, "return_pct": round(float(R.at[d, c]) * 100, 1)}
                            for d in R.index[flagged][:12] for c in R.columns[big.loc[d].values][:1]]
    R = R[~flagged]
    flat = (R == 0).all(axis=1)
    rep["flat_days_removed"] = int(flat.sum()) if drop_flat_days else 0
    if drop_flat_days:
        R = R[~flat]
    rep.update({"n_obs": int(len(R)), "max_abs_return": max_abs_return, "drop_flat_days": bool(drop_flat_days)})
    if len(R) < max(MIN_OBS, 3 * len(R.columns)):
        raise PortfolioError(f"Only {len(R)} usable common observations remain; need at least {max(MIN_OBS, 3 * len(R.columns))}. "
                             "Choose a longer window or assets with more shared history.")
    rep["first_date"], rep["last_date"] = str(R.index[0].date()), str(R.index[-1].date())
    return R, rep


def parse_allocation(tickers, mode, values, total_value=None):
    """Validate user allocation. mode='weights' (percent, must total 100) or 'amounts' (currency, each > 0).
    Returns (w, V0): w sums to 1, V0 = portfolio value. Long-only by design."""
    if not isinstance(tickers, (list, tuple)) or not tickers:
        raise PortfolioError("Select at least one asset.")
    if len(set(tickers)) != len(tickers):
        raise PortfolioError("Each asset can only be selected once.")
    if len(tickers) > MAX_ASSETS:
        raise PortfolioError(f"At most {MAX_ASSETS} assets can be combined.")
    if not isinstance(values, (list, tuple)) or len(values) != len(tickers):
        raise PortfolioError("Provide one weight/amount per selected asset.")
    try:
        v = np.array([float(x) for x in values], dtype=float)
    except (TypeError, ValueError):
        raise PortfolioError("Weights and amounts must be numbers.")
    if not np.all(np.isfinite(v)):
        raise PortfolioError("Weights and amounts must be finite numbers.")
    if np.any(v < 0):
        raise PortfolioError("Negative positions are not supported (long-only portfolio).")
    if v.sum() <= 0:
        raise PortfolioError("At least one position must be greater than zero.")
    if mode == "weights":
        if abs(v.sum() - 100) > 0.01:
            raise PortfolioError(f"Weights must total 100% (currently {v.sum():.2f}%).")
        V0 = float(total_value) if total_value not in (None, "") else 1_000_000.0
        if not np.isfinite(V0) or V0 <= 0:
            raise PortfolioError("Portfolio value must be a positive number.")
        return v / v.sum(), V0
    if mode == "amounts":
        return v / v.sum(), float(v.sum())
    raise PortfolioError("Allocation mode must be 'weights' or 'amounts'.")


def estimate(R):
    """Estimate daily log-return mean, annualised covariance/correlation and GBM parameters from simple returns."""
    L = np.log1p(R.values)
    k = L.shape[1]
    mean_d = L.mean(axis=0)
    cov_d = np.atleast_2d(np.cov(L, rowvar=False, ddof=1))
    sd_d = np.sqrt(np.diag(cov_d))
    if np.any(sd_d <= 0):
        raise PortfolioError("An asset has zero variance over the selected window; it cannot be simulated.")
    corr = cov_d / np.outer(sd_d, sd_d)
    np.fill_diagonal(corr, 1.0)
    sigma = sd_d * np.sqrt(TRADING_DAYS)
    return {"tickers": list(R.columns), "mean_daily_log": mean_d, "cov_daily": cov_d, "cov_annual": cov_d * TRADING_DAYS,
            "corr": corr, "sigma": sigma, "mu": mean_d * TRADING_DAYS + 0.5 * sigma ** 2, "k": k}


def analytic_portfolio_vol(w, cov_annual):
    """sqrt(w' Sigma w), annualised, constant weights (log-return covariance)."""
    return float(np.sqrt(w @ cov_annual @ w))


def vol_contributions(w, cov_annual):
    """Euler decomposition of portfolio volatility: RC_i = w_i (Sigma w)_i / sigma_p^2 (sums to 1)."""
    sw = cov_annual @ w
    var = float(w @ sw)
    return (w * sw / var) if var > 0 else np.full(len(w), np.nan)
