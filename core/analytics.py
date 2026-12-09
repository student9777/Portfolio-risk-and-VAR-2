"""Historical statistics, GBM calibration and chart-ready series."""
import numpy as np
import pandas as pd
from .gbm import TRADING_DAYS
from .risk import max_drawdown


def window(df, years):
    if years:
        cut = df["Date"].iloc[-1] - pd.Timedelta(days=int(float(years) * 365.25))
        w = df[df["Date"] >= cut]
        if 30 <= len(w) < len(df):
            return w, float(years)
    return df, None


def analyze(df, years=None):
    """Stats over the estimation window. Calibration: sigma = sd(log r)*sqrt(252),
    mu = mean(log r)*252 + sigma^2/2  (so that E[S_T] = S0*exp(mu*T))."""
    df, win = window(df, years)
    c = df["Close"]
    log_r = np.log(c / c.shift(1)).dropna()
    simple = c.pct_change().dropna()
    sig = float(log_r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    mu = float(log_r.mean() * TRADING_DAYS + 0.5 * sig ** 2)
    sd = float(simple.std(ddof=1))
    ann_ret = float(simple.mean() * TRADING_DAYS)
    return {
        "n_returns": int(len(simple)), "window_years": win, "window_rows": int(len(df)),
        "avg_daily_return": float(simple.mean()), "annualized_return": ann_ret,
        "daily_volatility": sd, "annualized_volatility": sig,
        "gbm_mu": mu, "gbm_sigma": sig,
        "sharpe_like": float(ann_ret / (sd * np.sqrt(TRADING_DAYS))) if sd > 0 else None,
        "skew": float(simple.skew()), "excess_kurtosis": float(simple.kurt()),
        "best_day": float(simple.max()), "worst_day": float(simple.min()),
        "max_drawdown": max_drawdown(c.values),
        "min_close": float(c.min()), "max_close": float(c.max()), "mean_close": float(c.mean()),
        "last_close": float(c.iloc[-1]), "total_return": float(c.iloc[-1] / c.iloc[0] - 1),
    }


def to_bars(df, tf):
    d = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
    if tf == "1D":
        return d
    g = d.resample("W-FRI" if tf == "1W" else "ME")
    return g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])


def future_dates(last, tf, n):
    out, cur = [pd.Timestamp(last)], pd.Timestamp(last)
    for _ in range(n):
        if tf == "1D":
            cur = cur + pd.offsets.BDay(1)
        elif tf == "1W":
            cur = cur + pd.Timedelta(days=7)
        else:
            cur = cur + pd.offsets.MonthEnd(1)
        out.append(cur)
    return [t.strftime("%Y-%m-%d") for t in out]


def _col(s, nd=4):
    return [None if pd.isna(v) else round(float(v), nd) for v in s]


def bars_payload(bars, limit=0):
    if limit and len(bars) > limit:
        bars = bars.iloc[-limit:]
    has_ohlc = bool(bars["High"].notna().any() and ((bars["High"] - bars["Low"]).abs() > 0).mean() > 0.5)
    return {"dates": [t.strftime("%Y-%m-%d") for t in bars.index], "open": _col(bars["Open"]),
            "high": _col(bars["High"]), "low": _col(bars["Low"]), "close": _col(bars["Close"]),
            "volume": _col(bars["Volume"], 0), "has_ohlc": has_ohlc}


def insight_series(df, years=None, max_points=700):
    """Return histogram, rolling volatility and drawdown (underwater) for the analysis tab."""
    df, _ = window(df, years)
    c = df["Close"]
    r = c.pct_change().dropna()
    lo, hi = np.percentile(r, [0.5, 99.5])
    counts, edges = np.histogram(r.clip(lo, hi) * 100, bins=40)
    mu, sd = float(r.mean() * 100), float(r.std(ddof=1) * 100)
    centers = (edges[:-1] + edges[1:]) / 2
    w = edges[1] - edges[0]
    normal = (len(r) * w / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((centers - mu) / sd) ** 2)) if sd > 0 else np.zeros_like(centers)
    logr = np.log(c / c.shift(1))
    rv = (logr.rolling(21).std(ddof=1) * np.sqrt(TRADING_DAYS) * 100)
    dd = (c / c.cummax() - 1) * 100
    step = max(1, len(df) // max_points)
    idx = slice(None, None, step)
    dates = df["Date"].dt.strftime("%Y-%m-%d")
    return {"hist": {"edges": edges.round(4).tolist(), "counts": counts.tolist(), "normal": normal.round(3).tolist()},
            "rolling_vol": {"dates": dates.iloc[idx].tolist(), "values": _col(rv.iloc[idx], 3)},
            "drawdown": {"dates": dates.iloc[idx].tolist(), "values": _col(dd.iloc[idx], 3)}}
