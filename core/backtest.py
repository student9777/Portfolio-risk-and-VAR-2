"""Walk-forward coverage backtest: how often does the realised price land inside the model's range?

At each origin t, GBM is calibrated on the previous `window` returns only (no look-ahead); the model's
quantiles for t+horizon are closed-form (identical distribution to what the Monte Carlo samples).
"""
import numpy as np
from statistics import NormalDist
from .gbm import TRADING_DAYS

LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)


def coverage_backtest(close, dates, horizon=21, window=756, step=5, max_points=150):
    close = np.asarray(close, float)
    n = len(close)
    if horizon < 1 or window < 30 or step < 1:
        raise ValueError("Invalid backtest settings.")
    if n < window + horizon + 20:
        raise ValueError(f"Not enough history: need {window + horizon + 20} daily rows, have {n}.")
    logr = np.diff(np.log(close))
    T, z = horizon / TRADING_DAYS, np.array([NormalDist().inv_cdf(l) for l in LEVELS])
    below = dict.fromkeys(LEVELS, 0)
    widths, rows = [], []
    for t in range(window, n - horizon, step):
        r = logr[t - window:t]
        sig = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        center = np.log(close[t]) + r.mean() * TRADING_DAYS * T       # = log S_t + (mu - sigma^2/2) T
        q = np.exp(center + sig * np.sqrt(T) * z)
        real = close[t + horizon]
        for l, qv in zip(LEVELS, q):
            below[l] += real <= qv
        widths.append((q[4] - q[0]) / close[t])
        rows.append((str(dates[t + horizon])[:10], float(real), float(q[0]), float(q[2]), float(q[4])))
    tests = len(rows)
    emp = {l: below[l] / tests for l in LEVELS}
    keep = np.linspace(0, tests - 1, min(max_points, tests)).astype(int)
    return {"n_tests": tests, "horizon": horizon, "window": window,
            "coverage_90": emp[0.95] - emp[0.05], "coverage_50": emp[0.75] - emp[0.25],
            "avg_width_pct": float(np.mean(widths) * 100),
            "calibration": [{"nominal": l, "empirical": emp[l]} for l in LEVELS],
            "series": [dict(zip(("date", "real", "p5", "p50", "p95"), rows[i])) for i in keep]}
