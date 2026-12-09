"""Risk measures. VaR / ES are POSITIVE loss fractions (0.12 = 12% of the starting price)."""
import numpy as np


def value_at_risk(returns, confidence):
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    return float(-np.percentile(returns, (1 - confidence) * 100))


def expected_shortfall(returns, confidence):
    r = np.asarray(returns, dtype=float)
    cut = np.percentile(r, (1 - confidence) * 100)
    return float(-r[r <= cut].mean())


def max_drawdown(prices):
    """Largest peak-to-trough fall of one price series (positive fraction)."""
    c = np.asarray(prices, dtype=float)
    c = c[np.isfinite(c)]
    if len(c) < 2:
        return 0.0
    return float(np.max(1 - c / np.maximum.accumulate(c)))


def path_drawdowns(paths):
    """Max drawdown of every simulated path (vectorised)."""
    return (1 - paths / np.maximum.accumulate(paths, axis=1)).max(axis=1)


def report(paths, s0, target=None):
    final = paths[:, -1]
    ret = final / s0 - 1
    dd = path_drawdowns(paths)
    out = {"prob_loss": float(np.mean(final < s0)), "expected_return_pct": float(ret.mean() * 100),
           "dd_median_pct": float(np.median(dd) * 100), "dd_p95_pct": float(np.percentile(dd, 95) * 100),
           "levels": {}}
    for c in (0.95, 0.99):
        v, e = value_at_risk(ret, c), expected_shortfall(ret, c)
        out["levels"][str(int(round(c * 100)))] = {"var_pct": v * 100, "var_amount": v * s0,
                                                    "es_pct": e * 100, "es_amount": e * s0}
    if target is not None and target > 0:
        out["target"] = {"price": float(target), "prob_above_end": float(np.mean(final >= target)),
                         "prob_touch": float(np.mean(paths.max(axis=1) >= target)) if target >= s0
                         else float(np.mean(paths.min(axis=1) <= target))}
    return out
