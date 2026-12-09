"""Walk-forward VaR backtest for a fixed-weight (daily rebalanced) portfolio. No look-ahead.

For each day t the model is calibrated ONLY on the `window` returns strictly before t, a 1-day VaR/ES is produced
from the correlated-GBM Monte Carlo (same model as the simulator: Cholesky of the estimated correlation), and
it is compared with the portfolio return actually realised on day t. A historical-simulation VaR is computed on
the same window as a benchmark. The same normal draws are reused on every day (common random numbers), so a
fixed seed gives a fully reproducible backtest.
"""
import numpy as np
from math import erfc, exp, log, sqrt
from .corrgbm import cholesky_factor

CONFS = (0.95, 0.99)


def xlogy(x, y):
    """x*log(y) with the convention 0*log(0) = 0 (pure-Python, so SciPy is not a runtime dependency)."""
    return 0.0 if x == 0 else x * log(y)


class chi2:
    """Survival functions of the chi-square distribution for the two degrees of freedom used here."""
    @staticmethod
    def sf(x, df):
        if df == 1:
            return erfc(sqrt(x / 2))
        if df == 2:
            return exp(-x / 2)
        raise ValueError("only df=1,2 supported")


def kupiec_pof(x, n, p):
    """Kupiec proportion-of-failures LR test. x exceptions in n days, p = 1 - confidence."""
    if n <= 0:
        return {"lr": None, "p_value": None}
    ph = x / n
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1 - ph) + xlogy(x, ph)
    lr = float(max(0.0, -2 * (ll0 - ll1)))
    return {"lr": lr, "p_value": float(chi2.sf(lr, 1))}


def christoffersen_independence(hits):
    """LR test that exceptions are not clustered (first-order Markov). Needs consecutive days."""
    h = np.asarray(hits, dtype=int)
    if len(h) < 2:
        return {"lr": None, "p_value": None}
    a, b = h[:-1], h[1:]
    n00, n01, n10, n11 = (int(np.sum((a == i) & (b == j))) for i in (0, 1) for j in (0, 1))
    if n01 + n11 == 0:
        return {"lr": None, "p_value": None}
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr = float(max(0.0, -2 * (ll0 - ll1)))
    return {"lr": lr, "p_value": float(chi2.sf(lr, 1))}


def _stats(loss, var, es, conf, consecutive):
    n, p = len(loss), 1 - conf
    hit = loss > var
    x = int(hit.sum())
    kp = kupiec_pof(x, n, p)
    ind = christoffersen_independence(hit) if consecutive else {"lr": None, "p_value": None}
    cc = None
    if kp["lr"] is not None and ind["lr"] is not None:
        lr = kp["lr"] + ind["lr"]
        cc = {"lr": lr, "p_value": float(chi2.sf(lr, 2))}
    return {"confidence": conf, "n_obs": n, "exceptions": x, "expected_exceptions": n * p,
            "expected_rate": p, "actual_rate": x / n, "coverage_rate": 1 - x / n,
            "kupiec": {**kp, "reject_5pct": None if kp["p_value"] is None else kp["p_value"] < 0.05},
            "independence": {**ind, "reject_5pct": None if ind["p_value"] is None else ind["p_value"] < 0.05},
            "conditional_coverage": cc,
            "avg_loss_on_exceptions_pct": float(loss[hit].mean() * 100) if x else None,
            "avg_predicted_es_on_exceptions_pct": float(es[hit].mean() * 100) if x else None}


def walk_forward_var(R, dates, w, window=504, n_sims=3000, seed=12345, step=1):
    """R: (T, k) SIMPLE daily returns (aligned, cleaned); dates: length-T labels; w: weights."""
    R = np.asarray(R, dtype=float)
    w = np.asarray(w, dtype=float)
    T, k = R.shape
    if window < 60 or window < 3 * k:
        raise ValueError("Estimation window too short (need at least 60 days and 3 per asset).")
    if step < 1 or n_sims < 500:
        raise ValueError("Step must be >= 1 and simulations >= 500.")
    if T < window + 30:
        raise ValueError(f"Not enough history: need {window + 30} common trading days, have {T}.")
    Lr = np.log1p(R)
    realised = R @ w
    z = np.random.default_rng(seed).standard_normal((n_sims, k))
    idx = np.arange(window, T, step)
    out = {c: {"mc_var": [], "mc_es": [], "hs_var": [], "hs_es": []} for c in CONFS}
    for t in idx:
        past = Lr[t - window:t]                                   # strictly before day t
        m, cov = past.mean(0), np.atleast_2d(np.cov(past, rowvar=False, ddof=1))
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        np.fill_diagonal(corr, 1.0)
        L, _ = cholesky_factor(corr)
        port = (np.exp(m + sd * (z @ L.T)) - 1.0) @ w             # 1-day correlated-GBM portfolio return
        hist = R[t - window:t] @ w
        for c in CONFS:
            for key, arr in (("mc", port), ("hs", hist)):
                q = np.percentile(arr, (1 - c) * 100)
                out[c][key + "_var"].append(-q)
                out[c][key + "_es"].append(-arr[arr <= q].mean())
    loss = -realised[idx]
    res = {"n_obs": int(len(idx)), "window": window, "n_sims": n_sims, "seed": seed, "step": step,
           "first_date": str(dates[idx[0]])[:10], "last_date": str(dates[idx[-1]])[:10], "models": {}}
    for name, key in (("Monte Carlo (correlated GBM)", "mc"), ("Historical simulation (benchmark)", "hs")):
        res["models"][key] = {"label": name, "levels": {
            str(int(c * 100)): _stats(loss, np.array(out[c][key + "_var"]), np.array(out[c][key + "_es"]), c, step == 1) for c in CONFS}}
    keep = np.unique(np.linspace(0, len(idx) - 1, min(1500, len(idx))).astype(int))
    hit95 = loss > np.array(out[0.95]["mc_var"])
    hit99 = loss > np.array(out[0.99]["mc_var"])
    keep = np.unique(np.r_[keep, np.where(hit99)[0][:300]])
    res["series"] = {"dates": [str(dates[idx[i]])[:10] for i in keep], "loss_pct": (loss[keep] * 100).round(4).tolist(),
                     "var95_pct": (np.array(out[0.95]["mc_var"])[keep] * 100).round(4).tolist(),
                     "var99_pct": (np.array(out[0.99]["mc_var"])[keep] * 100).round(4).tolist(),
                     "hit95": hit95[keep].tolist(), "hit99": hit99[keep].tolist()}
    return res
