"""Portfolio risk measures from simulated portfolio value paths.

Units (always stated in the API/UI):
  *_pct     = percentage loss relative to the starting portfolio value (positive number = loss)
  *_amount  = monetary loss in portfolio currency (positive number = loss)
  expected_return_pct = mean simulated HORIZON return (not annualised), may be negative.
"""
import numpy as np
from .risk import value_at_risk, expected_shortfall, path_drawdowns
from .portfolio import vol_contributions, analytic_portfolio_vol

LEVELS = (0.95, 0.99)


def portfolio_risk(V, attr, S_final, s0, w, V0, cov_annual=None):
    ret = V[:, -1] / V0 - 1.0
    dd = path_drawdowns(V)
    out = {"prob_loss": float(np.mean(V[:, -1] < V0)), "expected_return_pct": float(ret.mean() * 100),
           "horizon_vol_pct": float(ret.std(ddof=1) * 100) if len(ret) > 1 else 0.0,
           "dd_mean_pct": float(dd.mean() * 100), "dd_median_pct": float(np.median(dd) * 100),
           "dd_p95_pct": float(np.percentile(dd, 95) * 100), "levels": {}}
    if cov_annual is not None:
        out["analytic_annual_vol_pct"] = analytic_portfolio_vol(w, cov_annual) * 100
    standalone_ret = S_final / s0 - 1.0                                   # (n, k): each asset held alone
    contrib = {}
    for c in LEVELS:
        key = str(int(round(c * 100)))
        v, e = value_at_risk(ret, c), expected_shortfall(ret, c)
        out["levels"][key] = {"var_pct": v * 100, "var_amount": v * V0, "es_pct": e * 100, "es_amount": e * V0}
        cut = np.percentile(ret, (1 - c) * 100)
        tail = ret <= cut                                                 # same tail set as expected_shortfall()
        comp = -attr[tail].mean(axis=0)                                   # money; sums exactly to ES amount
        alone = np.array([expected_shortfall(standalone_ret[:, i], c) for i in range(len(w))]) * w * V0
        contrib[key] = (comp, alone)
        out["levels"][key]["diversification_benefit_amount"] = float(alone.sum() - e * V0)
    vc = vol_contributions(w, cov_annual) if cov_annual is not None else np.full(len(w), np.nan)
    out["contributions"] = [{
        "index": i, "weight": float(w[i]), "amount": float(w[i] * V0),
        "vol_contrib_pct": None if np.isnan(vc[i]) else float(vc[i] * 100),
        **{f"es{k}_contrib_amount": float(contrib[k][0][i]) for k in contrib},
        **{f"es{k}_contrib_pct": float(contrib[k][0][i] / (out["levels"][k]["es_amount"]) * 100) if out["levels"][k]["es_amount"] else None for k in contrib},
        **{f"es{k}_standalone_amount": float(contrib[k][1][i]) for k in contrib}} for i in range(len(w))]
    return out
