"""Multi-asset portfolio API (Flask blueprint): analysis, correlated-GBM simulation, VaR backtest, reports."""
import csv
import html
import io
import secrets
from functools import wraps

import numpy as np
from flask import Blueprint, Response, jsonify, request

from core import corrgbm as cg, montecarlo as mc, portfolio as pf, portfolio_risk as pr, var_backtest as vb
from core.gbm import TRADING_DAYS
from core.risk import max_drawdown
from data import store

bp = Blueprint("portfolio", __name__, url_prefix="/api/portfolio")
CURRENCY = "PKR"
MAX_HORIZON = 504
SOURCE_NOTE = ("Historical prices come from the bundled local database (PSX daily closes). Their provenance is not verified and the "
               "closes are NOT split-adjusted; suspected corporate-action jumps are filtered out and reported. "
               "Simulated paths are synthetic model output.")


def guarded(fn):
    @wraps(fn)
    def inner(*a, **kw):
        try:
            return fn(*a, **kw)
        except ValueError as e:                       # PortfolioError, DataError and model validation errors
            return jsonify({"error": str(e)}), 400
    return inner


def _num(body, key, default, lo=None, hi=None, integer=False):
    v = body.get(key)
    if v in (None, ""):
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise pf.PortfolioError(f"'{key}' must be a number.")
    if not np.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise pf.PortfolioError(f"'{key}' must be between {lo} and {hi}.")
    return int(v) if integer else v


def _setup(body):
    """Common parsing -> everything the endpoints need."""
    tickers = body.get("tickers")
    w, V0 = pf.parse_allocation(tickers, body.get("mode", "weights"), body.get("values"), body.get("total_value"))
    if len(tickers) < 2:
        raise pf.PortfolioError("Select at least two assets to build a portfolio.")
    reb = str(body.get("rebalance", "none"))
    if reb not in pf.REBALANCE:
        raise pf.PortfolioError(f"Rebalancing must be one of {list(pf.REBALANCE)}.")
    frames, names = {}, {}
    for t in tickers:
        df, info = store.dataset(f"psx:{t}")
        frames[t] = df[["Date", "Close"]]
        names[t] = info
    wy = _num(body, "window_years", 5.0, 0.5, 50)
    R, rep = pf.prepare_returns(frames, wy if wy < 50 else None, _num(body, "max_abs_return", 0.25, 0.01, 1),
                                bool(body.get("drop_flat_days", True)))
    est = pf.estimate(R)
    last = np.array([float(frames[t]["Close"].iloc[-1]) for t in tickers])
    return dict(tickers=list(tickers), w=w, V0=V0, reb=reb, m=pf.REBALANCE[reb], R=R, rep=rep, est=est, last=last,
                info=names, mode=body.get("mode", "weights"), wy=wy)


def _thin(n, cap=600):
    return np.unique(np.linspace(0, n - 1, min(cap, n)).astype(int))


def _analysis(c):
    R, est, w = c["R"], c["est"], c["w"]
    idx = np.vstack([np.ones(len(c["tickers"])), np.cumprod(1 + R.values, axis=0)])[None]          # (1, T+1, k)
    Vh, _ = cg.value_paths(idx, w, 100.0, c["m"])
    Vh = Vh[0]
    yrs = len(R) / TRADING_DAYS
    port_r = Vh[1:] / Vh[:-1] - 1
    dates = ["start"] + [str(d.date()) for d in R.index]
    keep = _thin(len(Vh))
    dates[0] = dates[1]
    assets = []
    for i, t in enumerate(c["tickers"]):
        s = R.values[:, i]
        assets.append({"ticker": t, "name": c["info"][t]["name"], "sector": c["info"][t]["sector"], "weight": float(w[i]),
                       "amount": float(w[i] * c["V0"]), "last_close": float(c["last"][i]),
                       "ann_return_pct": float(s.mean() * TRADING_DAYS * 100), "ann_vol_pct": float(est["sigma"][i] * 100),
                       "gbm_mu_pct": float(est["mu"][i] * 100), "worst_day_pct": float(s.min() * 100), "best_day_pct": float(s.max() * 100),
                       "max_drawdown_pct": max_drawdown(idx[0, :, i]) * 100, "total_return_pct": float((idx[0, -1, i] - 1) * 100)})
    return {"tickers": c["tickers"], "weights": w.tolist(), "total_value": c["V0"], "currency": CURRENCY, "rebalance": c["reb"],
            "allocation_note": ("Buy-and-hold: positions drift with prices, no trading." if c["m"] == 0 else
                                f"Periodically rebalanced to target weights every {c['m']} trading day(s) ({c['reb']})."),
            "data": c["rep"], "source_note": SOURCE_NOTE, "assets": assets,
            "corr": est["corr"].round(6).tolist(), "cov_annual": est["cov_annual"].round(8).tolist(),
            "portfolio": {"analytic_annual_vol_pct": pf.analytic_portfolio_vol(w, est["cov_annual"]) * 100,
                          "hist_ann_vol_pct": float(port_r.std(ddof=1) * np.sqrt(TRADING_DAYS) * 100),
                          "hist_ann_return_pct": float(port_r.mean() * TRADING_DAYS * 100),
                          "hist_cagr_pct": float((Vh[-1] / 100) ** (1 / yrs) * 100 - 100),
                          "hist_total_return_pct": float(Vh[-1] - 100), "hist_max_drawdown_pct": max_drawdown(Vh) * 100,
                          "weighted_avg_vol_pct": float(w @ est["sigma"] * 100)},
            "history": {"dates": [dates[i] for i in keep], "portfolio": Vh[keep].round(3).tolist(),
                        "assets": {t: (idx[0, keep, i] * 100).round(3).tolist() for i, t in enumerate(c["tickers"])}}}


def _simulate(c, body):
    n = _num(body, "n_sims", 2000, 100, 10000, integer=True)
    if n not in mc.SIM_COUNTS:
        raise pf.PortfolioError(f"Simulations must be one of {list(mc.SIM_COUNTS)}.")
    H = _num(body, "horizon_days", 63, 1, MAX_HORIZON, integer=True)
    seed = body.get("seed")
    seed = secrets.randbelow(2 ** 31) if seed in (None, "") else _num(body, "seed", 0, 0, 2 ** 31 - 1, integer=True)
    est, w, V0, k = c["est"], c["w"], c["V0"], len(c["tickers"])
    S, info = cg.simulate_correlated_gbm(c["last"], est["mu"], est["sigma"], est["corr"], H, n, seed, 1 / TRADING_DAYS, w_sample=3)
    V, attr = cg.value_paths(S, w, V0, c["m"])
    risk = pr.portfolio_risk(V, attr, S[:, -1, :], c["last"], w, V0, est["cov_annual"])
    for row in risk["contributions"]:
        row["ticker"] = c["tickers"][row.pop("index")]
    # validation: target vs simulated correlation of terminal log-returns (= correlation of W_T)
    lr = np.log(S[:, -1, :] / c["last"])
    sim_corr = np.atleast_2d(np.corrcoef(lr, rowvar=False))
    pcts = (5, 25, 50, 75, 95)
    vb_ = np.percentile(V, pcts, axis=0)
    pick = np.random.default_rng(seed).choice(n, size=min(30, n), replace=False)
    fin = V[:, -1]
    cnt, edges = np.histogram((fin / V0 - 1) * 100, bins=40)
    t_axis = (np.arange(H + 1) / TRADING_DAYS).round(5).tolist()
    ws = info["w_sample"]
    return {"params": {"n_sims": n, "horizon_days": H, "seed": seed, "dt_years": 1 / TRADING_DAYS, "rebalance": c["reb"],
                       "total_value": V0, "currency": CURRENCY, "mu": est["mu"].tolist(), "sigma": est["sigma"].tolist(),
                       "start_prices": c["last"].tolist(), "tickers": c["tickers"]},
            "portfolio": {"bands": {f"p{p}": r.round(2).tolist() for p, r in zip(pcts, vb_)}, "mean_final": float(fin.mean()),
                          "sample_paths": V[pick].round(2).tolist(), "hist": {"counts": cnt.tolist(), "edges": edges.round(3).tolist()}},
            "assets": [{"ticker": t, "start": float(c["last"][i]),
                        "bands": {f"p{p}": r.round(4).tolist() for p, r in zip((5, 50, 95), np.percentile(S[:, :, i], (5, 50, 95), axis=0))}}
                       for i, t in enumerate(c["tickers"])],
            "risk": risk,
            "units": {"var_pct": "percentage loss of starting portfolio value over the horizon",
                      "var_amount": f"monetary loss in {CURRENCY} over the horizon",
                      "expected_return_pct": "mean simulated horizon return (not annualised)"},
            "cbm": {"tickers": c["tickers"], "t_years": t_axis, "paths": ws.round(5).tolist(), "target_corr": est["corr"].round(4).tolist(),
                    "simulated_corr": sim_corr.round(4).tolist(), "max_abs_error": float(np.abs(sim_corr - est["corr"]).max()),
                    "cholesky_repaired": info["repaired"], "min_eigenvalue": info["min_eigenvalue"]},
            "dates_axis_days": list(range(H + 1))}


@bp.post("/analyze")
@guarded
def analyze():
    return jsonify(_analysis(_setup(request.get_json(silent=True) or {})))


@bp.post("/simulate")
@guarded
def simulate():
    body = request.get_json(silent=True) or {}
    return jsonify(_simulate(_setup(body), body))


@bp.post("/backtest")
@guarded
def backtest():
    body = request.get_json(silent=True) or {}
    c = _setup({**body, "window_years": body.get("history_years", 50)})
    window = _num(body, "window_days", 504, 60, 2520, integer=True)
    out = vb.walk_forward_var(c["R"].values, c["R"].index, c["w"], window, _num(body, "n_sims", 3000, 500, 10000, integer=True),
                              _num(body, "seed", 12345, 0, 2 ** 31 - 1, integer=True), _num(body, "step", 1, 1, 20, integer=True))
    out.update({"tickers": c["tickers"], "weights": c["w"].tolist(), "data": c["rep"],
                "note": "Fixed-weight (daily rebalanced) portfolio, 1-day horizon. Calibration uses only data strictly before each forecast day."})
    return jsonify(out)


def _csv_report(a, s):
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["# Driftline portfolio risk report - hypothetical model output, not a prediction or investment advice"])
    p = s["params"]
    w.writerow(["# " + ", ".join(f"{k}={v}" for k, v in p.items() if k in ("n_sims", "horizon_days", "seed", "rebalance", "total_value", "currency"))])
    w.writerow(["# " + a["source_note"]])
    w.writerow([]); w.writerow(["section", "asset", "weight", "amount", "ann_return_pct", "ann_vol_pct", "vol_contrib_pct",
                                "es95_contrib_amount", "es99_contrib_amount"])
    cont = {x["ticker"]: x for x in s["risk"]["contributions"]}
    for x in a["assets"]:
        q = cont[x["ticker"]]
        w.writerow(["allocation", x["ticker"], round(x["weight"], 6), round(x["amount"], 2), round(x["ann_return_pct"], 3), round(x["ann_vol_pct"], 3),
                    round(q["vol_contrib_pct"], 3), round(q["es95_contrib_amount"], 2), round(q["es99_contrib_amount"], 2)])
    w.writerow([]); w.writerow(["section", "confidence", "VaR_pct_of_value", "VaR_amount", "ES_pct_of_value", "ES_amount"])
    for c, v in s["risk"]["levels"].items():
        w.writerow(["var_es", c + "%", round(v["var_pct"], 4), round(v["var_amount"], 2), round(v["es_pct"], 4), round(v["es_amount"], 2)])
    r = s["risk"]
    w.writerow([]); w.writerow(["metric", "value"])
    for k in ("prob_loss", "expected_return_pct", "horizon_vol_pct", "analytic_annual_vol_pct", "dd_median_pct", "dd_p95_pct"):
        w.writerow([k, round(r[k], 6)])
    w.writerow([]); w.writerow(["correlation"] + a["tickers"])
    for t, row in zip(a["tickers"], a["corr"]):
        w.writerow([t] + [round(x, 4) for x in row])
    w.writerow([]); w.writerow(["annual_covariance"] + a["tickers"])
    for t, row in zip(a["tickers"], a["cov_annual"]):
        w.writerow([t] + [round(x, 6) for x in row])
    w.writerow([]); w.writerow(["step", "portfolio_p5", "portfolio_p25", "portfolio_p50", "portfolio_p75", "portfolio_p95"])
    bd = s["portfolio"]["bands"]
    for i in range(p["horizon_days"] + 1):
        w.writerow([i] + [bd[f"p{q}"][i] for q in (5, 25, 50, 75, 95)])
    return b.getvalue()


def _html_report(a, s):
    e = html.escape
    r, p = s["risk"], s["params"]
    rows = "".join(f"<tr><td>{e(x['ticker'])}</td><td>{x['weight']*100:.1f}%</td><td>{x['amount']:,.0f}</td><td>{x['ann_vol_pct']:.1f}%</td></tr>" for x in a["assets"])
    var = "".join(f"<tr><td>{c}%</td><td>{v['var_pct']:.2f}%</td><td>{v['var_amount']:,.0f}</td><td>{v['es_pct']:.2f}%</td><td>{v['es_amount']:,.0f}</td></tr>" for c, v in r["levels"].items())
    rc = "".join(f"<tr><td>{e(x['ticker'])}</td><td>{x['vol_contrib_pct']:.1f}%</td><td>{x['es95_contrib_pct']:.1f}%</td></tr>" for x in r["contributions"])
    cor = "<tr><th></th>" + "".join(f"<th>{e(t)}</th>" for t in a["tickers"]) + "</tr>" + "".join(
        f"<tr><th>{e(t)}</th>" + "".join(f"<td>{x:.2f}</td>" for x in row) + "</tr>" for t, row in zip(a["tickers"], a["corr"]))
    d = a["data"]
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Driftline portfolio risk report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;max-width:820px;margin:30px auto;padding:0 16px;color:#111}}table{{border-collapse:collapse;margin:8px 0 18px}}
td,th{{border:1px solid #ccc;padding:5px 10px;text-align:right}}td:first-child,th:first-child{{text-align:left}}h2{{margin-top:26px}}.n{{color:#555;font-size:12.5px}}</style></head><body>
<h1>Portfolio risk report</h1><p class="n">Hypothetical model output, not a prediction or investment advice. Use your browser's Print &rarr; Save as PDF.</p>
<h2>Setup</h2><p>{len(a['tickers'])} assets, value {p['total_value']:,.0f} {CURRENCY}; {e(a['allocation_note'])}<br>
Horizon {p['horizon_days']} trading days, {p['n_sims']:,} correlated-GBM paths, seed {p['seed']}.<br>
History {d['first_date']} to {d['last_date']}: {d['n_obs']} common trading days; {d['jump_days_removed']} suspected corporate-action days and {d['flat_days_removed']} flat (holiday) days removed.</p>
<table><tr><th>Asset</th><th>Weight</th><th>Amount ({CURRENCY})</th><th>Ann. volatility</th></tr>{rows}</table>
<h2>VaR and Expected Shortfall</h2><p class="n">Loss over the {p['horizon_days']}-day horizon: as % of starting portfolio value and in {CURRENCY}.</p>
<table><tr><th>Confidence</th><th>VaR %</th><th>VaR {CURRENCY}</th><th>ES %</th><th>ES {CURRENCY}</th></tr>{var}</table>
<p>Probability of loss: {r['prob_loss']*100:.1f}% &middot; mean simulated horizon return {r['expected_return_pct']:.2f}% &middot; analytic annual volatility {r['analytic_annual_vol_pct']:.1f}% &middot; median max drawdown {r['dd_median_pct']:.1f}% (95th pct {r['dd_p95_pct']:.1f}%).</p>
<h2>Risk contribution</h2><table><tr><th>Asset</th><th>Share of volatility</th><th>Share of 95% ES</th></tr>{rc}</table>
<h2>Correlation matrix</h2><table>{cor}</table><p class="n">{e(a['source_note'])}</p></body></html>"""


@bp.post("/report")
@guarded
def report():
    body = request.get_json(silent=True) or {}
    if body.get("seed") in (None, ""):
        body["seed"] = secrets.randbelow(2 ** 31)
    c = _setup(body)
    a, s = _analysis(c), _simulate(c, body)
    if body.get("format") == "html":
        return Response(_html_report(a, s), mimetype="text/html", headers={"Content-Disposition": "attachment; filename=driftline_portfolio_report.html"})
    return Response(_csv_report(a, s), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=driftline_portfolio_report.csv"})
