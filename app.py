"""Driftline - stock scenario lab. Flask JSON API + static frontend.  Run: python app.py"""
import csv
import io
import secrets
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from core import analytics, backtest as bt, montecarlo as mc, risk
from core.gbm import DT, MAX_STEPS
from data import store
from data.store import DataError
from portfolio_api import bp as portfolio_bp

STATIC = Path(__file__).resolve().parent / "static"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
app.register_blueprint(portfolio_bp)


def err(msg, code=400):
    return jsonify({"error": msg}), code


@app.errorhandler(DataError)
def _data_error(e):
    return err(str(e))


@app.errorhandler(413)
def _too_big(_):
    return err("File too large. Maximum upload size is 2 MB.", 413)


@app.errorhandler(404)
def _nf(_):
    return err("Not found.", 404) if request.path.startswith("/api/") else (send_from_directory(STATIC, "index.html"), 200)


# ---------- static ----------
@app.route("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.route("/<path:name>")
def files(name):
    if name.startswith("api/") or not (STATIC / name).is_file():
        return _nf(None)
    return send_from_directory(STATIC, name)


# ---------- helpers ----------
def _years(v):
    try:
        y = float(v)
        return y if 0 < y <= 50 else None
    except (TypeError, ValueError):
        return None


def _num(body, key, default):
    v = body.get(key)
    if v in (None, ""):
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise DataError(f"'{key}' must be a number.")
    if not np.isfinite(v):
        raise DataError(f"'{key}' must be a finite number.")
    return v


def _int(body, key, default):
    try:
        return int(body.get(key, default))
    except (TypeError, ValueError):
        raise DataError(f"'{key}' must be a whole number.")


# ---------- API ----------
@app.get("/api/meta")
def meta():
    return jsonify({"stocks": store.stocks(), "sim_counts": list(mc.SIM_COUNTS), "timeframes": list(DT),
                    "max_steps": MAX_STEPS, "portfolio": {"max_assets": 10, "rebalance": ["none", "daily", "weekly", "monthly", "quarterly"], "max_horizon_days": 504}, "default_steps": {"1D": 63, "1W": 26, "1M": 12}})


@app.get("/api/watchlist")
def watchlist():
    return jsonify({"items": store.watchlist()})


@app.get("/api/dataset")
def dataset():
    df, info = store.dataset(request.args.get("id", "demo"))
    years = _years(request.args.get("window"))
    tf = request.args.get("tf", "1D")
    if tf not in DT:
        return err("Unknown time frame.")
    try:
        limit = max(0, min(int(request.args.get("limit", 500)), 6000))
    except ValueError:
        limit = 500
    # chart range follows the selected period (so 1Y really shows ~1 year)
    view = analytics.window(df, years)[0] if years else df
    return jsonify({"info": info, "stats": analytics.analyze(df, years),
                    "bars": analytics.bars_payload(analytics.to_bars(view, tf), limit),
                    "insight": analytics.insight_series(df, years)})


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return err("No file received.")
    if not f.filename.lower().endswith(".csv"):
        return err("Only .csv files are accepted.")
    uid, rep = store.save_upload(f.read())
    return jsonify({"id": f"upload:{uid}", "report": rep})


def _simulate(body):
    ds_id = str(body.get("dataset_id", "demo"))
    tf = str(body.get("tf", "1D"))
    if tf not in DT:
        raise DataError("Unknown time frame.")
    df, info = store.dataset(ds_id)
    stats = analytics.analyze(df, _years(body.get("window_years")))
    s0 = _num(body, "s0", stats["last_close"])
    mu, sigma = _num(body, "mu", stats["gbm_mu"]), _num(body, "sigma", stats["gbm_sigma"])
    steps, n = _int(body, "steps", 63), _int(body, "n_sims", 1000)
    seed = body.get("seed")
    seed = secrets.randbelow(2 ** 31) if seed in (None, "") else _int(body, "seed", 0)
    target = _num(body, "target", None)
    try:
        paths = mc.run(s0, mu, sigma, steps, n, seed, tf)
    except ValueError as e:
        raise DataError(str(e))
    final = paths[:, -1]
    sm = mc.summary(final)
    pick = np.random.default_rng(seed).choice(n, size=min(40, n), replace=False)
    result = {"summary": sm, "bands": mc.bands(paths), "histogram": mc.histogram(final),
              "sample_paths": paths[pick].round(4).tolist(), "scenarios": mc.scenarios(s0, sm),
              "risk": risk.report(paths, s0, target),
              "dates": analytics.future_dates(df["Date"].iloc[-1] if tf == "1D" else analytics.to_bars(df, tf).index[-1], tf, steps)}
    hb = analytics.to_bars(df, tf).iloc[-max(10, min(_int(body, "hist_n", 120), 1500)):]
    result["history"] = {"dates": [t.strftime("%Y-%m-%d") for t in hb.index], "close": [round(float(v), 4) for v in hb["Close"]]}
    params = {"s0": s0, "mu": mu, "sigma": sigma, "steps": steps, "n_sims": n, "seed": seed, "tf": tf,
              "dt_years": DT[tf], "horizon_years": steps * DT[tf]}
    return info, params, result, stats


@app.post("/api/simulate")
def simulate():
    info, params, result, stats = _simulate(request.get_json(silent=True) or {})
    return jsonify({"info": info, "params": params, "result": result,
                    "estimated": {"mu": stats["gbm_mu"], "sigma": stats["gbm_sigma"], "max_drawdown": stats["max_drawdown"]}})


@app.post("/api/export")
def export_csv():
    info, params, result, _ = _simulate(request.get_json(silent=True) or {})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["# Driftline scenario export - hypothetical model output, not a prediction or investment advice"])
    w.writerow(["# " + ", ".join(f"{k}={v}" for k, v in params.items())])
    w.writerow(["step", "date", "p5", "p25", "p50", "p75", "p95"])
    b = result["bands"]
    for i, d in enumerate(result["dates"]):
        w.writerow([i, d, b["p5"][i], b["p25"][i], b["p50"][i], b["p75"][i], b["p95"][i]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=driftline_{info['ticker']}_scenarios.csv"})


@app.get("/api/backtest")
def backtest():
    df, _ = store.dataset(request.args.get("id", "demo"))
    try:
        horizon = int(request.args.get("horizon", 21))
        window = int(round(float(request.args.get("window_years", 3)) * 252))
        out = bt.coverage_backtest(df["Close"].values, df["Date"].dt.strftime("%Y-%m-%d").values, horizon, window,
                                   int(request.args.get("step", 5)))
    except ValueError as e:
        raise DataError(str(e))
    return jsonify(out)


if __name__ == "__main__":
    import os
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
