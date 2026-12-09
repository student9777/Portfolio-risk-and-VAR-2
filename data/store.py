"""Data access: SQLite price history, bundled stock list, CSV upload cleaning, synthetic demo series."""
import io
import json
import os
import sqlite3
import threading
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("DRIFTLINE_DB") or BASE / "market.db")
def _uploads_dir():
    """data/uploads when writable, otherwise the OS temp dir (e.g. read-only serverless filesystems)."""
    p = BASE / "uploads"
    try:
        p.mkdir(exist_ok=True)
        probe = p / ".w"
        probe.write_text("x")
        probe.unlink()
        return p
    except OSError:
        import tempfile
        p = Path(tempfile.gettempdir()) / "driftline_uploads"
        p.mkdir(exist_ok=True)
        return p


UPLOADS = _uploads_dir()
COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]
MIN_ROWS = 60
_lock = threading.Lock()
_cache = {}


class DataError(ValueError):
    """User-facing data problem."""


def stocks():
    return json.loads((BASE / "stocks.json").read_text())


def find_stock(ticker):
    s = next((x for x in stocks() if x["ticker"] == ticker), None)
    if s is None:
        raise DataError(f"Unknown ticker '{ticker}'.")
    return s


def clean(df):
    """Validate/clean a price table. Returns (df, report). Raises DataError when unusable."""
    if df is None or df.empty:
        raise DataError("The dataset is empty.")
    df = df.copy()
    df.columns = [str(c).strip().title() for c in df.columns]
    missing = [c for c in ("Date", "Close") if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {', '.join(missing)}. Expected: {', '.join(COLS)}.")
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLS]
    rep = {"rows_in": int(len(df))}
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    rep["bad_dates"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])
    for c in COLS[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = ~np.isfinite(df["Close"]) | (df["Close"] <= 0)
    rep["bad_prices"] = int(bad.sum())
    df = df[~bad]
    for c in ("Open", "High", "Low"):
        df.loc[df[c] <= 0, c] = np.nan
    df.loc[df["Volume"] < 0, "Volume"] = np.nan
    rep["duplicates"] = int(df.duplicated("Date", keep="last").sum())
    df = df.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    if df["Open"].notna().any():
        df["Open"] = df["Open"].fillna(df["Close"])
    hi, lo = df[["Open", "Close"]].max(axis=1), df[["Open", "Close"]].min(axis=1)
    if df["High"].notna().any():
        df["High"] = np.maximum(df["High"].fillna(hi), hi)
    if df["Low"].notna().any():
        df["Low"] = np.minimum(df["Low"].fillna(lo), lo)
    rep["rows_out"] = int(len(df))
    if len(df) < MIN_ROWS:
        raise DataError(f"Only {len(df)} valid rows remain; at least {MIN_ROWS} are needed.")
    return df, rep


def _db():
    c = sqlite3.connect(str(DB_PATH), timeout=30)
    try:
        c.execute("CREATE TABLE IF NOT EXISTS daily_bars(symbol TEXT NOT NULL,date TEXT NOT NULL,open REAL,high REAL,"
              "low REAL,close REAL NOT NULL,volume REAL,PRIMARY KEY(symbol,date))")
    except sqlite3.OperationalError:          # read-only database file: reading still works
        pass
    return c


def load_symbol(ticker):
    find_stock(ticker)
    with _db() as c:
        df = pd.read_sql_query("SELECT date AS Date,open AS Open,high AS High,low AS Low,close AS Close,volume AS Volume "
                               "FROM daily_bars WHERE symbol=? ORDER BY date", c, params=(ticker,))
    if df.empty:
        raise DataError(f"No stored history for {ticker}. Run: python manage.py sync")
    return clean(df)[0]


def synthetic(n=1500, seed=7):
    """Clearly-labelled demo series (GBM with volatility clustering)."""
    rng = np.random.default_rng(seed)
    vol = 0.22 * np.exp(0.35 * np.cumsum(rng.normal(0, 0.05, n)) - 0.0)
    vol = np.clip(vol, 0.1, 0.6)
    r = (0.10 - 0.5 * vol ** 2) / 252 + vol / np.sqrt(252) * rng.standard_normal(n)
    close = 100 * np.exp(np.cumsum(r))
    opn = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.003, n))
    hi = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    dates = pd.bdate_range(end="2026-12-04", periods=n)
    return pd.DataFrame({"Date": dates, "Open": opn, "High": hi, "Low": lo, "Close": close,
                         "Volume": rng.integers(2e5, 3e6, n).astype(float)})


def save_upload(raw):
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise DataError("Could not read the file as CSV.")
    df, rep = clean(df)
    UPLOADS.mkdir(exist_ok=True)
    uid = uuid.uuid4().hex[:12]
    df.to_csv(UPLOADS / f"{uid}.csv", index=False)
    return uid, rep


def dataset(ds_id):
    """ds_id: 'psx:TICKER' | 'demo' | 'upload:ID'. Returns (df, info). Cached by DB mtime."""
    kind, _, key = ds_id.partition(":")
    if kind == "psx":
        stamp = DB_PATH.stat().st_mtime if DB_PATH.exists() else 0
        ck = (ds_id, stamp)
        with _lock:
            if ck not in _cache:
                if len(_cache) > 40:
                    _cache.clear()
                _cache[ck] = load_symbol(key)
            df = _cache[ck]
        s = find_stock(key)
        info = {"id": ds_id, "ticker": key, "name": s["name"], "sector": s["sector"], "source": "Local price database"}
    elif kind == "demo" or ds_id == "demo":
        df = synthetic()
        info = {"id": "demo", "ticker": "DEMO", "name": "Demo series (synthetic)", "sector": "Synthetic",
                "source": "SYNTHETIC DATA - for exploring the tool only"}
    elif kind == "upload":
        p = UPLOADS / f"{''.join(ch for ch in key if ch.isalnum())}.csv"
        if not p.is_file():
            raise DataError("Uploaded dataset not found. Please upload it again.")
        df = clean(pd.read_csv(p))[0]
        info = {"id": ds_id, "ticker": "CSV", "name": "Uploaded dataset", "sector": "Custom", "source": "Your CSV upload"}
    else:
        raise DataError("Unknown dataset.")
    info = {**info, "first_date": df["Date"].iloc[0].strftime("%Y-%m-%d"), "last_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
            "n_rows": int(len(df)), "last_close": float(df["Close"].iloc[-1])}
    t = df.tail(252)
    hi = t["High"].max() if t["High"].notna().any() else t["Close"].max()
    lo = t["Low"].min() if t["Low"].notna().any() else t["Close"].min()
    info["range_52w"] = {"low": float(lo), "high": float(hi)}
    return df, info


def watchlist():
    """Latest close, 1-day change, 1M/1Y change and sparkline for every stock - one SQL pass."""
    out = []
    with _db() as c:
        for s in stocks():
            rows = c.execute("SELECT date,close,volume FROM daily_bars WHERE symbol=? ORDER BY date DESC LIMIT 253", (s["ticker"],)).fetchall()
            if len(rows) < 3:
                out.append({**s, "price": None})
                continue
            cl = [r[1] for r in rows]
            out.append({**s, "price": cl[0], "date": rows[0][0], "volume": rows[0][2],
                        "chg_1d": (cl[0] / cl[1] - 1) * 100,
                        "chg_1m": (cl[0] / cl[min(21, len(cl) - 1)] - 1) * 100,
                        "chg_1y": (cl[0] / cl[min(252, len(cl) - 1)] - 1) * 100,
                        "spark": cl[:60][::-1]})
    return out
