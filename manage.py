"""Data management CLI.

  python manage.py status                   rows / date range per stock
  python manage.py sync [TICKER ...]        download newer daily history (needs: pip install yfinance + internet)
  python manage.py import-db OTHER.db       merge the daily_bars table of another SQLite file into data/market.db

History only grows: sync/import upsert rows by (symbol, date) and never delete anything.
"""
import sqlite3
import sys

from data import store


def status():
    with store._db() as c:
        have = {r[0]: r[1:] for r in c.execute("SELECT symbol,COUNT(*),MIN(date),MAX(date) FROM daily_bars GROUP BY symbol")}
    print(f"{'TICKER':8}{'ROWS':>7}  {'FIRST':12}{'LAST':12}")
    for s in store.stocks():
        n, a, b = have.get(s["ticker"], (0, "-", "-"))
        print(f"{s['ticker']:8}{n:>7}  {a:12}{b:12}")


def sync(tickers):
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed. Run: pip install yfinance")
    todo = [store.find_stock(t.upper()) for t in tickers] if tickers else store.stocks()
    for s in todo:
        try:
            df = yf.Ticker(s["yahoo"]).history(period="max", auto_adjust=False).reset_index()
            df = df.rename(columns={"index": "Date"})[["Date", "Open", "High", "Low", "Close", "Volume"]]
            df, _ = store.clean(df)
        except Exception as e:                       # network / symbol problems must not stop the other tickers
            print(f"{s['ticker']}: skipped ({e})")
            continue
        rows = [(s["ticker"], d.strftime("%Y-%m-%d"), o, h, l, c, v) for d, o, h, l, c, v in
                zip(df["Date"], df["Open"], df["High"], df["Low"], df["Close"], df["Volume"])]
        with store._db() as c:
            c.executemany("INSERT OR REPLACE INTO daily_bars VALUES (?,?,?,?,?,?,?)", rows)
        print(f"{s['ticker']}: {len(rows)} rows merged")


def import_db(path):
    src = sqlite3.connect(path)
    rows = src.execute("SELECT symbol,date,open,high,low,close,volume FROM daily_bars").fetchall()
    with store._db() as c:
        c.executemany("INSERT OR REPLACE INTO daily_bars VALUES (?,?,?,?,?,?,?)", rows)
    print(f"{len(rows)} rows merged from {path}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "status":
        status()
    elif a[0] == "sync":
        sync(a[1:])
    elif a[0] == "import-db" and len(a) == 2:
        import_db(a[1])
    else:
        sys.exit(__doc__)
