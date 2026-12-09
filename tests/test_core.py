"""Mathematical verification. Run: python -m unittest discover -s tests -v"""
import sys, unittest
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scipy.stats import norm
from core import gbm, montecarlo as mc, risk, analytics, backtest as bt
from data import store


class GBM(unittest.TestCase):
    def test_shape_and_start(self):
        p = gbm.simulate_gbm(100, .1, .2, 30, 50, seed=1)
        self.assertEqual(p.shape, (50, 31)); self.assertTrue(np.all(p[:, 0] == 100)); self.assertTrue(np.all(p > 0))

    def test_seed_repeatable(self):
        a, b = gbm.simulate_gbm(50, .1, .3, 20, 10, seed=5), gbm.simulate_gbm(50, .1, .3, 20, 10, seed=5)
        self.assertTrue(np.array_equal(a, b))

    def test_zero_vol_is_deterministic_growth(self):
        p = gbm.simulate_gbm(100, .12, 0.0, 252, 3, seed=1)
        self.assertTrue(np.allclose(p[:, -1], 100 * np.exp(.12)))

    def test_moments_match_closed_form(self):
        s0, mu, sig, n = 100, .15, .35, 126
        f = gbm.simulate_gbm(s0, mu, sig, n, 200_000, seed=11)[:, -1]
        t = gbm.theoretical(s0, mu, sig, n)
        self.assertAlmostEqual(f.mean() / t["mean"], 1, delta=.005)
        self.assertAlmostEqual(np.median(f) / t["median"], 1, delta=.005)
        lr = np.log(f / s0)
        self.assertAlmostEqual(lr.mean(), t["log_mean"], delta=.004)
        self.assertAlmostEqual(lr.var() / t["log_var"], 1, delta=.015)

    def test_time_step_independence(self):
        """Exact discretisation: 63 daily steps and 3 monthly steps share the same terminal law."""
        a = gbm.simulate_gbm(100, .1, .3, 63, 100_000, seed=1, dt=1 / 252)[:, -1]
        b = gbm.simulate_gbm(100, .1, .3, 3, 100_000, seed=2, dt=21 / 252)[:, -1]
        self.assertAlmostEqual(np.log(a).std(), np.log(b).std(), delta=.003)

    def test_validation(self):
        for args in ((0, .1, .2, 5, 5), (100, .1, -1, 5, 5), (100, np.nan, .2, 5, 5), (100, .1, .2, 0, 5)):
            with self.assertRaises(ValueError): gbm.simulate_gbm(*args)


class Risk(unittest.TestCase):
    def test_var_es_against_normal_closed_form(self):
        s0, mu, sig, n = 100, .08, .25, 63
        T = n / 252
        f = gbm.simulate_gbm(s0, mu, sig, n, 400_000, seed=3)[:, -1]
        r = f / s0 - 1
        m, s = (mu - .5 * sig ** 2) * T, sig * np.sqrt(T)
        q = np.exp(m + s * norm.ppf(.05)) - 1                     # exact 5% quantile of the return
        self.assertAlmostEqual(risk.value_at_risk(r, .95), -q, delta=.004)
        self.assertAlmostEqual(risk.value_at_risk(r, .95), -np.percentile(r, 5), places=12)
        self.assertGreater(risk.expected_shortfall(r, .95), risk.value_at_risk(r, .95))
        self.assertAlmostEqual(risk.report(np.c_[np.full(len(f), s0), f], s0)["prob_loss"],
                               norm.cdf((np.log(1) - m) / s), delta=.004)

    def test_prob_loss_known(self):
        paths = np.array([[100, 90], [100, 110], [100, 95], [100, 120.]])
        self.assertEqual(risk.report(paths, 100)["prob_loss"], .5)

    def test_max_drawdown(self):
        self.assertAlmostEqual(risk.max_drawdown([100, 120, 60, 90, 130, 104]), .5)
        self.assertEqual(risk.max_drawdown([1, 2, 3]), 0.0)
        pd_ = risk.path_drawdowns(np.array([[100, 120, 60, 90], [1, 2, 3, 4.]]))
        self.assertTrue(np.allclose(pd_, [.5, 0]))

    def test_target_probability(self):
        paths = np.array([[100, 105, 99], [100, 130, 101], [100, 90, 80.]])
        t = risk.report(paths, 100, target=110)["target"]
        self.assertAlmostEqual(t["prob_touch"], 1 / 3); self.assertEqual(t["prob_above_end"], 0)


class Analytics(unittest.TestCase):
    def test_calibration_recovers_parameters(self):
        mu, sig = .14, .28
        p = gbm.simulate_gbm(100, mu, sig, 252 * 60, 1, seed=8)[0]       # one very long path
        df = pd.DataFrame({"Date": pd.bdate_range("2000-01-03", periods=len(p)), "Open": p, "High": p, "Low": p, "Close": p, "Volume": 1.})
        s = analytics.analyze(df)
        self.assertAlmostEqual(s["gbm_sigma"], sig, delta=.01)
        self.assertAlmostEqual(s["gbm_mu"], mu, delta=.08)               # drift is inherently noisy (se = sigma/sqrt(60y) ~ 3.6%)
        self.assertAlmostEqual(s["gbm_mu"], np.log(p[1:] / p[:-1]).mean() * 252 + .5 * s["gbm_sigma"] ** 2, places=10)

    def test_window_and_bars(self):
        df = store.synthetic(800)
        self.assertLess(analytics.analyze(df, 1)["window_rows"], 300)
        w = analytics.to_bars(df, "1W")
        self.assertAlmostEqual(w["Close"].iloc[-1], df["Close"].iloc[-1]); self.assertLess(len(w), len(df) / 4)
        self.assertEqual(w["High"].max(), df["High"].max())
        fd = analytics.future_dates("2026-12-04", "1D", 3)
        self.assertEqual(fd, ["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"])      # skips the weekend


class Monte(unittest.TestCase):
    def test_summary_and_bands(self):
        p = mc.run(100, .1, .2, 40, 1000, 4)
        sm = mc.summary(p[:, -1]); b = mc.bands(p)
        self.assertTrue(sm["percentiles"]["p5"] < sm["median"] < sm["percentiles"]["p95"])
        self.assertEqual(len(b["p50"]), 41); self.assertTrue(all(a <= c for a, c in zip(b["p5"], b["p95"])))
        self.assertEqual(sum(mc.histogram(p[:, -1])["counts"]), 1000)

    def test_limits(self):
        with self.assertRaises(ValueError): mc.run(100, .1, .2, 10, 7, 1)
        with self.assertRaises(ValueError): mc.run(100, .1, .2, 5000, 100, 1)
        with self.assertRaises(ValueError): mc.run(100, .1, .2, 10, 100, 1, tf="1H")


class Backtest(unittest.TestCase):
    def test_gbm_data_is_well_calibrated(self):
        """On data that really is GBM, the 90% range must cover ~90% of the time."""
        p = gbm.simulate_gbm(100, .08, .25, 252 * 25, 1, seed=21)[0]
        d = pd.bdate_range("2000-01-03", periods=len(p)).strftime("%Y-%m-%d").values
        out = bt.coverage_backtest(p, d, horizon=21, window=756, step=3)
        self.assertAlmostEqual(out["coverage_90"], .90, delta=.03)
        self.assertAlmostEqual(out["coverage_50"], .50, delta=.04)

    def test_not_enough_data(self):
        with self.assertRaises(ValueError): bt.coverage_backtest(np.arange(1, 200.), ["x"] * 199, 21, 756, 5)


class Data(unittest.TestCase):
    def test_cleaning(self):
        dates = list(pd.bdate_range("2024-01-01", periods=100).strftime("%Y-%m-%d"))
        close = [100 + i * .5 for i in range(100)]
        dates += ["not-a-date", "also-bad", dates[10]]               # 2 bad dates + 1 duplicate date
        close += [5, 5, 999]
        close[3] = -1                                                # 1 invalid price
        out, rep = store.clean(pd.DataFrame({"date": dates, "close": close}))
        self.assertTrue((out["Close"] > 0).all()); self.assertTrue(out["Date"].is_monotonic_increasing)
        self.assertEqual((rep["bad_dates"], rep["bad_prices"], rep["duplicates"]), (2, 1, 1))
        self.assertEqual(len(out), 99)
        self.assertEqual(out.loc[out["Date"] == pd.Timestamp(dates[10]), "Close"].iloc[0], 999)   # last duplicate wins

    def test_rejects_garbage(self):
        with self.assertRaises(store.DataError): store.clean(pd.DataFrame({"x": [1, 2]}))
        with self.assertRaises(store.DataError): store.clean(pd.DataFrame({"Date": ["2024-01-01"], "Close": [1]}))


class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import app
        cls.c = app.test_client()

    def test_endpoints(self):
        self.assertEqual(self.c.get("/").status_code, 200)
        self.assertEqual(len(self.c.get("/api/watchlist").json["items"]), 20)
        j = self.c.post("/api/simulate", json={"dataset_id": "demo", "steps": 30, "n_sims": 1000, "seed": 3}).json
        j2 = self.c.post("/api/simulate", json={"dataset_id": "demo", "steps": 30, "n_sims": 1000, "seed": 3}).json
        self.assertEqual(j["result"]["summary"], j2["result"]["summary"])
        self.assertEqual(len(j["result"]["dates"]), 31); self.assertEqual(len(j["result"]["bands"]["p50"]), 31)

    def test_errors_are_clean(self):
        for body in ({"dataset_id": "demo", "n_sims": 7}, {"dataset_id": "demo", "steps": 99999}, {"dataset_id": "demo", "sigma": "abc"},
                     {"dataset_id": "psx:NOPE"}, {"dataset_id": "demo", "s0": -5}):
            r = self.c.post("/api/simulate", json=body)
            self.assertEqual(r.status_code, 400); self.assertIn("error", r.json)
        self.assertEqual(self.c.get("/api/nothing").status_code, 404)

    def test_upload_and_export(self):
        import io
        rows = "Date,Close\n" + "\n".join(f"2024-{1 + i // 28:02d}-{1 + i % 28:02d},{100 + i * .3}" for i in range(120))
        r = self.c.post("/api/upload", data={"file": (io.BytesIO(rows.encode()), "x.csv")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        ds = r.json["id"]
        self.assertEqual(self.c.post("/api/simulate", json={"dataset_id": ds, "steps": 10, "n_sims": 100, "seed": 1}).status_code, 200)
        e = self.c.post("/api/export", json={"dataset_id": ds, "steps": 10, "n_sims": 100, "seed": 1})
        self.assertIn(b"step,date,p5", e.data)
        bad = self.c.post("/api/upload", data={"file": (io.BytesIO(b"a,b\n1,2"), "x.csv")}, content_type="multipart/form-data")
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
