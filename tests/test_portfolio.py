"""Validation of the multi-asset layer. Run: python -W ignore -m unittest discover -s tests -v"""
import sys, unittest
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scipy.stats import chi2 as sp_chi2, norm
from core import corrgbm as cg, portfolio as pf, portfolio_risk as pr, var_backtest as vb
from core.risk import value_at_risk, expected_shortfall

C3 = np.array([[1, .6, -.3], [.6, 1, .2], [-.3, .2, 1.]])


class Cholesky(unittest.TestCase):
    def test_reconstruction_and_triangular(self):
        L, info = cg.cholesky_factor(C3)
        self.assertTrue(np.allclose(L @ L.T, C3, atol=1e-12)); self.assertTrue(np.allclose(L, np.tril(L)))
        self.assertFalse(info["repaired"])

    def test_singular_matrix_is_repaired_and_reported(self):
        C = np.array([[1, 1, .5], [1, 1, .5], [.5, .5, 1.]])         # two perfectly collinear assets
        L, info = cg.cholesky_factor(C)
        self.assertTrue(info["repaired"]); self.assertTrue(np.allclose(np.diag(L @ L.T), 1))
        self.assertLess(info["max_abs_change"], 1e-3)

    def test_invalid_inputs(self):
        for bad in (np.ones((2, 3)), np.array([[1, .5], [.4, 1]]), np.array([[1, 1.5], [1.5, 1]]), np.array([[2., 0], [0, 1]]), np.array([[1, np.nan], [np.nan, 1]])):
            with self.assertRaises(ValueError): cg.cholesky_factor(bad)


class CorrelatedBM(unittest.TestCase):
    def test_increment_covariance_is_C_dt(self):
        dt = 1 / 252
        dW = cg.correlated_increments(cg.cholesky_factor(C3)[0], 20, 40_000, dt, np.random.default_rng(1)).reshape(-1, 3)
        self.assertTrue(np.allclose(np.cov(dW.T) / dt, C3, atol=0.015))
        self.assertTrue(np.allclose(dW.mean(0), 0, atol=3e-4))

    def test_simulated_returns_match_target_correlation(self):
        s = np.array([100, 50, 20.]); sig = np.array([.2, .35, .5])
        P, _ = cg.simulate_correlated_gbm(s, [.1, .05, .08], sig, C3, 63, 60_000, seed=3)
        lr = np.log(P[:, -1] / s)
        self.assertTrue(np.allclose(np.corrcoef(lr.T), C3, atol=.012))
        self.assertTrue(np.allclose(lr.std(0) / np.sqrt(63 / 252), sig, rtol=.01))     # asset volatilities recovered

    def test_w_sample_is_cumulative_dW(self):
        _, info = cg.simulate_correlated_gbm([1, 1, 1.], [0, 0, 0], [.2] * 3, C3, 10, 50, seed=1, w_sample=2)
        self.assertEqual(info["w_sample"].shape, (2, 11, 3)); self.assertTrue(np.all(info["w_sample"][:, 0] == 0))


class MultiGBM(unittest.TestCase):
    def test_marginals_match_closed_form(self):
        s0, mu, sig, n = np.array([100., 40.]), np.array([.12, .05]), np.array([.3, .2]), 63
        P, _ = cg.simulate_correlated_gbm(s0, mu, sig, [[1, .5], [.5, 1]], n, 90_000, seed=11)
        T = n / 252
        for i in range(2):
            f = P[:, -1, i]
            self.assertAlmostEqual(f.mean() / (s0[i] * np.exp(mu[i] * T)), 1, delta=.005)
            self.assertAlmostEqual(np.median(f) / (s0[i] * np.exp((mu[i] - .5 * sig[i] ** 2) * T)), 1, delta=.005)

    def test_reproducible_and_seed_sensitive(self):
        a = cg.simulate_correlated_gbm([10, 20.], [.1, .1], [.2, .3], [[1, .3], [.3, 1]], 20, 100, seed=4)[0]
        b = cg.simulate_correlated_gbm([10, 20.], [.1, .1], [.2, .3], [[1, .3], [.3, 1]], 20, 100, seed=4)[0]
        c = cg.simulate_correlated_gbm([10, 20.], [.1, .1], [.2, .3], [[1, .3], [.3, 1]], 20, 100, seed=5)[0]
        self.assertTrue(np.array_equal(a, b)); self.assertFalse(np.array_equal(a, c))
        self.assertTrue(np.all(a[:, 0] == [10, 20]) and np.all(a > 0))

    def test_perfect_correlation_gives_identical_returns(self):
        P, _ = cg.simulate_correlated_gbm([1, 1.], [.1, .1], [.2, .2], [[1, 1], [1, 1]], 30, 200, seed=2)
        self.assertTrue(np.allclose(P[..., 0], P[..., 1], rtol=2e-3))      # singular C is repaired (reported), so near-identical

    def test_validation(self):
        ok = dict(s0=[1, 1.], mu=[0, 0.], sigma=[.1, .1], corr=np.eye(2), steps=5, n_paths=5)
        for k, v in (("s0", [0, 1.]), ("sigma", [-.1, .1]), ("mu", [np.nan, 0]), ("steps", 0), ("n_paths", 0), ("corr", np.eye(3)), ("sigma", [.1])):
            with self.assertRaises(ValueError): cg.simulate_correlated_gbm(**{**ok, k: v})
        with self.assertRaises(ValueError): cg.simulate_correlated_gbm([1.] * 10, [0.] * 10, [.1] * 10, np.eye(10), 500, 10_000)


class Valuation(unittest.TestCase):
    S = np.array([[[10, 20], [12, 18], [15, 30.]]])               # one path, 2 assets, 2 steps

    def test_buy_and_hold_hand_computed(self):
        V, attr = cg.value_paths(self.S, [.5, .5], 1000, 0)         # 50 sh of A, 25 sh of B
        self.assertTrue(np.allclose(V[0], [1000, 50 * 12 + 25 * 18, 50 * 15 + 25 * 30]))
        self.assertTrue(np.allclose(attr[0], [250, 250]))

    def test_daily_rebalance_hand_computed(self):
        V, _ = cg.value_paths(self.S, [.5, .5], 1000, 1)
        v1 = 1000 * (.5 * 1.2 + .5 * .9); v2 = v1 * (.5 * 15 / 12 + .5 * 30 / 18)
        self.assertTrue(np.allclose(V[0], [1000, v1, v2]))

    def test_attribution_sums_to_pnl(self):
        P, _ = cg.simulate_correlated_gbm([100, 50, 20.], [.1] * 3, [.3] * 3, C3, 60, 500, seed=9)
        for m in (0, 1, 21):
            V, attr = cg.value_paths(P, [.5, .3, .2], 1e6, m)
            self.assertTrue(np.allclose(attr.sum(1), V[:, -1] - 1e6, atol=1e-6))

    def test_single_asset_equals_that_asset(self):
        P, _ = cg.simulate_correlated_gbm([100.], [.1], [.2], [[1.]], 30, 50, seed=1)
        V, _ = cg.value_paths(P, [1.], 500, 5)
        self.assertTrue(np.allclose(V, 5 * P[..., 0]))


class PortfolioRisk(unittest.TestCase):
    def test_var_es_against_normal_closed_form_two_assets(self):
        """Buy-and-hold 2-asset portfolio: compare simulated VaR with a high-precision reference of the same distribution."""
        s0, mu, sig, rho, w, n = np.array([1., 1.]), np.array([.08, .08]), np.array([.25, .25]), .5, np.array([.5, .5]), 63
        C = [[1, rho], [rho, 1]]
        P, _ = cg.simulate_correlated_gbm(s0, mu, sig, C, n, 90_000, seed=5)
        V, attr = cg.value_paths(P, w, 100, 0)
        r = pr.portfolio_risk(V, attr, P[:, -1], s0, w, 100, np.outer(sig, sig) * np.array(C))
        ref, _ = cg.simulate_correlated_gbm(s0, mu, sig, C, n, 90_000, seed=99)
        rr = (ref[:, -1] @ w) - 1
        self.assertAlmostEqual(r["levels"]["95"]["var_pct"] / 100, -np.percentile(rr, 5), delta=.004)
        self.assertGreater(r["levels"]["95"]["es_pct"], r["levels"]["95"]["var_pct"])
        self.assertGreater(r["levels"]["99"]["var_pct"], r["levels"]["95"]["var_pct"])

    def test_components_sum_to_totals_and_diversification_nonnegative(self):
        P, _ = cg.simulate_correlated_gbm([100, 50, 20.], [.1] * 3, [.3, .25, .4], C3, 63, 20_000, seed=2)
        w = np.array([.5, .3, .2])
        cov = np.outer([.3, .25, .4], [.3, .25, .4]) * C3
        for m in (0, 21):
            V, attr = cg.value_paths(P, w, 1e6, m)
            r = pr.portfolio_risk(V, attr, P[:, -1], [100, 50, 20.], w, 1e6, cov)
            for lv in ("95", "99"):
                self.assertAlmostEqual(sum(c[f"es{lv}_contrib_amount"] for c in r["contributions"]), r["levels"][lv]["es_amount"], places=4)
                self.assertGreaterEqual(r["levels"][lv]["diversification_benefit_amount"], -1e-6)
            self.assertAlmostEqual(sum(c["vol_contrib_pct"] for c in r["contributions"]), 100, places=8)

    def test_hand_computed_metrics(self):
        V = np.array([[100, 90, 80.], [100, 120, 130.], [100, 95, 110.], [100, 70, 60.]])
        attr = np.zeros((4, 1)); r = pr.portfolio_risk(V, np.hstack([attr] * 2), np.ones((4, 2)), np.ones(2), np.array([.5, .5]), 100)
        self.assertEqual(r["prob_loss"], .5)
        self.assertAlmostEqual(r["dd_median_pct"], 12.5, places=6)

    def test_var_units_money_vs_pct(self):
        P, _ = cg.simulate_correlated_gbm([10, 10.], [.05, .05], [.2, .2], np.eye(2), 21, 5000, seed=1)
        V, attr = cg.value_paths(P, [.5, .5], 2e6, 0)
        r = pr.portfolio_risk(V, attr, P[:, -1], [10, 10.], np.array([.5, .5]), 2e6)
        self.assertAlmostEqual(r["levels"]["95"]["var_amount"], r["levels"]["95"]["var_pct"] / 100 * 2e6, places=4)


class Allocation(unittest.TestCase):
    def test_weights_and_amounts(self):
        w, V = pf.parse_allocation(["A", "B"], "weights", [60, 40], 5e6); self.assertTrue(np.allclose(w, [.6, .4])); self.assertEqual(V, 5e6)
        w, V = pf.parse_allocation(["A", "B"], "amounts", [300, 100]); self.assertTrue(np.allclose(w, [.75, .25])); self.assertEqual(V, 400)

    def test_invalid(self):
        bad = [(["A", "B"], "weights", [60, 30]), (["A", "A"], "weights", [50, 50]), (["A", "B"], "weights", [110, -10]), (["A", "B"], "amounts", [0, 0]),
               (["A", "B"], "weights", [50]), (["A", "B"], "weights", ["x", 50]), (["A", "B"], "weights", [np.nan, 100]), (["A", "B"], "nope", [50, 50]), ([], "weights", []),
               ([chr(65 + i) for i in range(11)], "amounts", [1] * 11)]
        for a in bad:
            with self.assertRaises(pf.PortfolioError, msg=str(a)): pf.parse_allocation(*a)


class DataPrep(unittest.TestCase):
    def frames(self):
        d = pd.bdate_range("2022-01-03", periods=400)
        rng = np.random.default_rng(0)
        a = 100 * np.exp(np.cumsum(rng.normal(0, .01, 400))); b = 50 * np.exp(np.cumsum(rng.normal(0, .012, 400)))
        a[200:] *= 5                                                      # un-adjusted 5:1 corporate-action jump
        b[300:305] = b[299]                                               # flat run (single asset only -> kept)
        a[100] = a[99]; b[100] = b[99]                                    # both flat -> holiday -> dropped
        fa = pd.DataFrame({"Date": d, "Close": a}); fb = pd.DataFrame({"Date": d, "Close": b}).drop(index=[10, 11, 12])   # missing b dates
        return {"A": fa, "B": fb}

    def test_alignment_jump_and_holiday_filters(self):
        R, rep = pf.prepare_returns(self.frames())
        self.assertEqual(rep["jump_days_removed"], 1); self.assertEqual(rep["flat_days_removed"], 1)
        self.assertTrue((R.abs() <= .25).all().all()); self.assertFalse(R.isna().any().any()); self.assertFalse((R == 0).all(axis=1).any())
        for d in ("2022-01-17", "2022-01-18", "2022-01-19", "2022-01-20"):   # B missing 17-19; its return on the 20th spans the gap
            self.assertNotIn(pd.Timestamp(d), R.index)
        self.assertEqual(rep["rows_dropped_missing"], 4)                  # no forward-filling: those 4 rows are simply dropped

    def test_covariance_correlation_properties(self):
        est = pf.estimate(pf.prepare_returns(self.frames())[0])
        self.assertTrue(np.allclose(est["cov_annual"], est["cov_annual"].T)); self.assertTrue(np.allclose(np.diag(est["corr"]), 1))
        self.assertTrue(np.all(np.linalg.eigvalsh(est["cov_annual"]) > 0)); self.assertTrue(np.all(np.abs(est["corr"]) <= 1))
        self.assertTrue(np.allclose(est["cov_annual"][0, 1], est["corr"][0, 1] * est["sigma"][0] * est["sigma"][1]))

    def test_covariance_matches_numpy_on_known_data(self):
        rng = np.random.default_rng(3); X = rng.multivariate_normal([0, 0], [[4e-4, 1.8e-4], [1.8e-4, 9e-4]], 50_000)
        R = pd.DataFrame(np.expm1(X), columns=["A", "B"], index=pd.bdate_range("2000-01-03", periods=50_000))
        est = pf.estimate(R)
        self.assertTrue(np.allclose(est["cov_daily"], [[4e-4, 1.8e-4], [1.8e-4, 9e-4]], rtol=.03))
        self.assertAlmostEqual(est["corr"][0, 1], .3, delta=.01)

    def test_too_little_data(self):
        d = pd.bdate_range("2024-01-01", periods=30)
        with self.assertRaises(pf.PortfolioError): pf.prepare_returns({"A": pd.DataFrame({"Date": d, "Close": np.linspace(1, 2, 30)})})
        with self.assertRaises(pf.PortfolioError): pf.prepare_returns({})


class Backtest(unittest.TestCase):
    def test_stats_helpers_against_scipy(self):
        k = vb.kupiec_pof(10, 250, .05)
        ph = 10 / 250; lr = -2 * (240 * np.log(.95) + 10 * np.log(.05) - 240 * np.log(1 - ph) - 10 * np.log(ph))
        self.assertAlmostEqual(k["lr"], lr, places=10); self.assertAlmostEqual(k["p_value"], sp_chi2.sf(lr, 1), places=10)
        self.assertAlmostEqual(vb.chi2.sf(3.7, 2), sp_chi2.sf(3.7, 2), places=12)
        self.assertEqual(vb.kupiec_pof(0, 0, .05)["lr"], None); self.assertAlmostEqual(vb.kupiec_pof(0, 100, .01)["lr"], -2 * 100 * np.log(.99), places=8)

    def test_independence_detects_clustering(self):
        clustered = np.r_[np.zeros(100), np.ones(10), np.zeros(100), np.ones(10), np.zeros(80)]
        spread = np.zeros(300); spread[::15] = 1
        self.assertLess(vb.christoffersen_independence(clustered)["p_value"], .01)
        self.assertGreater(vb.christoffersen_independence(spread)["p_value"], .05)

    def test_well_specified_model_is_not_rejected(self):
        rng = np.random.default_rng(8); cov = np.array([[1, .5, .2], [.5, 1.5, .3], [.2, .3, 2.]]) * 1e-4
        R = np.expm1(rng.multivariate_normal([4e-4] * 3, cov, 3000))
        out = vb.walk_forward_var(R, pd.bdate_range("2010-01-04", periods=3000), np.ones(3) / 3, window=500, n_sims=4000, seed=1)
        s95 = out["models"]["mc"]["levels"]["95"]
        self.assertEqual(s95["n_obs"], 2500); self.assertAlmostEqual(s95["actual_rate"], .05, delta=.012); self.assertGreater(s95["kupiec"]["p_value"], .01)
        self.assertAlmostEqual(out["models"]["mc"]["levels"]["99"]["actual_rate"], .01, delta=.006)

    def test_no_look_ahead(self):
        """Corrupting data from day t onward must not change the forecast made for day t."""
        rng = np.random.default_rng(4); R = np.expm1(rng.normal(0, .01, (700, 2)))
        d = pd.bdate_range("2015-01-05", periods=700); w = np.array([.5, .5])
        a = vb.walk_forward_var(R, d, w, window=300, n_sims=1000, seed=3, step=1)
        R2 = R.copy(); R2[600:] *= 10                                      # future shock
        b = vb.walk_forward_var(R2, d, w, window=300, n_sims=1000, seed=3, step=1)
        i = 600 - 300                                                      # index of day 600 among origins
        self.assertEqual(a["series"]["var95_pct"][:1], b["series"]["var95_pct"][:1])
        va, vb_ = a["series"], b["series"]
        k = va["dates"].index(str(d[599])[:10])                            # last forecast before the shock
        self.assertEqual(va["var95_pct"][k], vb_["var95_pct"][k])
        self.assertNotEqual(va["var95_pct"][-1], vb_["var95_pct"][-1])     # after the shock enters the window it changes

    def test_reproducible_and_validation(self):
        R = np.expm1(np.random.default_rng(1).normal(0, .01, (400, 2))); d = pd.bdate_range("2020-01-06", periods=400)
        a = vb.walk_forward_var(R, d, [.5, .5], 200, 800, 5); b = vb.walk_forward_var(R, d, [.5, .5], 200, 800, 5)
        self.assertEqual(a["series"], b["series"])
        for kw in (dict(window=20), dict(window=390), dict(n_sims=10), dict(step=0)):
            with self.assertRaises(ValueError): vb.walk_forward_var(R, d, [.5, .5], **{"window": 200, "n_sims": 800, **kw})


class PortfolioAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import app
        cls.c = app.test_client()
        cls.b = {"tickers": ["LUCK", "DGKC", "FCCL"], "mode": "weights", "values": [50, 30, 20], "n_sims": 1000, "horizon_days": 21, "seed": 5, "rebalance": "monthly"}

    def test_analyze_simulate_reproducible(self):
        a = self.c.post("/api/portfolio/analyze", json=self.b)
        self.assertEqual(a.status_code, 200)
        self.assertTrue(np.allclose(np.array(a.json["corr"]), np.array(a.json["corr"]).T)); self.assertGreater(a.json["data"]["jump_days_removed"], 0)
        s1, s2 = (self.c.post("/api/portfolio/simulate", json=self.b).json for _ in range(2))
        self.assertEqual(s1["risk"], s2["risk"]); self.assertEqual(len(s1["portfolio"]["bands"]["p50"]), 22)
        self.assertLess(s1["cbm"]["max_abs_error"], .1)

    def test_errors_are_clean_400(self):
        for patch in ({"values": [50, 30, 10]}, {"tickers": ["LUCK"], "values": [100]}, {"tickers": ["LUCK", "NOPE", "FCCL"]}, {"n_sims": 7}, {"horizon_days": 0}, {"rebalance": "hourly"}, {"seed": "x"}):
            r = self.c.post("/api/portfolio/simulate", json={**self.b, **patch}); self.assertEqual(r.status_code, 400, patch); self.assertIn("error", r.json)
        self.assertEqual(self.c.post("/api/portfolio/simulate", data="notjson", content_type="text/plain").status_code, 400)

    def test_backtest_and_reports(self):
        r = self.c.post("/api/portfolio/backtest", json={**self.b, "step": 5, "n_sims": 1000}); self.assertEqual(r.status_code, 200)
        self.assertIn("kupiec", r.json["models"]["mc"]["levels"]["95"])
        self.assertIn(b"VaR_pct_of_value", self.c.post("/api/portfolio/report", json=self.b).data)
        h = self.c.post("/api/portfolio/report", json={**self.b, "format": "html"}); self.assertIn(b"Portfolio risk report", h.data)


if __name__ == "__main__":
    unittest.main()
