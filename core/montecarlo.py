"""Monte Carlo layer: summarise the distribution of simulated paths."""
import numpy as np
from .gbm import simulate_gbm, DT, MAX_STEPS

SIM_COUNTS = (100, 1000, 5000, 10000)
PCTS = (5, 25, 50, 75, 95)


def run(s0, mu, sigma, steps, n_sims, seed, tf="1D"):
    if n_sims not in SIM_COUNTS:
        raise ValueError(f"Simulations must be one of {list(SIM_COUNTS)}.")
    if tf not in DT:
        raise ValueError("Unknown time frame.")
    if not 1 <= steps <= MAX_STEPS[tf]:
        raise ValueError(f"Horizon must be between 1 and {MAX_STEPS[tf]} steps for this time frame.")
    return simulate_gbm(s0, mu, sigma, steps, n_sims, seed, dt=DT[tf])


def summary(final):
    p = np.percentile(final, PCTS)
    return {"mean": float(final.mean()), "median": float(np.median(final)), "min": float(final.min()),
            "max": float(final.max()), "std": float(final.std(ddof=1)) if len(final) > 1 else 0.0,
            "percentiles": {f"p{k}": float(v) for k, v in zip(PCTS, p)}}


def bands(paths):
    b = np.percentile(paths, PCTS, axis=0)
    return {f"p{k}": row.round(4).tolist() for k, row in zip(PCTS, b)}


def histogram(final, bins=36):
    c, e = np.histogram(final, bins=bins)
    return {"counts": c.tolist(), "edges": e.round(4).tolist()}


def scenarios(s0, sm):
    p = sm["percentiles"]
    return {k: {"label": lab, "price": p[q], "change": p[q] - s0, "change_pct": (p[q] / s0 - 1) * 100}
            for k, lab, q in (("bull", "Optimistic", "p95"), ("base", "Central", "p50"), ("bear", "Pessimistic", "p5"))}
