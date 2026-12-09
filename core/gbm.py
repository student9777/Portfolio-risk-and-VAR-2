"""Geometric Brownian Motion engine.

    S(t+dt) = S(t) * exp[(mu - sigma^2/2) dt + sigma sqrt(dt) Z],   Z ~ N(0,1)

mu and sigma are ANNUALISED, dt is in years (1/252 = one trading day).
"""
import numpy as np

TRADING_DAYS = 252
DT = {"1D": 1 / TRADING_DAYS, "1W": 5 / TRADING_DAYS, "1M": 21 / TRADING_DAYS}
MAX_STEPS = {"1D": 1260, "1W": 260, "1M": 60}


def simulate_gbm(s0, mu, sigma, steps, n_paths, seed=None, dt=1 / TRADING_DAYS):
    """Array (n_paths, steps+1); column 0 is s0. Exact discretisation (no Euler error)."""
    for name, v in (("initial price", s0), ("return", mu), ("volatility", sigma)):
        if v is None or not np.isfinite(v):
            raise ValueError(f"{name.capitalize()} must be a finite number.")
    if s0 <= 0:
        raise ValueError("Initial price must be greater than zero.")
    if sigma < 0:
        raise ValueError("Volatility cannot be negative.")
    if int(steps) < 1 or int(n_paths) < 1:
        raise ValueError("Steps and simulations must be positive whole numbers.")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((int(n_paths), int(steps)))
    log_inc = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    paths = np.empty((int(n_paths), int(steps) + 1))
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.exp(np.cumsum(log_inc, axis=1))
    return paths


def theoretical(s0, mu, sigma, steps, dt=1 / TRADING_DAYS):
    """Closed-form moments of S_T (used to verify the simulator)."""
    t = steps * dt
    return {
        "mean": s0 * np.exp(mu * t),
        "median": s0 * np.exp((mu - 0.5 * sigma ** 2) * t),
        "log_mean": (mu - 0.5 * sigma ** 2) * t,
        "log_var": sigma ** 2 * t,
    }
