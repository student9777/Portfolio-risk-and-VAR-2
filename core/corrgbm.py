"""Correlated Brownian motion (Cholesky) and multi-asset GBM.

    dW = L Z sqrt(dt),   L L' = C (correlation matrix),   Z ~ N(0, I)       => Cov(dW) = C dt
    S_i(t+dt) = S_i(t) exp[(mu_i - sigma_i^2/2) dt + sigma_i dW_i]           (exact discretisation)

mu, sigma ANNUALISED; dt in years. Paths have shape (n_paths, steps+1, n_assets).
"""
import numpy as np

MAX_ELEMENTS = 12_000_000          # n_paths * (steps+1) * n_assets : keeps memory bounded on small hosts


def cholesky_factor(corr, tol=1e-8):
    """Lower-triangular L with L L' = corr. A matrix that is symmetric but numerically not positive definite
    (e.g. perfectly collinear assets) is repaired by clipping eigenvalues and re-normalising to unit diagonal;
    the repair is reported, never hidden."""
    C = np.array(corr, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("Correlation matrix must be square.")
    if not np.all(np.isfinite(C)):
        raise ValueError("Correlation matrix contains non-finite values.")
    if np.abs(C - C.T).max() > 1e-6:
        raise ValueError("Correlation matrix must be symmetric.")
    if np.abs(np.diag(C) - 1).max() > 1e-6 or np.abs(C).max() > 1 + 1e-6:
        raise ValueError("Correlation matrix needs a unit diagonal and entries within [-1, 1].")
    C = (C + C.T) / 2
    min_eig = float(np.linalg.eigvalsh(C).min())
    try:
        return np.linalg.cholesky(C), {"repaired": False, "min_eigenvalue": min_eig, "max_abs_change": 0.0}
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C)
        C2 = (V * np.clip(w, 1e-8, None)) @ V.T
        d = np.sqrt(np.diag(C2))
        C2 = C2 / np.outer(d, d)
        np.fill_diagonal(C2, 1.0)
        return np.linalg.cholesky(C2), {"repaired": True, "min_eigenvalue": min_eig, "max_abs_change": float(np.abs(C2 - C).max())}


def correlated_increments(L, steps, n_paths, dt, rng):
    """dW = L Z sqrt(dt); array (n_paths, steps, k)."""
    z = rng.standard_normal((int(n_paths), int(steps), L.shape[0]))
    return (z @ L.T) * np.sqrt(dt)


def simulate_correlated_gbm(s0, mu, sigma, corr, steps, n_paths, seed=None, dt=1 / 252, w_sample=0):
    """Returns (paths, info). info['w_sample'] holds cumulative correlated Brownian paths of the first
    `w_sample` simulations, shape (w_sample, steps+1, k)."""
    s0, mu, sigma = (np.asarray(a, dtype=float) for a in (s0, mu, sigma))
    k = len(s0)
    if not (mu.shape == sigma.shape == (k,)):
        raise ValueError("s0, mu and sigma must have one entry per asset.")
    if not (np.all(np.isfinite(s0)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma))):
        raise ValueError("Prices, drifts and volatilities must be finite numbers.")
    if np.any(s0 <= 0):
        raise ValueError("Initial prices must be greater than zero.")
    if np.any(sigma < 0):
        raise ValueError("Volatility cannot be negative.")
    steps, n_paths = int(steps), int(n_paths)
    if steps < 1 or n_paths < 1:
        raise ValueError("Steps and simulations must be positive whole numbers.")
    if n_paths * (steps + 1) * k > MAX_ELEMENTS:
        raise ValueError(f"Simulation too large for {k} assets: reduce paths or horizon "
                         f"(paths x steps x assets must be at most {MAX_ELEMENTS:,}).")
    L, info = cholesky_factor(corr)
    if L.shape[0] != k:
        raise ValueError("Correlation matrix size does not match the number of assets.")
    rng = np.random.default_rng(seed)
    dW = correlated_increments(L, steps, n_paths, dt, rng)
    if w_sample:
        m = min(int(w_sample), n_paths)
        info["w_sample"] = np.concatenate([np.zeros((m, 1, k)), np.cumsum(dW[:m], axis=1)], axis=1)
    dW *= sigma                                                       # sigma_i dW_i
    dW += (mu - 0.5 * sigma ** 2) * dt
    np.cumsum(dW, axis=1, out=dW)
    np.exp(dW, out=dW)
    paths = np.empty((n_paths, steps + 1, k))
    paths[:, 0, :] = s0
    paths[:, 1:, :] = dW * s0
    return paths, info


def value_paths(S, w, V0, rebalance_every=0):
    """Portfolio value along every path. rebalance_every=0: buy-and-hold; m>0: weights reset to `w` every m steps.
    Returns (V (n, steps+1), attribution (n, k)) where attribution[:, i] is asset i's exact contribution to the
    final P&L (sums to V_T - V0 on every path)."""
    S = np.asarray(S, dtype=float)
    n, T1, k = S.shape
    T = T1 - 1
    w = np.asarray(w, dtype=float)
    m = int(rebalance_every) if rebalance_every else T
    V = np.empty((n, T1))
    V[:, 0] = V0
    attr = np.zeros((n, k))
    Vs, t0 = np.full(n, float(V0)), 0
    while t0 < T:
        t1 = min(t0 + m, T)
        ratio = S[:, t0:t1 + 1, :] / S[:, t0:t0 + 1, :]
        V[:, t0:t1 + 1] = Vs[:, None] * (ratio @ w)
        attr += Vs[:, None] * w * (ratio[:, -1, :] - 1.0)
        Vs, t0 = V[:, t1].copy(), t1
    return V, attr
