"""
Estimators for 2-dimensional sinusoidal signal models under heavy-tailed noise.

Model:
    y(m, n) = sum_{k=1}^p [A_k cos(lam_k * m + mu_k * n) + B_k sin(lam_k * m + mu_k * n)] + e(m, n)

Companion implementation to:
    Roy, S., Mitra, A., & Archak, N. K. (2023), arXiv:2301.03229 [math.ST].
"""

from __future__ import annotations

import numpy as np


def generate_2d_sinusoid(
    M: int,
    N: int,
    amplitudes: list[tuple[float, float]],
    frequencies: list[tuple[float, float]],
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a 2D sinusoidal field on an M x N integer lattice."""
    m = np.arange(1, M + 1, dtype=float)[:, None]
    n = np.arange(1, N + 1, dtype=float)[None, :]
    y = np.zeros((M, N), dtype=float)
    for (a_k, b_k), (lam_k, mu_k) in zip(amplitudes, frequencies):
        phase = lam_k * m + mu_k * n
        y += a_k * np.cos(phase) + b_k * np.sin(phase)
    if noise is not None:
        y = y + noise
    return y


def _design_matrix(M: int, N: int, lam: float, mu: float) -> np.ndarray:
    m = np.arange(1, M + 1, dtype=float)[:, None]
    n = np.arange(1, N + 1, dtype=float)[None, :]
    phase = (lam * m + mu * n).ravel()
    return np.column_stack([np.cos(phase), np.sin(phase)])


def coarse_frequency_init(y: np.ndarray, grid_size: int = 64) -> tuple[float, float]:
    """Initialize (lambda, mu) via coarse 2D periodogram / median-periodogram peak."""
    M, N = y.shape
    lams = np.linspace(0.15, np.pi - 0.15, grid_size)
    mus = np.linspace(0.15, np.pi - 0.15, grid_size)
    y_vec = y.ravel()
    # Center robustly using median so extreme heavy-tailed spikes do not dominate coarse search
    y_centered = y_vec - np.median(y_vec)
    # Clip at 3.5 * MAD for outlier-resistant initial periodogram scoring
    mad = np.median(np.abs(y_centered)) + 1e-8
    y_wins = np.clip(y_centered, -4.5 * mad, 4.5 * mad)

    best_score = -np.inf
    best_pair = (lams[0], mus[0])
    m = np.arange(1, M + 1, dtype=float)[:, None]
    n = np.arange(1, N + 1, dtype=float)[None, :]
    for lam in lams:
        for mu in mus:
            phase = (lam * m + mu * n).ravel()
            c_proj = float(np.dot(y_wins, np.cos(phase)))
            s_proj = float(np.dot(y_wins, np.sin(phase)))
            score = c_proj * c_proj + s_proj * s_proj
            if score > best_score:
                best_score = score
                best_pair = (float(lam), float(mu))
    return best_pair


def _irls_check_loss(
    X: np.ndarray, y: np.ndarray, tau: float = 0.5, max_iter: int = 40, eps: float = 1e-6
) -> np.ndarray:
    """Solve linear quantile / LAD regression via Iteratively Reweighted Least Squares (IRLS)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(max_iter):
        resid = y - X @ beta
        # Asymmetric check-loss IRLS weights: w_i = (tau if r_i >= 0 else 1-tau) / max(|r_i|, eps)
        tilt = np.where(resid >= 0.0, tau, 1.0 - tau)
        weights = tilt / np.maximum(np.abs(resid), eps)
        Xw = X * weights[:, None]
        lhs = Xw.T @ X + 1e-10 * np.eye(X.shape[1])
        rhs = Xw.T @ y
        beta_new = np.linalg.solve(lhs, rhs)
        if np.max(np.abs(beta_new - beta)) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _objective_value(
    y_vec: np.ndarray, M: int, N: int, lam: float, mu: float, method: str, tau: float
) -> tuple[float, np.ndarray]:
    X = _design_matrix(M, N, lam, mu)
    if method == "lse":
        beta, *_ = np.linalg.lstsq(X, y_vec, rcond=None)
        resid = y_vec - X @ beta
        loss = float(np.mean(resid * resid))
    elif method in ("lad", "rqe"):
        q = 0.5 if method == "lad" else tau
        beta = _irls_check_loss(X, y_vec, tau=q)
        resid = y_vec - X @ beta
        loss = float(np.mean(resid * (q - (resid < 0.0).astype(float))))
    else:
        raise ValueError(f"Unknown estimation method: {method}")
    return loss, beta


def fit_single_component(
    y: np.ndarray,
    method: str = "lad",
    tau: float = 0.5,
    init_freq: tuple[float, float] | None = None,
) -> dict[str, float]:
    """
    Estimate (A, B, lambda, mu) for a 1-component 2D sinusoidal model.

    Uses robust coarse grid initialization followed by multi-scale pattern search
    over (lambda, mu) with exact inner linear/IRLS estimation for (A, B).
    """
    M, N = y.shape
    y_vec = y.ravel()
    lam, mu = init_freq if init_freq is not None else coarse_frequency_init(y)
    best_loss, best_beta = _objective_value(y_vec, M, N, lam, mu, method, tau)

    # Local fine grid + geometric pattern refinement
    step = 0.04
    for _ in range(14):
        improved = False
        for d_lam in (-step, 0.0, step):
            for d_mu in (-step, 0.0, step):
                if d_lam == 0.0 and d_mu == 0.0:
                    continue
                cand_lam = float(np.clip(lam + d_lam, 0.05, np.pi - 0.05))
                cand_mu = float(np.clip(mu + d_mu, 0.05, np.pi - 0.05))
                loss, beta = _objective_value(y_vec, M, N, cand_lam, cand_mu, method, tau)
                if loss < best_loss:
                    best_loss = loss
                    best_beta = beta
                    lam, mu = cand_lam, cand_mu
                    improved = True
        if not improved:
            step *= 0.5

    return {
        "A": float(best_beta[0]),
        "B": float(best_beta[1]),
        "lambda": float(lam),
        "mu": float(mu),
        "loss": float(best_loss),
    }
