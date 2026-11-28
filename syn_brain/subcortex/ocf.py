"""Observer-controller models of cortex + thalamus / basal ganglia (after Wang et al., LCF / CRRP).

Conventions: x' = A x + w, w ~ N(0, Q) (white, continuous time). Stationary covariance Sigma solves
A Sigma + Sigma A' + Q = 0. "FC" = correlation matrix of Sigma (zero lag).

Two closed loops are implemented:
  lcf_acl()          the operator stated in LCF eq. (13): Acl = Ac + Bc Kc - Ks Bs'. As printed,
                     Ks = L Bs R^-1 is not dimensionally consistent (L is nc x ns, Bs must be
                     nc x ns for Ks Bs' to be nc x nc). We use Ks = L R^-1 (nc x ns), the only
                     reading that type-checks, and flag it in the report.
  observer_loop()    the textbook observer-based controller (separation principle): states
                     (x, xhat), u = Kc xhat, xhat' = Ac xhat + Bc u + L (y - C xhat), y = C x + v.
CRRP's plant (eq. 14): x' = Adiag x - Koff xhat + w with A* = Adiag - Koff from inverse Lyapunov.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_continuous_lyapunov


# ----------------------------------------------------------------------------- anatomy
def laplacian(sc: np.ndarray) -> np.ndarray:
    return np.diag(sc.sum(1)) - sc


def normalise_sc(sc: np.ndarray) -> np.ndarray:
    w = np.log1p(np.maximum(sc, 0))
    np.fill_diagonal(w, 0)
    w = 0.5 * (w + w.T)
    return w / np.abs(np.linalg.eigvalsh(laplacian(w))).max()


def synthetic_subcortex(dist: np.ndarray, ns: int = 31, seed: int = 0, width_mm: float = 25.0):
    """Synthetic cortex->subcortex (C, ns x nc) and subcortex->cortex (Bs, nc x ns) blocks.
    Each subcortical parcel samples a topographic cortical territory (Gaussian in tract distance
    around a random centre), as cortico-striatal / cortico-thalamic projections do; the return
    projection is the transpose with independent 30% log-normal jitter. Rows/cols unit-norm."""
    rng = np.random.default_rng(seed)
    nc = dist.shape[0]
    d = np.where(np.isfinite(dist), dist, np.nanmax(dist[np.isfinite(dist)]))
    centres = rng.choice(nc, ns, replace=False)
    C = np.exp(-(d[centres] / width_mm) ** 2)
    C *= rng.lognormal(0, 0.3, C.shape)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    Bs = C.T * rng.lognormal(0, 0.3, C.T.shape)
    Bs /= np.linalg.norm(Bs, axis=0, keepdims=True)
    return C, Bs


# ----------------------------------------------------------------------------- drift and gains
def drift_from_sc(sc_n: np.ndarray, gamma: float = 1.0, eps: float = 0.1) -> np.ndarray:
    """CRRP eq. (2): A0 = -gamma L_SC - eps I."""
    return -gamma * laplacian(sc_n) - eps * np.eye(sc_n.shape[0])


def astar_from_fc(fc: np.ndarray, q: float = 1.0, reg: float = 1e-3, skew: np.ndarray | None = None) -> np.ndarray:
    """Inverse Lyapunov: A* Sigma + Sigma A*' + q I = 0 with Sigma = FC (+ reg I).
    The symmetric solution is A* = -(q/2) Sigma^-1; EVERY A* = (S - q/2 I) Sigma^-1 with S skew
    also solves it (the inverse problem is not unique; pass `skew` to pick another one)."""
    S = fc + reg * np.eye(fc.shape[0])
    M = -0.5 * q * np.eye(fc.shape[0]) + (0 if skew is None else skew)
    return M @ np.linalg.inv(S)


def lqr_gain(A, B, Qc, Rc):
    """u = K x minimising int x'Qc x + u'Rc u  ->  K = -Rc^-1 B' P, closed loop A + B K."""
    P = solve_continuous_are(A, B, Qc, Rc)
    return -np.linalg.solve(Rc, B.T @ P)


def kalman_gain(A, C, Q, R):
    """Steady-state Kalman gain L = P C' R^-1, P from the filter Riccati equation (LCF eqs. 8-9)."""
    P = solve_continuous_are(A.T, C.T, Q, R)
    return P @ C.T @ np.linalg.inv(R), P


# ----------------------------------------------------------------------------- closed loops
def lcf_acl(Ac, Kc, L, Bs, R, Bc=None):
    """LCF eq. (13), read as Acl = Ac + Bc Kc - (L R^-1) Bs'."""
    Bc = np.eye(Ac.shape[0]) if Bc is None else Bc
    return Ac + Bc @ Kc - (L @ np.linalg.inv(R)) @ Bs.T


def observer_loop(Ac, Kc, L, C, Q, R, Bc=None):
    """Augmented (x, xhat) system of the textbook observer-based controller and its noise."""
    n = Ac.shape[0]
    Bc = np.eye(n) if Bc is None else Bc
    A = np.block([[Ac, Bc @ Kc], [L @ C, Ac + Bc @ Kc - L @ C]])
    Qa = np.zeros((2 * n, 2 * n))
    Qa[:n, :n] = Q
    Qa[n:, n:] = L @ R @ L.T
    return A, Qa


def crrp_loop(Astar, A0, L, C, Q, R):
    """CRRP eqs. (6), (13)-(14): x' = Adiag x - Koff xhat + w; xhat' = A0 xhat + L (C x + v - C xhat)."""
    n = Astar.shape[0]
    Adiag = np.diag(np.diag(Astar))
    Koff = -(Astar - Adiag)
    A = np.block([[Adiag, -Koff], [L @ C, A0 - L @ C]])
    Qa = np.zeros((2 * n, 2 * n))
    Qa[:n, :n] = Q
    Qa[n:, n:] = L @ R @ L.T
    return A, Qa


# ----------------------------------------------------------------------------- covariance and FC
def stationary_cov(A, Q):
    if np.linalg.eigvals(A).real.max() >= 0:
        raise ValueError("unstable closed loop")
    return solve_continuous_lyapunov(A, -Q)


def corr(S):
    d = np.sqrt(np.clip(np.diag(S), 1e-300, None))
    return S / np.outer(d, d)


def fc_model(A, Q, n_cortex=None):
    S = stationary_cov(A, Q)
    n = n_cortex or A.shape[0]
    return corr(S[:n, :n])


def lagged_corr(A, Q, tau, n_cortex=None):
    """Corr(x(t+tau), x(t)) = expm(A tau) Sigma, normalised by zero-lag variances (cortex block)."""
    S = stationary_cov(A, Q)
    n = n_cortex or A.shape[0]
    Ct = (expm(A * tau) @ S)[:n, :n]
    d = np.sqrt(np.diag(S)[:n])
    return Ct / np.outer(d, d)


def sample_fc(A, Q, T: int, dt: float = 0.72, seed: int = 0, n_cortex=None, burn: int = 200):
    """Finite-sample FC from the exact discretisation x_{k+1} = Phi x_k + e_k (TR = dt)."""
    rng = np.random.default_rng(seed)
    S = stationary_cov(A, Q)
    Phi = expm(A * dt)
    Qd = S - Phi @ S @ Phi.T
    Qd = 0.5 * (Qd + Qd.T)
    w, V = np.linalg.eigh(Qd)
    Lq = V * np.sqrt(np.clip(w, 0, None))
    x = np.linalg.cholesky(S + 1e-12 * np.eye(len(S))) @ rng.standard_normal(len(S))
    out = np.empty((T, len(S)))
    for k in range(T + burn):
        x = Phi @ x + Lq @ rng.standard_normal(len(S))
        if k >= burn:
            out[k - burn] = x
    n = n_cortex or A.shape[0]
    return np.corrcoef(out[:, :n].T), out[:, :n]


def fit_r(fc_a, fc_b):
    iu = np.triu_indices_from(fc_a, 1)
    return float(np.corrcoef(fc_a[iu], fc_b[iu])[0, 1])
