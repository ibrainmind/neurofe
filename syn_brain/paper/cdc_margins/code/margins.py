"""Numerical core for the CDC margins paper (step S2).

Equilibria, composite local slopes, loop gains, open loop L(jw), fold margin m_F, modulus margin
m_M and its frequency w*, Nyquist winding number, the transfer functions T_E(s) (pulse into the
E channel, as in neurofe) and T_I(s) (pulse routed into the I channel, node.py `to_i` > 0), and
exact (ZOH) pulse / impulse responses of those transfer functions.

Conventions (theory/theory.txt):
  states x = (P, E, I, Pv, Ev, Iv); output y = gain * 5e-4 * (E - I) (node units, gain = ||lm||);
  input u enters as k*u OUTSIDE the tanh of the E channel (and to_i*k*u outside the tanh of the I
  channel); tonic drive p enters the E channel outside the tanh.
  N_a = a^2/(s+a)^2, N_b = b^2/(s+b)^2;  L = lamE N_a^2 - lamI N_a N_b;
  T_E = kappa a^2 (s+a)^2 (s+b)^2 / D,  kappa = gain*5e-4*k*A/a;
  T_I = -gain*5e-4*k*B*b (s+a)^4 / D;
  D(s) = (s+a)^4 (s+b)^2 - lamE a^4 (s+b)^2 + lamI a^2 b^2 (s+a)^2.
  m_F = 1 - lamE + lamI;  m_M = min_w |1 - L(jw)|;  Z_nyq = number of RHP roots of D from the
  phase of 1 - L(jw) (argument principle; L has no RHP poles):  Z = -Delta arg_{w in [0, inf)} / pi.
  Signed modulus margin m_M_signed = +m_M if Z_nyq == 0 else -m_M (m_M > 0 alone does not certify
  stability; theory.txt F3).

Everything here is numpy/scipy (no torch) and works for arbitrary parameter dicts theta.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

from syn_brain.core.node import NOMINAL as _NODE_NOMINAL

U_BOUND = 500.0
S2O = 5e-4
NOM = {n: float(v) for n, v in _NODE_NOMINAL.items()}     # effective nominal values (a=101, b=51, ...)
STUDY_POINTS = {"balanced": (1.0, 150.0), "E-dominant": (1.87, 105.0), "I-dominant": (0.53, 240.0)}

# frequency grid for margins / winding: w = 0 plus a dense log grid up to 2 pi * 1 kHz
W_GRID = np.concatenate([[0.0], np.logspace(-2, np.log10(2 * np.pi * 1000.0), 30000)])


# ============================================================================ parameters
def theta_for(m: float = 1.0, base: dict | None = None) -> dict:
    """E/I balance multiplier m (explainer convention): c1, c2 x sqrt(m); c3, c4 / sqrt(m)."""
    t = dict(NOM if base is None else base)
    s_ = np.sqrt(m)
    t["c1"] *= s_; t["c2"] *= s_; t["c3"] /= s_; t["c4"] /= s_
    return t


def S_(z, t):
    return t["vmax"] / (1 + np.exp(t["r"] * (t["v0"] - z)))


def dS_(z, t):
    q = S_(z, t)
    return t["r"] * q * (1 - q / t["vmax"])


def rhs(x, t, p, uE=0.0, uI=0.0):
    """Continuous-time JR node, literal transcription of node.py `sub` (divided by DT).

    uE, uI are the k-scaled inputs added OUTSIDE the tanh of the E and I channels
    (node.py: uE = k*u + tonic, uI = to_i*k*u); p is the tonic drive.
    """
    P, E, I, Pv, Ev, Iv = x
    rP = U_BOUND * np.tanh(S_(E - I, t) / U_BOUND)
    rE = U_BOUND * np.tanh(t["c2"] * S_(t["c1"] * P, t) / U_BOUND) + p + uE
    rI = U_BOUND * np.tanh(t["c4"] * S_(t["c3"] * P, t) / U_BOUND) + uI
    a, b, A, B = t["a"], t["b"], t["A"], t["B"]
    return np.array([Pv, Ev, Iv,
                     A * a * rP - 2 * a * Pv - a * a * P,
                     A * a * rE - 2 * a * Ev - a * a * E,
                     B * b * rI - 2 * b * Iv - b * b * I])


# ============================================================================ equilibria
def _EI(P, t, p):
    U = U_BOUND
    return (t["A"] / t["a"] * (U * np.tanh(t["c2"] * S_(t["c1"] * P, t) / U) + p),
            t["B"] / t["b"] * U * np.tanh(t["c4"] * S_(t["c3"] * P, t) / U))


def _g(P, t, p):
    E, I = _EI(P, t, p)
    return t["A"] / t["a"] * U_BOUND * np.tanh(S_(E - I, t) / U_BOUND) - P


def equilibria(t: dict, p: float, n_grid: int = 100000) -> list[np.ndarray]:
    """All fixed points (scalar root search in P on a fine grid + brentq), sorted by v = E - I ascending.

    P* = (A/a) beta(S(E - I)) lies in [0, (A/a) vmax]; the grid is 100k points (the explainer uses 6k),
    which resolves root pairs closer than ~2e-6 in P (near folds).
    """
    Pmax = t["A"] / t["a"] * t["vmax"] * 1.02
    Ps = np.linspace(0.0, Pmax, n_grid)
    gs = _g(Ps, t, p)
    out = []
    for i in np.where(np.sign(gs[:-1]) != np.sign(gs[1:]))[0]:
        P = brentq(_g, Ps[i], Ps[i + 1], args=(t, p), xtol=1e-15, rtol=1e-15)
        E, I = _EI(P, t, p)
        out.append(np.array([P, E, I, 0.0, 0.0, 0.0]))
    out.sort(key=lambda x: x[1] - x[2])
    return out


def active_equilibrium(t: dict, p: float) -> np.ndarray:
    """Largest-v fixed point (the explainer's 'active' state)."""
    return equilibria(t, p)[-1]


# ============================================================================ linearisation
def slopes(t: dict, x: np.ndarray) -> tuple[float, float, float]:
    """Composite local slopes incl. the tanh bound: sigma_P, sigma_E, sigma_I (theory.txt 2.1)."""
    P, E, I = x[:3]
    sech2 = lambda w: 1.0 / np.cosh(w / U_BOUND) ** 2                     # noqa: E731
    sP = sech2(S_(E - I, t)) * dS_(E - I, t)
    sE = sech2(t["c2"] * S_(t["c1"] * P, t)) * t["c2"] * t["c1"] * dS_(t["c1"] * P, t)
    sI = sech2(t["c4"] * S_(t["c3"] * P, t)) * t["c4"] * t["c3"] * dS_(t["c3"] * P, t)
    return float(sP), float(sE), float(sI)


def loop(t: dict, x: np.ndarray, gain: float = 1.0) -> dict:
    """Identifiable quantities eta = (kappa, a, b, lamE, lamI) and kappa_I at equilibrium x."""
    sP, sE, sI = slopes(t, x)
    lamE = (t["A"] / t["a"]) ** 2 * sP * sE
    lamI = (t["A"] / t["a"]) * (t["B"] / t["b"]) * sP * sI
    kappa = gain * S2O * t["k"] * t["A"] / t["a"]
    kappa_I = gain * S2O * t["k"] * t["B"] / t["b"]            # T_I = -kappa_I N_b / (1 - L)
    return dict(a=t["a"], b=t["b"], lamE=float(lamE), lamI=float(lamI), kappa=kappa, kappa_I=kappa_I,
                sigma_P=sP, sigma_E=sE, sigma_I=sI)


def jacobian_analytic(t: dict, x: np.ndarray) -> np.ndarray:
    sP, sE, sI = slopes(t, x)
    a, b, A, B = t["a"], t["b"], t["A"], t["B"]
    J = np.zeros((6, 6))
    J[0, 3] = J[1, 4] = J[2, 5] = 1.0
    J[3] = [-a * a, A * a * sP, -A * a * sP, -2 * a, 0, 0]
    J[4] = [A * a * sE, -a * a, 0, 0, -2 * a, 0]
    J[5] = [B * b * sI, 0, -b * b, 0, 0, -2 * b]
    return J


def jacobian_fd(t: dict, x: np.ndarray, p: float, h: float = 1e-6) -> np.ndarray:
    """Central finite-difference Jacobian of the literal RHS (independent of the slope formulas)."""
    J = np.zeros((6, 6))
    for j in range(6):
        dx = np.zeros(6); dx[j] = h * max(1.0, abs(x[j]))
        J[:, j] = (rhs(x + dx, t, p) - rhs(x - dx, t, p)) / (2 * dx[j])
    return J


def input_columns(t: dict) -> tuple[np.ndarray, np.ndarray]:
    """Input columns for u (E channel, scaled by k) and u routed into the I channel (per unit to_i)."""
    BE = np.zeros(6); BE[4] = t["A"] * t["a"] * t["k"]
    BI = np.zeros(6); BI[5] = t["B"] * t["b"] * t["k"]
    return BE, BI


def output_row(gain: float = 1.0) -> np.ndarray:
    return gain * S2O * np.array([0, 1, -1, 0, 0, 0.0])


# ============================================================================ transfer functions
def D_coeffs(a, b, lamE, lamI) -> np.ndarray:
    base = np.polymul(np.poly([-a] * 4), np.poly([-b] * 2))
    corr = -lamE * a ** 4 * np.poly([-b, -b]) + lamI * a ** 2 * b ** 2 * np.poly([-a, -a])
    out = base.copy()
    out[-3:] += corr
    return out


def T_E(q: dict) -> tuple[np.ndarray, np.ndarray]:
    a, b = q["a"], q["b"]
    num = q["kappa"] * a ** 2 * np.polymul(np.poly([-a] * 2), np.poly([-b] * 2))
    return num, D_coeffs(a, b, q["lamE"], q["lamI"])


def T_I(q: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pulse routed into the I channel: y = -kappa_I N_b/(1 - L) u_I = -kappa_I b^2 (s+a)^4 / D."""
    a, b = q["a"], q["b"]
    num = -q["kappa_I"] * b ** 2 * np.poly([-a] * 4)
    return num, D_coeffs(a, b, q["lamE"], q["lamI"])


def L_jw(w, a, b, lamE, lamI):
    s = 1j * np.asarray(w, dtype=float)
    Na, Nb = a ** 2 / (s + a) ** 2, b ** 2 / (s + b) ** 2
    return lamE * Na ** 2 - lamI * Na * Nb


def margins(a, b, lamE, lamI, w_grid: np.ndarray = W_GRID) -> dict:
    """m_F, m_M, w*, f*, Nyquist count Z of RHP closed-loop poles, signed modulus margin."""
    mF = 1.0 - lamE + lamI
    F = 1.0 - L_jw(w_grid, a, b, lamE, lamI)
    g = np.abs(F)
    i = int(np.argmin(g))
    if 0 < i < len(w_grid) - 1:
        rr = minimize_scalar(lambda q: abs(1 - L_jw(q, a, b, lamE, lamI)), bounds=(w_grid[i - 1], w_grid[i + 1]),
                             method="bounded", options={"xatol": 1e-10})
        wstar, mM = float(rr.x), float(min(rr.fun, g[i]))
    else:
        wstar, mM = float(w_grid[i]), float(g[i])
    ph = np.unwrap(np.angle(F))
    dphi = float(ph[-1] - ph[0])                 # 1 - L(j inf) = 1 (arg 0 mod 2pi)
    Zf = -dphi / np.pi
    Z = int(round(Zf))
    return dict(m_F=float(mF), m_M=mM, w_star=wstar, f_star_Hz=wstar / (2 * np.pi), Z_nyq=Z,
                Z_nyq_residual=float(abs(Zf - Z)), m_M_signed=mM if Z == 0 else -mM,
                stable_nyq=bool(Z == 0))


def analyse_point(m: float, p: float, base: dict | None = None, fd_eigs: bool = True) -> list[dict]:
    """Every equilibrium at (m, p): v*, loop gains, margins, and eigenvalue stability (FD Jacobian)."""
    t = theta_for(m, base)
    out = []
    for x in equilibria(t, p):
        q = loop(t, x)
        mg = margins(q["a"], q["b"], q["lamE"], q["lamI"])
        J = jacobian_fd(t, x, p) if fd_eigs else jacobian_analytic(t, x)
        ev = np.linalg.eigvals(J)
        lead = ev[np.argmax(ev.real)]
        out.append(dict(v=float(x[1] - x[2]), P=float(x[0]), lamE=q["lamE"], lamI=q["lamI"], **mg,
                        eig_re_max=float(lead.real), eig_f_Hz=float(abs(lead.imag) / (2 * np.pi)),
                        stable_eig=bool(lead.real < 0)))
    return out


# ============================================================================ time responses (exact ZOH)
def _ss(num, den):
    from scipy.signal import tf2ss
    return tf2ss(num, den)


def pulse_response(num, den, t_end: float, dt: float, width: float, amp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact response of num/den to a boxcar of height amp on [0, width), sampled every dt on [0, t_end].

    width must be a multiple of dt. Exact because the input is piecewise constant on the dt grid
    (ZOH discretisation with the matrix exponential).
    """
    A, B, C, Dd = _ss(num, den)
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1)); M[:n, :n] = A * dt; M[:n, n:] = B * dt
    E = expm(M)
    Ad, Bd = E[:n, :n], E[:n, n:]
    N = int(round(t_end / dt)); nw = int(round(width / dt))
    x = np.zeros((n, 1)); ys = [float((C @ x)[0, 0])]
    for i in range(N):
        x = Ad @ x + Bd * (amp if i < nw else 0.0)
        ys.append(float((C @ x)[0, 0]))
    return np.arange(N + 1) * dt, np.array(ys)


def impulse_response(num, den, t_end: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """h(t) = C e^{At} B on [0, t_end] (num strictly proper)."""
    A, B, C, Dd = _ss(num, den)
    Ad = expm(A * dt)
    N = int(round(t_end / dt))
    x = B.copy(); ys = [float((C @ x)[0, 0])]
    for _ in range(N):
        x = Ad @ x
        ys.append(float((C @ x)[0, 0]))
    return np.arange(N + 1) * dt, np.array(ys)
