"""Network stability: equilibrium, linearisation, delay-independent small-gain certificate,
simulation screen, and screened teacher draws.

Certificate (sufficient, holds for ALL conduction delays). Write node i as a 6-state system
linearised at its own equilibrium, with the Laplacian self term -g*d_i*E_i kept INSIDE the node
(it is local and undelayed), input u_i = the neighbour coupling sum entering the E channel, and
output E_i. Let G_i(s) be that transfer function and phi_j' the slope of what node j sends
(1 for Laplacian, S'(E_j*) for rate coupling). The network closes the loop
    E = diag(G_i(s)) * g * (W o e^{-s tau}) * diag(phi') * E.
Because |e^{-jw tau}| = 1 and entrywise |M| bounds the spectral radius,
    every J_i Hurwitz  and  sup_w rho( diag|G_i(jw)| g W diag(phi') ) < 1
implies no characteristic root in the closed right half plane for any delays.
sg_index = sup_w rho(...): < 1 certified; >= 1 not certified (not necessarily unstable).
core/stability.py gives the complementary NECESSARY test (delay-free Laplacian modes);
simulation_screen() covers the gap.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import fsolve

from syn_brain.core import diffsim as ds
from syn_brain.core.params import FIXED_RAW, draw_teacher
from . import refsim

A_, B_ = FIXED_RAW["A"], FIXED_RAW["B"]
VMAX, V0, R = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"]


def _S(v):
    return VMAX / (1 + np.exp(R * (V0 - v)))


def _Sp(v):
    s = _S(v)
    return R * s * (1 - s / VMAX)


def _beta(w, U):
    return U * np.tanh(w / U)


def _betap(w, U):
    return 1.0 / np.cosh(w / U) ** 2


def _coupling_static(E, W, coupling, s_bar):
    if coupling == "laplacian":
        return W @ E - W.sum(1) * E
    if coupling == "non_diffusive":
        return W @ _S(E)
    return W @ (_S(E) - s_bar)


def network_equilibrium(theta: dict, net: ds.Net, coupling: str = "laplacian", U: float = ds.U_BOUND,
                        x0: np.ndarray | None = None) -> dict:
    """Static equilibrium (P, E, I per node) with tonic drive 0, solved from a settled start."""
    th = {k: float(v) for k, v in theta.items()}
    a, b, g = th["a"], th["b"], th["g"]
    c1, c2, c3, c4 = th["c1"], th["c2"], th["c3"], th["c4"]
    W = net.w_n.numpy().astype(float)
    N = W.shape[0]
    s_bar = refsim.quiet_rate(th) if coupling == "non_diffusive_centred" else None

    def F(x):
        P, E, I = x[:N], x[N:2 * N], x[2 * N:]
        rE = g * _coupling_static(E, W, coupling, s_bar) + c2 * _S(c1 * P)
        return np.concatenate([P - A_ / a * _beta(_S(E - I), U),
                               E - A_ / a * _beta(rE, U),
                               I - B_ / b * _beta(c4 * _S(c3 * P), U)])

    if x0 is None:
        from syn_brain.core.stability import quiet_fixed_point
        roots = quiet_fixed_point(th)
        P0, E0, I0 = roots[0] if roots else (0.0, 0.0, 0.0)
        x0 = np.concatenate([np.full(N, P0), np.full(N, E0), np.full(N, I0)])
    x, info, ier, msg = fsolve(F, x0, full_output=True, xtol=1e-12)
    res = float(np.abs(F(x)).max())
    return {"P": x[:N], "E": x[N:2 * N], "I": x[2 * N:], "residual": res, "converged": bool(ier == 1 and res < 1e-8),
            "s_bar": s_bar}


def node_models(theta: dict, net: ds.Net, eq: dict, coupling: str = "laplacian", U: float = ds.U_BOUND):
    """Per-node (J_i, B_i, C) and sender slopes phi', linearised at the equilibrium."""
    th = {k: float(v) for k, v in theta.items()}
    a, b, g = th["a"], th["b"], th["g"]
    c1, c2, c3, c4 = th["c1"], th["c2"], th["c3"], th["c4"]
    W = net.w_n.numpy().astype(float)
    d = W.sum(1)
    P, E, I = eq["P"], eq["E"], eq["I"]
    rE = g * _coupling_static(E, W, coupling, eq.get("s_bar")) + c2 * _S(c1 * P)
    models = []
    for i in range(W.shape[0]):
        sP = _betap(_S(E[i] - I[i]), U) * _Sp(E[i] - I[i])
        bE = _betap(rE[i], U)
        sE = bE * c2 * c1 * _Sp(c1 * P[i])
        sI = _betap(c4 * _S(c3 * P[i]), U) * c4 * c3 * _Sp(c3 * P[i])
        J = np.zeros((6, 6))
        J[0, 3] = J[1, 4] = J[2, 5] = 1.0
        J[3, 0], J[3, 1], J[3, 2], J[3, 3] = -a ** 2, A_ * a * sP, -A_ * a * sP, -2 * a
        J[4, 0], J[4, 1], J[4, 4] = A_ * a * sE, -a ** 2, -2 * a
        if coupling == "laplacian":
            J[4, 1] += -A_ * a * bE * g * d[i]          # local, undelayed self term
        J[5, 0], J[5, 2], J[5, 5] = B_ * b * sI, -b ** 2, -2 * b
        Bi = np.zeros(6); Bi[4] = A_ * a * bE
        models.append((J, Bi))
    phi = np.ones(W.shape[0]) if coupling == "laplacian" else _Sp(E)
    return models, phi


def small_gain_certificate(theta: dict, net: ds.Net, coupling: str = "laplacian", U: float = ds.U_BOUND,
                           w_grid: np.ndarray | None = None, eq: dict | None = None) -> dict:
    eq = eq or network_equilibrium(theta, net, coupling, U)
    models, phi = node_models(theta, net, eq, coupling, U)
    W = net.w_n.numpy().astype(float)
    g = float(theta["g"])
    local_re = max(float(np.linalg.eigvals(J).real.max()) for J, _ in models)
    w_grid = np.concatenate([[0.0], np.logspace(-1, 4.5, 400)]) if w_grid is None else w_grid
    C = np.zeros(6); C[1] = 1.0
    worst, w_at = 0.0, 0.0
    for w in w_grid:
        Gabs = np.array([abs(C @ np.linalg.solve(1j * w * np.eye(6) - J, Bi)) for J, Bi in models])
        M = (Gabs[:, None] * g * W) * phi[None, :]
        rho = float(np.abs(np.linalg.eigvals(M)).max())
        if rho > worst:
            worst, w_at = rho, w
    return {"local_max_re": local_re, "local_stable": local_re < 0, "sg_index": worst,
            "sg_freq_hz": w_at / (2 * np.pi), "certified": bool(local_re < 0 and worst < 1),
            "eq_converged": eq["converged"]}


def simulation_screen(theta: dict, net: ds.Net, ki_row: np.ndarray, coupling: str = "laplacian",
                      selfterm: str = "substep", U: float = 1e6, amp: float = 1000.0, T_ms: int = 3000,
                      warmup_ms: int = 1000, dt: float = 1e-4) -> dict:
    """Pulse one site, run T_ms with the clip effectively off; stable if finite and the late rms
    (last 500 ms) is < 10% of the early rms (100-600 ms after the pulse). dt < 1e-4 checks whether
    an instability is a property of the equations or of the 0.1 ms Euler step."""
    proto = ds.Protocol(ki=ki_row[None, :], amp=np.array([amp]), T=T_ms, warmup_ms=warmup_ms)
    eeg, v = refsim.run_reference(theta, net, proto, coupling=coupling, selfterm=selfterm, U=U, return_v=True,
                                        dt=dt, hidden=int(round(1e-3 / dt)))
    v = v[:, 0, :]
    if not np.isfinite(v).all():
        return {"stable": False, "finite": False, "decay_ratio": float("inf")}
    early = v[210:710] - v[210:710].mean(0)
    late = v[-500:] - v[-500:].mean(0)
    ratio = float(np.sqrt((late ** 2).mean()) / max(np.sqrt((early ** 2).mean()), 1e-12))
    f = np.fft.rfftfreq(500, 1e-3)
    spec = (np.abs(np.fft.rfft(late, axis=0)) ** 2).sum(1)
    return {"stable": ratio < 0.1, "finite": True, "decay_ratio": ratio, "late_rms": float(np.sqrt((late ** 2).mean())),
            "late_peak_hz": float(f[np.argmax(spec[1:]) + 1])}


def screen_teacher(theta: dict, net: ds.Net, ki_row: np.ndarray, coupling: str = "laplacian") -> dict:
    """Certificate first; simulation screen as the deciding test when not certified."""
    cert = small_gain_certificate(theta, net, coupling)
    sim = simulation_screen(theta, net, ki_row, coupling)
    accept = bool(cert["local_stable"] and sim["stable"])
    return {"accept": accept, "certified": cert["certified"], "certificate": cert, "simulation": sim}


def draw_screened_teachers(n: int, net: ds.Net, ki_row: np.ndarray, coupling: str = "laplacian",
                           spread: float = 0.5, seed0: int = 0, g_override: float | None = None,
                           max_tries: int = 200) -> list[dict]:
    """First n seeds >= seed0 whose teacher passes screen_teacher. Records rejected seeds too."""
    out, seed = [], seed0
    while len([o for o in out if o["accept"]]) < n and seed < seed0 + max_tries:
        th = dict(draw_teacher(net.n, seed=seed, spread=spread).effective)
        if g_override is not None:
            th["g"] = g_override
        rep = screen_teacher(th, net, ki_row, coupling)
        out.append({"seed": seed, "theta": {k: float(v) for k, v in th.items()}, **rep})
        seed += 1
    return out
