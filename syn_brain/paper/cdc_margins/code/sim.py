"""Torch JR node simulator with a configurable Euler step (step S4).

Same equations, input routing (k*u outside the tanh of the E channel, to_i*k*u into the I channel, tonic drive
p into the E channel), readout (gain * 5e-4 * (E - I), 1 ms samples, baseline-corrected over the first PRE
samples) and settle-from-zero convention as syn_brain/core/node.py `simulate_rows`, but:
  * `hidden` Euler sub-steps per 1 ms sample (node.py: 10, i.e. dt = 0.1 ms). The S4 teacher uses hidden=100
    (dt = 0.01 ms, 10x finer) to avoid the inverse crime;
  * returns the settled state as well, so the equilibrium the response is measured at can be identified.
With hidden=10 it reproduces node.simulate_rows to round-off (checked in experiments/s4_precision.py `check`).
"""

from __future__ import annotations

import numpy as np
import torch

from syn_brain.core import node

U = node.U_BOUND
S2O = node.S2O


def simulate_rows_h(theta: dict, model_idx, stims_rows, hidden: int = 10, settle_ms: int = node.SETTLE_MS_DEFAULT,
                    T: int = node.T_WIN, gain: float = 1.0, dtype=torch.float64, method: str = "euler"):
    """Returns (y (B, T) baseline-corrected, settled state (6, B) numpy at the start of the window).

    method "euler" = node.py scheme; "rk4" = classical Runge-Kutta 4 with the same step (input held constant
    over each 1 ms sample, as in node.py), used for the teacher (different integrator + finer step).
    """
    dt = 1e-3 / hidden
    idx = torch.as_tensor(np.asarray(model_idx), dtype=torch.long)
    th = {}
    for n in node.ALL_NAMES:
        v = torch.as_tensor(theta.get(n, node.NOMINAL[n]), dtype=dtype)
        th[n] = v.expand(int(idx.max()) + 1)[idx] if v.dim() == 0 else v[idx]
    u = torch.tensor(np.stack([s.waveform(T) for s in stims_rows]), dtype=dtype)
    to_i = torch.tensor([s.to_i for s in stims_rows], dtype=dtype)
    tonic = torch.tensor([s.tonic for s in stims_rows], dtype=dtype)
    B = len(stims_rows)
    a, b, c1, c2, c3, c4, k = (th[n] for n in node.FIT_NAMES)
    A, Bg, v0, r, vmax = (th[n] for n in node.EXTRA_NAMES)
    Aa, Bb, a2, b2, twoa, twob = A * a, Bg * b, a * a, b * b, 2 * a, 2 * b
    P = torch.zeros(B, dtype=dtype); E = P.clone(); I = P.clone(); Pv = P.clone(); Ev = P.clone(); Iv = P.clone()

    def sub(P, E, I, Pv, Ev, Iv, uE, uI):
        P_s = vmax / (1 + torch.exp(r * (v0 - (E - I))))
        E_s = vmax / (1 + torch.exp(r * (v0 - c1 * P)))
        I_s = vmax / (1 + torch.exp(r * (v0 - c3 * P)))
        rP = U * torch.tanh(P_s / U)
        rE = U * torch.tanh(c2 * E_s / U) + uE
        rI = U * torch.tanh(c4 * I_s / U) + uI
        return (P + dt * Pv, E + dt * Ev, I + dt * Iv,
                Pv + dt * (Aa * rP - twoa * Pv - a2 * P),
                Ev + dt * (Aa * rE - twoa * Ev - a2 * E),
                Iv + dt * (Bb * rI - twob * Iv - b2 * I))

    def f(P, E, I, Pv, Ev, Iv, uE, uI):
        P_s = vmax / (1 + torch.exp(r * (v0 - (E - I))))
        E_s = vmax / (1 + torch.exp(r * (v0 - c1 * P)))
        I_s = vmax / (1 + torch.exp(r * (v0 - c3 * P)))
        rP = U * torch.tanh(P_s / U)
        rE = U * torch.tanh(c2 * E_s / U) + uE
        rI = U * torch.tanh(c4 * I_s / U) + uI
        return (Pv, Ev, Iv, Aa * rP - twoa * Pv - a2 * P, Aa * rE - twoa * Ev - a2 * E, Bb * rI - twob * Iv - b2 * I)

    def rk4(P, E, I, Pv, Ev, Iv, uE, uI):
        x = (P, E, I, Pv, Ev, Iv)
        k1 = f(*x, uE, uI)
        k2 = f(*[xi + 0.5 * dt * ki for xi, ki in zip(x, k1)], uE, uI)
        k3 = f(*[xi + 0.5 * dt * ki for xi, ki in zip(x, k2)], uE, uI)
        k4 = f(*[xi + dt * ki for xi, ki in zip(x, k3)], uE, uI)
        return tuple(xi + dt / 6.0 * (q1 + 2 * q2 + 2 * q3 + q4) for xi, q1, q2, q3, q4 in zip(x, k1, k2, k3, k4))

    if method == "rk4":
        sub = rk4                                                                     # noqa: F811
    elif method != "euler":
        raise ValueError(method)
    zero = torch.zeros(B, dtype=dtype)
    with torch.no_grad():
        for _ in range(settle_ms * hidden):
            P, E, I, Pv, Ev, Iv = sub(P, E, I, Pv, Ev, Iv, tonic, zero)
        settled = torch.stack([P, E, I, Pv, Ev, Iv]).numpy().copy()
        out = []
        for t in range(T):
            if bool((u[:, t] != 0).any()):
                uE = k * u[:, t]
                uI = to_i * uE
                uE = uE + tonic
            else:
                uE, uI = tonic, zero
            for _ in range(hidden):
                P, E, I, Pv, Ev, Iv = sub(P, E, I, Pv, Ev, Iv, uE, uI)
            out.append(E - I)
    y = gain * S2O * torch.stack(out, -1)
    return y - y[..., :node.PRE].mean(-1, keepdim=True), settled
