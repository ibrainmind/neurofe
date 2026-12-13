"""Reference network simulator with explicit implementation choices.

Mirrors core/diffsim.run (same constants, delays with fractional interpolation, pulse added
after the E-channel clip, EEG read-out) with no noise, and makes three choices explicit:

  selfterm  "substep": the Laplacian self term -d_i*E_i is recomputed every 0.1 ms sub-step,
                       as in neurofe (models/jansen_rit.py) and core/simulator.py;
            "held":    computed once per 1 ms sample and held, as diffsim did before the
                       2026-11-27 audit (reports/DECISIONS.md).
  U         input clip U_BOUND (500 as in the model; use a large value, e.g. 1e6, to ask
            whether a bounded solution exists without the clip).
  coupling  "laplacian"             g * (sum_j w_ij E_j(t - tau_ij) - d_i E_i(t))
            "non_diffusive"         g * sum_j w_ij S(E_j(t - tau_ij))
            "non_diffusive_centred" g * sum_j w_ij (S(E_j(t - tau_ij)) - S_bar),
                                    S_bar = S(E*) at the isolated node's quiet fixed point,
                                    so the coupling input is zero at rest.

Use it (1) as the regression reference for core/diffsim.py (compare_with_diffsim), (2) for the
simulation stability screen (network_stability.simulation_screen), (3) to generate teachers for
coupling forms diffsim does not implement (the centred variant).
"""

from __future__ import annotations

import numpy as np
import torch

from syn_brain.core import diffsim as ds
from syn_brain.core.params import FIXED_RAW, Y0

COUPLINGS = ("laplacian", "non_diffusive", "non_diffusive_centred")


def _S(v, vmax, v0, r):
    return vmax / (1 + torch.exp(r * (v0 - v)))


def quiet_rate(theta: dict) -> float:
    """S(E*) at the isolated node's quiet fixed point (lowest-P root, p = 0)."""
    from syn_brain.core.stability import quiet_fixed_point
    th = {k: float(v) for k, v in theta.items()}
    roots = quiet_fixed_point(th)
    E = roots[0][1] if roots else 0.0
    vmax, v0, r = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"]
    return float(vmax / (1 + np.exp(r * (v0 - E))))


@torch.no_grad()
def run_reference(theta: dict, net: ds.Net, proto: ds.Protocol, coupling: str = "laplacian",
                  selfterm: str = "substep", U: float = ds.U_BOUND, dt: float = 1e-4, hidden: int = 10,
                  integer_delays: bool = False, s_bar: float | None = None, return_v: bool = False):
    """Noise-free run. Returns EEG (S, C, T) like ds.run(...)[:, 0]; with return_v also the node
    potentials v = E - I, shape (T, S, N)."""
    if coupling not in COUPLINGS:
        raise ValueError(coupling)
    dtype = torch.float64
    th = {k: float(v) for k, v in theta.items()}
    A, Bg = FIXED_RAW["A"], FIXED_RAW["B"]
    vmax, v0, r, cy0 = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"], FIXED_RAW["cy0"]
    a, b, g = th["a"], th["b"], th["g"]
    c1, c2, c3, c4, mu, k = th["c1"], th["c2"], th["c3"], th["c4"], th["mu"], th["k"]
    if coupling == "non_diffusive_centred" and s_bar is None:
        s_bar = quiet_rate(th)

    S, N = proto.n_cond, net.n
    w_n = net.w_n.to(dtype)
    dg = -torch.diag(w_n.sum(1))
    d = net.dist.to(dtype) / mu
    if integer_delays:
        i0, frac = d.floor().long(), None
    else:
        i0 = d.floor().long().clamp(max=ds.DELAYS_MAX - 2)
        frac = d - i0.to(dtype)
    i0b = i0.unsqueeze(0).expand(S, N, N)
    i1b = (i0 + 1).unsqueeze(0).expand(S, N, N)
    ki = torch.tensor(proto.ki, dtype=dtype).unsqueeze(-1)
    amp = torch.tensor(proto.amp, dtype=dtype).view(S, 1, 1)

    z = torch.zeros((S, N, 1), dtype=dtype)
    P, E, I, Pv, Ev, Iv = z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone()
    hE = torch.zeros((S, N, ds.DELAYS_MAX), dtype=dtype)

    def delayed(hE):
        Ed0 = torch.gather(hE, 2, i0b).transpose(1, 2)
        if frac is None:
            return Ed0
        Ed1 = torch.gather(hE, 2, i1b).transpose(1, 2)
        return Ed0 + frac.T * (Ed1 - Ed0)

    def step_ms(P, E, I, Pv, Ev, Iv, hE, u_amp):
        Ed = delayed(hE)
        if coupling == "laplacian":
            nb = (w_n * Ed).sum(2, keepdim=True)
            held_self = dg @ E
        elif coupling == "non_diffusive":
            nb = (w_n * _S(Ed, vmax, v0, r)).sum(2, keepdim=True)
        else:
            nb = (w_n * (_S(Ed, vmax, v0, r) - s_bar)).sum(2, keepdim=True)
        for _ in range(hidden):
            if coupling == "laplacian":
                cpl = nb + (held_self if selfterm == "held" else dg @ E)
            else:
                cpl = nb
            P_s = _S(E - I, vmax, v0, r)
            E_s = _S(c1 * P, vmax, v0, r)
            I_s = _S(c3 * P, vmax, v0, r)
            rE = g * cpl + c2 * E_s
            rP_bd = U * torch.tanh(P_s / U)
            rE_bd = U * torch.tanh(rE / U)
            if u_amp is not None:
                rE_bd = rE_bd + k * ki * u_amp
            rI_bd = U * torch.tanh(c4 * I_s / U)
            P, E, I, Pv, Ev, Iv = (P + dt * Pv, E + dt * Ev, I + dt * Iv,
                                   Pv + dt * (A * a * rP_bd - 2 * a * Pv - a ** 2 * P),
                                   Ev + dt * (A * a * rE_bd - 2 * a * Ev - a ** 2 * E),
                                   Iv + dt * (Bg * b * rI_bd - 2 * b * Iv - b ** 2 * I))
        hE = torch.cat([E, hE[:, :, :-1]], dim=2)
        return P, E, I, Pv, Ev, Iv, hE

    for _ in range(proto.warmup_ms):
        P, E, I, Pv, Ev, Iv, hE = step_ms(P, E, I, Pv, Ev, Iv, hE, None)
    out, vs = [], []
    p0, p1 = proto.pulse
    for t in range(proto.T):
        u_amp = amp if p0 <= t < p1 else None
        P, E, I, Pv, Ev, Iv, hE = step_ms(P, E, I, Pv, Ev, Iv, hE, u_amp)
        out.append(ds.S2O_COEF * cy0 * (net.lm_dm.to(dtype) @ (E - I))[..., 0] - Y0)
        if return_v:
            vs.append((E - I)[..., 0].numpy().copy())
    eeg = torch.stack(out, dim=-1)                       # (S, C, T)
    return (eeg, np.array(vs)) if return_v else eeg


def compare_with_diffsim(theta: dict, net: ds.Net, proto: ds.Protocol, coupling: str = "laplacian") -> dict:
    """Max |EEG difference| between core/diffsim.run (noise off) and this reference, under both
    self-term semantics. After the diffsim fix, 'substep' must be at float precision (~1e-10)."""
    th = {n: torch.tensor(float(v), dtype=torch.float64) for n, v in theta.items()}
    with torch.no_grad():
        y_ds = ds.run(th, net, proto, noise_scale=0.0, coupling_mode=coupling)[:, 0]
    scale = float(y_ds.abs().max())
    res = {"coupling": coupling, "eeg_max_abs": scale}
    for mode in (("substep", "held") if coupling == "laplacian" else ("substep",)):
        y = run_reference(theta, net, proto, coupling=coupling, selfterm=mode)
        res[f"maxdiff_{mode}"] = float((y - y_ds).abs().max())
    if coupling == "laplacian":
        res["diffsim_semantics"] = "substep (neurofe)" if res["maxdiff_substep"] < 1e-8 * max(scale, 1) else (
            "held (pre-fix)" if res["maxdiff_held"] < 1e-8 * max(scale, 1) else "neither")
    return res
