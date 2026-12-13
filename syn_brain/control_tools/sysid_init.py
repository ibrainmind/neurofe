"""System-identification initialisation for the student.

1. fit_structured(): fit the JR node's small-signal transfer T(s) = kappa a^2 (s+a)^2 (s+b)^2 / D(s),
   D = (s+a)^4 (s+b)^2 - lamE a^4 (s+b)^2 + lamI a^2 b^2 (s+a)^2, to an evoked response
   (box pulse). Five parameters, multi-start least squares: fast, and smooth in its parameters.
2. era_poles(): Eigensystem Realization (Hankel SVD) of a response, as a model-free check of
   the dominant poles (near -a, -b).
3. c_from_loop_gains(): map (a, b, lamE, lamI) back to c1..c4 at the node's quiet equilibrium,
   keeping the nominal c1:c2 and c3:c4 ratios (the split is not identifiable anyway).
4. screen_starts(): rank candidate students by forward simulation (no gradients) and keep the
   best K as restart starts, instead of K uniform random starts.

Caveat: (1)-(3) are exact only in the small-signal regime. At the network's quiet state the
loop gains are small and the 500-2000 amplitude pulses are nonlinear, so treat the output as a
starting point to be tested (same accuracy with fewer restarts?), not as an estimate.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy import signal
from scipy.optimize import brentq, least_squares

from syn_brain.core import diffsim as ds
from syn_brain.core.params import FIXED_RAW

A_, B_ = FIXED_RAW["A"], FIXED_RAW["B"]
VMAX, V0, R = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"]


def _tf(kappa, a, b, lamE, lamI):
    sa2 = np.polymul([1, a], [1, a])
    sb2 = np.polymul([1, b], [1, b])
    num = kappa * a ** 2 * np.polymul(sa2, sb2)
    D = np.polysub(np.polymul(np.polymul(sa2, sa2), sb2), lamE * a ** 4 * sb2)
    D = np.polyadd(D, lamI * a ** 2 * b ** 2 * np.concatenate([[0, 0, 0, 0], sa2]))
    return num, D


def pulse_response(t_ms: np.ndarray, kappa, a, b, lamE, lamI, t0_ms: float, width_ms: float, amp: float = 1.0):
    num, den = _tf(kappa, a, b, lamE, lamI)
    t = t_ms * 1e-3
    u = amp * ((t_ms >= t0_ms) & (t_ms < t0_ms + width_ms)).astype(float)
    _, y, _ = signal.lsim((num, den), u, t)
    return y


def fit_structured(t_ms: np.ndarray, y: np.ndarray, t0_ms: float, width_ms: float, amp: float = 1.0,
                   n_starts: int = 24, seed: int = 0) -> dict:
    """Least-squares fit of (kappa, a, b, lamE, lamI) to one evoked response. Parameters are
    log-scaled (all positive). Returns the best start; check 'stable' (all poles in the LHP)."""
    rng = np.random.default_rng(seed)
    scale = max(np.abs(y).max(), 1e-12)

    def resid(z):
        kappa, a, b, lE, lI = np.exp(z)
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                yh = pulse_response(t_ms, kappa, a, b, lE, lI, t0_ms, width_ms, amp)
        except Exception:
            return np.full_like(y, 1e3)
        r = (yh - y) / scale
        return np.where(np.isfinite(r), r, 1e3)

    k0 = scale / max(amp, 1e-12)
    lo = np.log([k0 * 1e-4, 20.0, 5.0, 1e-4, 1e-4])            # physiological box for a, b (1/s)
    hi = np.log([k0 * 1e4, 400.0, 200.0, 50.0, 50.0])
    best = None
    for _ in range(n_starts):
        z0 = np.log([scale / max(amp, 1e-12) * rng.uniform(0.1, 10), rng.uniform(40, 200), rng.uniform(15, 100),
                     rng.uniform(0.01, 3), rng.uniform(0.01, 3)])
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                sol = least_squares(resid, z0, method="trf", max_nfev=400, bounds=(lo, hi))
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    kappa, a, b, lE, lI = np.exp(best.x)
    _, den = _tf(kappa, a, b, lE, lI)
    poles = np.roots(den)
    r2 = 1 - 2 * best.cost * scale ** 2 / max(((y - y.mean()) ** 2).sum(), 1e-30)
    return {"kappa": kappa, "a": a, "b": b, "lamE": lE, "lamI": lI, "r2": float(r2),
            "stable": bool(poles.real.max() < 0), "fold_margin": float(1 - lE + lI)}


def era_poles(y: np.ndarray, order: int = 6, dt: float = 1e-3, rows: int = 60) -> np.ndarray:
    """Continuous-time poles from the Eigensystem Realization Algorithm on a (post-pulse) response."""
    H0 = np.array([y[i:i + rows] for i in range(rows)])
    H1 = np.array([y[i + 1:i + 1 + rows] for i in range(rows)])
    U, s, Vt = np.linalg.svd(H0)
    Ur, Sr, Vr = U[:, :order], np.diag(np.sqrt(s[:order])), Vt[:order].T
    Ad = np.linalg.pinv(Sr) @ Ur.T @ H1 @ Vr @ np.linalg.pinv(Sr)
    zd = np.linalg.eigvals(Ad).astype(complex)
    return np.log(zd) / dt


def _S(v):
    return VMAX / (1 + np.exp(R * (V0 - v)))


def _Sp(v):
    s = _S(v)
    return R * s * (1 - s / VMAX)


def node_loop_gains_single(a, b, c1, c2, c3, c4, p: float = 0.0, U: float = ds.U_BOUND) -> tuple:
    """(lamE, lamI) of an isolated node at its lowest equilibrium with tonic drive p."""
    be = lambda w: U * np.tanh(w / U)                       # noqa: E731
    bp = lambda w: 1 / np.cosh(w / U) ** 2                   # noqa: E731

    def EI(P):
        return (A_ / a * (be(c2 * _S(c1 * P)) + p), B_ / b * be(c4 * _S(c3 * P)))

    def gfun(P):
        E, I = EI(P)
        return A_ / a * be(_S(E - I)) - P
    Ps = np.linspace(0, A_ / a * VMAX * 1.02, 3000)
    gs = gfun(Ps)
    idx = np.where(np.sign(gs[:-1]) != np.sign(gs[1:]))[0]
    P = brentq(gfun, Ps[idx[0]], Ps[idx[0] + 1]) if len(idx) else 0.0
    E, I = EI(P)
    sP = bp(_S(E - I)) * _Sp(E - I)
    sE = bp(c2 * _S(c1 * P)) * c2 * c1 * _Sp(c1 * P)
    sI = bp(c4 * _S(c3 * P)) * c4 * c3 * _Sp(c3 * P)
    return (A_ / a) * sP * (A_ / a) * sE, (A_ / a) * sP * (B_ / b) * sI


def c_from_loop_gains(a: float, b: float, lamE: float, lamI: float, base: dict, p: float = 0.0) -> dict:
    """Scale (c1, c2) and (c3, c4) from `base` (ratios kept) so the node's loop gains match."""
    c0 = [float(base[n]) for n in ("c1", "c2", "c3", "c4")]

    def resid(z):
        s1, s2 = np.exp(z)
        lE, lI = node_loop_gains_single(a, b, c0[0] * s1, c0[1] * s1, c0[2] * s2, c0[3] * s2, p)
        return [np.log(max(lE, 1e-12) / lamE), np.log(max(lI, 1e-12) / lamI)]
    sol = least_squares(resid, [0.0, 0.0], bounds=([-3, -3], [3, 3]))
    s1, s2 = np.exp(sol.x)
    out = {k: float(v) for k, v in base.items()}
    out.update(a=float(a), b=float(b), c1=c0[0] * s1, c2=c0[1] * s1, c3=c0[2] * s2, c4=c0[3] * s2)
    out["_match_resid"] = float(np.abs(sol.fun).max())
    return out


def screen_starts(target: np.ndarray, net: ds.Net, proto: ds.Protocol, names, centre: dict,
                  n_candidates: int = 32, keep: int = 5, spread: float = 0.5, seed: int = 0,
                  coupling: str = "laplacian") -> list[dict]:
    """Draw n_candidates log-uniform within +-spread around `centre` (e.g. nominal, or the
    structured-fit init), simulate each once without gradients, return the `keep` lowest-loss
    candidates as {'z': log-offsets vs nominal, 'loss': ...}. target: (S, C, T) teacher EEG."""
    rng = np.random.default_rng(seed)
    tgt = torch.tensor(target, dtype=torch.float64)
    power = float((tgt ** 2).mean())
    cands = []
    for i in range(n_candidates):
        th = {n: float(centre[n]) for n in ds.PARAM_NAMES}
        if i > 0:                                           # candidate 0 = the centre itself
            for n in names:
                th[n] = float(centre[n]) * float(np.exp(rng.uniform(np.log(1 - spread), np.log(1 + spread))))
        tt = {n: torch.tensor(v, dtype=torch.float64) for n, v in th.items()}
        with torch.no_grad():
            y = ds.run(tt, net, proto, noise_scale=0.0, coupling_mode=coupling)[:, 0]
        loss = float(((y - tgt) ** 2).mean()) / power
        z = [float(np.log(th[n] / ds.NOMINAL_EFF[n])) for n in names]
        cands.append({"z": dict(zip(names, z)), "loss": loss if np.isfinite(loss) else float("inf")})
    return sorted(cands, key=lambda c: c["loss"])[:keep]
