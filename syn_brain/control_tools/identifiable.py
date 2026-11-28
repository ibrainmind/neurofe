"""Identifiable coordinates and Cramer-Rao tools.

Single-node theory (paper/cdc_margins/theory/theory.txt): the small-signal TMS response of a JR
node is T(s) = kappa N_a / (1 - L), L = lamE N_a^2 - lamI N_a N_b, so (kappa, a, b, lamE, lamI)
are identifiable while c1..c4, A, B, vmax are not. kappa absorbs the read-out (leadfield) gain,
the stimulus gain k and A/a. In a Laplacian network each node also has a local self loop
lamS = (A/a) * beta'_E * g * d_i. Report fitted networks in these coordinates.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from syn_brain.core import diffsim as ds
from syn_brain.core.params import FIXED_RAW
from . import network_stability as nst
from . import refsim

A_, B_ = FIXED_RAW["A"], FIXED_RAW["B"]


def node_loop_gains(theta: dict, net: ds.Net, coupling: str = "laplacian", eq: dict | None = None) -> dict:
    """Per-node DC loop gains at the network equilibrium: lamE, lamI, lamS (Laplacian self loop)."""
    th = {k: float(v) for k, v in theta.items()}
    eq = eq or nst.network_equilibrium(th, net, coupling)
    models, _ = nst.node_models(th, net, eq, coupling)
    a, b = th["a"], th["b"]
    out = {"lamE": [], "lamI": [], "lamS": []}
    W = net.w_n.numpy().astype(float)
    for i, (J, Bi) in enumerate(models):
        kP = J[3, 1] / (A_ * a) * A_ / a                  # (A/a) * sP
        kE = J[4, 0] / (A_ * a) * A_ / a                  # (A/a) * sE  (includes c1 c2)
        kI = J[5, 0] / (B_ * b) * B_ / b                  # (B/b) * sI  (includes c3 c4)
        out["lamE"].append(kP * kE)
        out["lamI"].append(kP * kI)
        out["lamS"].append(Bi[4] / (A_ * a) * A_ / a * th["g"] * W[i].sum() if coupling == "laplacian" else 0.0)
    out = {k: np.array(v) for k, v in out.items()}
    out.update(a=a, b=b, eq_converged=eq["converged"])
    return out


def invariants(theta: dict, net: ds.Net, coupling: str = "laplacian") -> dict:
    """Network-level identifiable summary: a, b, mu, g and node-median loop gains."""
    lg = node_loop_gains(theta, net, coupling)
    return {"a": lg["a"], "b": lg["b"], "mu": float(theta["mu"]), "g": float(theta["g"]),
            "lamE_med": float(np.median(lg["lamE"])), "lamI_med": float(np.median(lg["lamI"])),
            "lamS_med": float(np.median(lg["lamS"])), "c1c2": float(theta["c1"]) * float(theta["c2"]),
            "c3c4": float(theta["c3"]) * float(theta["c4"])}


def eeg_fn(net: ds.Net, proto: ds.Protocol, coupling: str = "laplacian", baseline: int = 100) -> Callable:
    """theta -> flattened, baseline-corrected EEG (noise off). Uses core/diffsim for the couplings it
    implements (so it follows whatever fix is applied there) and refsim for the centred variant."""
    def f(theta):
        if coupling == "non_diffusive_centred":
            y = refsim.run_reference(theta, net, proto, coupling=coupling).numpy()
        else:
            th = {n: torch.tensor(float(v), dtype=torch.float64) for n, v in theta.items()}
            with torch.no_grad():
                y = ds.run(th, net, proto, noise_scale=0.0, coupling_mode=coupling)[:, 0].numpy()
        y = y - y[..., :baseline].mean(-1, keepdims=True)
        return y.ravel()
    return f


def fisher(sim_fn: Callable, theta: dict, names, sigma: float = 0.42, h: float = 1e-4) -> dict:
    """Finite-difference Fisher matrix in log-parameters; relative CRB = sqrt(diag(cov))."""
    base = {k: float(v) for k, v in theta.items()}
    cols = []
    for n in names:
        tp, tm = dict(base), dict(base)
        tp[n] = base[n] * np.exp(h)
        tm[n] = base[n] * np.exp(-h)
        cols.append((sim_fn(tp) - sim_fn(tm)) / (2 * h))
    J = np.stack(cols, -1)
    F = J.T @ J / sigma ** 2
    cov = np.linalg.pinv(F, rcond=1e-15)
    return {"names": list(names), "F": F, "cov": cov, "J": J,
            "rel_se": {n: float(np.sqrt(max(cov[i, i], 0))) for i, n in enumerate(names)},
            "sv": np.linalg.svd(J, compute_uv=False)}


def delta_se(theta: dict, names, cov: np.ndarray, fn: Callable, h: float = 1e-4) -> float:
    """SE of a scalar function fn(theta) from the log-parameter covariance (delta method)."""
    base = {k: float(v) for k, v in theta.items()}
    g = np.zeros(len(names))
    for i, n in enumerate(names):
        tp, tm = dict(base), dict(base)
        tp[n] = base[n] * np.exp(h)
        tm[n] = base[n] * np.exp(-h)
        g[i] = (fn(tp) - fn(tm)) / (2 * h)
    return float(np.sqrt(max(g @ cov @ g, 0.0)))
