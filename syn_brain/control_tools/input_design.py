"""Input design: which stimulation conditions to use, and how hard to stimulate.

per_condition_fisher(): Fisher matrix of each candidate condition (site x amplitude x ...).
greedy_d_optimal():     pick k conditions that maximise log det of the summed Fisher matrix.
titrate_amplitude():    observable calibration: find the amplitude whose evoked peak reaches a
                        target (motor-threshold analogue), replacing the true-k oracle used in
                        the N2 gate (--amp-scale-by-k), which real data cannot provide.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from syn_brain.core import diffsim as ds


def per_condition_fisher(theta: dict, net: ds.Net, proto: ds.Protocol, names, coupling: str = "laplacian",
                         sigma: float = 0.42, h: float = 1e-4, baseline: int = 100) -> list[np.ndarray]:
    base = {k: float(v) for k, v in theta.items()}

    def sim(th):
        tt = {n: torch.tensor(v, dtype=torch.float64) for n, v in th.items()}
        with torch.no_grad():
            y = ds.run(tt, net, proto, noise_scale=0.0, coupling_mode=coupling)[:, 0].numpy()
        return y - y[..., :baseline].mean(-1, keepdims=True)       # (S, C, T)

    cols = []
    for n in names:
        tp, tm = dict(base), dict(base)
        tp[n] = base[n] * np.exp(h)
        tm[n] = base[n] * np.exp(-h)
        cols.append((sim(tp) - sim(tm)) / (2 * h))
    J = np.stack(cols, -1)                                          # (S, C, T, p)
    return [Js.reshape(-1, len(names)).T @ Js.reshape(-1, len(names)) / sigma ** 2 for Js in J]


def greedy_d_optimal(F_list: list[np.ndarray], k: int, ridge: float = 1e-9) -> dict:
    p = F_list[0].shape[0]
    chosen, F, trace = [], ridge * np.eye(p), []
    for _ in range(k):
        best, best_val = None, -np.inf
        for i, Fi in enumerate(F_list):
            if i in chosen:
                continue
            val = np.linalg.slogdet(F + Fi)[1]
            if val > best_val:
                best, best_val = i, val
        chosen.append(best)
        F = F + F_list[best]
        trace.append(float(best_val))
    cov = np.linalg.pinv(F)
    return {"chosen": chosen, "logdet": trace, "rel_se": np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()}


def titrate_amplitude(peak_fn: Callable[[float], float], target: float, lo: float = 50.0, hi: float = 2e4,
                      iters: int = 30, rtol: float = 0.01) -> dict:
    """Geometric bisection on a monotone amplitude -> peak map."""
    plo, phi = peak_fn(lo), peak_fn(hi)
    if not (plo <= target <= phi):
        return {"amp": lo if target < plo else hi, "peak": plo if target < plo else phi, "bracketed": False}
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        pm = peak_fn(mid)
        if abs(pm - target) <= rtol * target:
            return {"amp": float(mid), "peak": float(pm), "bracketed": True}
        lo, hi = (mid, hi) if pm < target else (lo, mid)
    return {"amp": float(np.sqrt(lo * hi)), "peak": float(peak_fn(np.sqrt(lo * hi))), "bracketed": True}


def evoked_peak_fn(theta: dict, net: ds.Net, ki_row: np.ndarray, coupling: str = "laplacian",
                   window=(110, 250), baseline: int = 100) -> Callable[[float], float]:
    """amplitude -> max |baseline-corrected EEG| in `window` (an observable on real data)."""
    tt = {n: torch.tensor(float(v), dtype=torch.float64) for n, v in theta.items()}

    def f(amp):
        proto = ds.Protocol(ki=ki_row[None, :], amp=np.array([amp]))
        with torch.no_grad():
            y = ds.run(tt, net, proto, noise_scale=0.0, coupling_mode=coupling)[0, 0].numpy()
        y = y - y[:, :baseline].mean(-1, keepdims=True)
        return float(np.abs(y[:, window[0]:window[1]]).max())
    return f
