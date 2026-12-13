"""Closed-loop identifiability: which injection points make loop parameters identifiable?

For a parameterised LINEAR(ised) model x' = A(th) x + B(th) u, y = C(th) x, compute impulse
responses from the chosen input columns to the chosen outputs, the finite-difference Jacobian
in log-parameters, its singular values and the relative CRB per parameter. Rank-deficient
directions are combinations no amount of data from those inputs can separate.

cortex_subcortex_demo(): a cortex block and a sub-cortical block in a loop (gains g_ct, g_tc),
observed at cortex (EEG). With input only at cortex (TMS) the two loop gains enter only as their
product; adding an input at the sub-cortical block (e.g. DBS) separates them. This is the
observer / controller split question (closed_loop_framework.pdf section 5) in miniature.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.linalg import expm


def impulse_responses(A, B, C, T: int = 400, dt: float = 1e-3) -> np.ndarray:
    Ad = expm(A * dt)
    out, x = [], B.copy()
    for _ in range(T):
        out.append(C @ x)
        x = Ad @ x
    return np.array(out)                               # (T, n_out, n_in)


def fisher_rank(build: Callable[[dict], tuple], theta: dict, names, inputs, outputs,
                T: int = 400, dt: float = 1e-3, h: float = 1e-5, tol: float = 1e-6) -> dict:
    def y(th):
        A, B, C = build(th)
        return impulse_responses(A, B[:, inputs], C[outputs, :], T, dt).ravel()
    cols = []
    for n in names:
        tp, tm = dict(theta), dict(theta)
        tp[n] = theta[n] * np.exp(h)
        tm[n] = theta[n] * np.exp(-h)
        cols.append((y(tp) - y(tm)) / (2 * h))
    J = np.stack(cols, -1)
    sv = np.linalg.svd(J, compute_uv=False)
    rank = int((sv > tol * sv[0]).sum())
    cov = np.linalg.pinv(J.T @ J, rcond=1e-12)
    _, _, Vt = np.linalg.svd(J)
    null = Vt[rank:] if rank < len(names) else np.zeros((0, len(names)))
    return {"names": list(names), "sv": sv.tolist(), "rank": rank,
            "rel_se_unit_noise": np.sqrt(np.clip(np.diag(cov), 0, None)).tolist(),
            "null_directions": null.tolist()}


def cortex_subcortex_model(th: dict):
    """States: cortex (xc, xc'), sub-cortex (xs, xs'). Second-order synaptic kernels with rates
    a_c, a_s; local cortical loop gain l_c; loop gains g_ct (cortex -> sub) and g_tc (sub -> cortex).
    Inputs: [cortex (TMS), sub-cortex (DBS)]. Output: cortex (EEG)."""
    ac, as_, lc, gct, gtc = th["a_c"], th["a_s"], th["l_c"], th["g_ct"], th["g_tc"]
    A = np.zeros((4, 4))
    A[0, 1] = A[2, 3] = 1.0
    A[1, 0], A[1, 1], A[1, 2] = -ac ** 2 * (1 - lc), -2 * ac, ac ** 2 * gtc
    A[3, 2], A[3, 3], A[3, 0] = -as_ ** 2, -2 * as_, as_ ** 2 * gct
    B = np.zeros((4, 2))
    B[1, 0] = ac ** 2
    B[3, 1] = as_ ** 2
    C = np.array([[1.0, 0, 0, 0]])
    return A, B, C


def cortex_subcortex_demo() -> dict:
    th = {"a_c": 100.0, "a_s": 40.0, "l_c": 0.3, "g_ct": 0.8, "g_tc": -0.6}
    names = ["a_c", "a_s", "l_c", "g_ct", "g_tc"]
    th_abs = dict(th)
    th_abs["g_tc"] = abs(th["g_tc"])

    def build(t):
        t = dict(t)
        t["g_tc"] = -t["g_tc"]                           # inhibitory return path, log-param on |g|
        return cortex_subcortex_model(t)
    return {"tms_only": fisher_rank(build, th_abs, names, inputs=[0], outputs=[0]),
            "tms_plus_dbs": fisher_rank(build, th_abs, names, inputs=[0, 1], outputs=[0])}
