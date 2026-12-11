"""E3d: does a SECOND-ORDER optimiser recover g where Adam does not?

Motivation. E3 found g recovered at 42% median against a 0.75% Cramer-Rao bound, and E3c
showed more Adam iterations do not fix it. The Fisher matrix explains why that is an optimiser
problem rather than an information problem: a GOOD CRB and a WELL-CONDITIONED problem are not
the same thing. Here the Fisher (= the Gauss-Newton Hessian) has condition number 2.4e6 for the
two-node arm -- 10x worse than the one-node arm's 2.5e5. First-order methods crawl along the
small-eigenvalue directions of a landscape like that; Gauss-Newton methods rescale by curvature
and do not. With only 9 parameters, second-order is cheap and is the obvious thing to try.

So this is the experiment that turns "the optimiser fails" into "use this instead" -- or, if it
also fails, demotes the finding from "optimiser" to "the loss landscape genuinely has distant
near-equal minima", which would be a real identifiability statement after all.

DECISION RULE, FIXED BEFORE RUNNING:
  * median |err g| below 5%   -> the information is reachable; the failure is the first-order
                                 optimiser, and the fix is to change optimiser.
  * median |err g| above ~20% -> second-order does not rescue it either; the landscape itself
                                 has distant near-equal minima, and "optimiser failure" must be
                                 restated as practical non-identifiability.
  * in between                -> partial; report as such and do not round either way.

Everything is held identical to E3: same six teachers, same noise-free targets, same window,
same start (z = 0, the nominal parameters), same residual definition as core/fitting.py
(baseline-corrected, trial-averaged, over the response window). The ONLY change is the
optimiser -- scipy's trust-region least-squares instead of Adam.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_lm
"""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy.optimize import least_squares

from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.scripts.node1v2_study import (OUT, AMPS, PULSE, T, WARM, WINDOW, NAMES9,
                                             nets, proto_for)

H = 1e-4          # central-difference step, same as the CRB Jacobian in node1v2_study.jacobian
MAX_NFEV = 400    # trust-region steps. The first run used 60 and EVERY subject hit the cap
                  # (scipy status 0 = budget exceeded), so it compared two unconverged runs and
                  # answered nothing -- the same flaw this study had just corrected in E3c.
                  # The decision rule is unchanged; only the budget is.

# Two arms. Arm "plain" is the pre-registered one: scipy's defaults, nothing tuned. It wandered
# into physically absurd territory (c1 to 8.8x nominal, c2 to 0.014x) because the near-degenerate
# c1*c2 and c3*c4 directions let a Gauss-Newton step slide a long way for almost no change in
# residual. Arm "precond" fixes the two things that are wrong with applying an untuned
# trust-region method to a problem conditioned at 2.4e6, and is reported alongside, not instead:
#   x_scale="jac"  -- scipy's Jacobian-based rescaling, which exists precisely for bad scaling
#   bounds +-1.6   -- 0.2x to 5x nominal. Chosen so they do NOT bind on anything Adam reached
#                     (Adam's largest |z| is 1.424) nor on any teacher (largest |z| 0.675), so
#                     this arm is not handed a constraint that Adam was denied.
ARMS = {"plain":   dict(x_scale=1.0,   bound=np.inf),
        "precond": dict(x_scale="jac", bound=1.6)}


def make_eval(net, n_amp):
    """Return eeg_batch(zs): (K, n_param) log-parameters -> (K, n_amp, chan, T_window).

    All K parameter sets are evaluated in ONE diffsim call. The Euler loop is dispatch-bound,
    so a batch of 19 costs barely more than a batch of 1 -- which is what makes a finite-
    difference Jacobian affordable here (19 rows = base + 9 parameters x 2 sides).
    """
    p1 = proto_for(net.n)
    idx = [ds.PARAM_NAMES.index(n) for n in NAMES9]

    def eeg_batch(zs):
        zs = np.atleast_2d(zs)
        K = zs.shape[0]
        pb = ds.Protocol(ki=np.tile(p1.ki, (K, 1)), amp=np.tile(p1.amp, K),
                         pulse=PULSE, T=T, warmup_ms=WARM)
        zf = torch.zeros((K * n_amp, len(ds.PARAM_NAMES)), dtype=torch.float64)
        for j, i in enumerate(idx):                     # teacher-major: n_amp rows per set
            zf[:, i] = torch.as_tensor(np.repeat(zs[:, j], n_amp))
        with torch.no_grad():
            e = ds.run(ds.theta_from_z(zf, base=ds.NOMINAL_EFF), net, pb, noise_scale=0.0)
            e = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]
        return e.numpy().reshape(K, n_amp, *e.shape[-2:])

    return eeg_batch


def main(arm="plain", subjects=None):
    cfg = ARMS[arm]
    log = get_logger("node1v2_lm")
    log.info("E3d arm %r: x_scale=%r bounds=+-%s", arm, cfg["x_scale"], cfg["bound"])
    _, net2 = nets()
    n_t, n_amp = 6, len(AMPS)
    eeg_batch = make_eval(net2, n_amp)

    truths = [draw_teacher(2, seed=t, spread=0.5).effective for t in range(n_t)]
    truth_z = np.stack([[np.log(tr[n] / ds.NOMINAL_EFF[n]) for n in NAMES9] for tr in truths])
    targets = eeg_batch(truth_z)                        # noise-free, exactly as in E3

    # --- verify the batched Jacobian against an independent one-at-a-time difference -------
    z_probe = np.zeros(len(NAMES9))
    col0_batched = None
    zs = np.repeat(z_probe[None], 2, 0); zs[0, 0] += H; zs[1, 0] -= H
    out = eeg_batch(zs)
    col0_batched = (out[0] - out[1]) / (2 * H)
    a = eeg_batch(z_probe + H * np.eye(len(NAMES9))[0])[0]
    b = eeg_batch(z_probe - H * np.eye(len(NAMES9))[0])[0]
    col0_single = (a - b) / (2 * H)
    dev = np.abs(col0_batched - col0_single).max()
    log.info("batched-Jacobian check vs one-at-a-time: max |deviation| = %.2e", dev)
    assert dev < 1e-9, "batched Jacobian disagrees with the unbatched one"

    todo = list(range(n_t)) if subjects is None else subjects
    err, nfev_all, loss_all = np.zeros((n_t, len(NAMES9))), {}, {}
    for t in todo:
        y = targets[t]

        def resid(z, y=y):
            return (eeg_batch(z)[0] - y).ravel()

        def jac(z, y=y):
            eye = np.eye(len(NAMES9)) * H
            zs = np.concatenate([z + eye, z - eye], 0)          # 18 rows, one call
            o = eeg_batch(zs)
            n = len(NAMES9)
            return ((o[:n] - o[n:]) / (2 * H)).reshape(n, -1).T

        t0 = time.time()
        b = cfg["bound"]
        r = least_squares(resid, np.zeros(len(NAMES9)), jac=jac, method="trf",
                          x_scale=cfg["x_scale"], bounds=(-b, b),
                          max_nfev=MAX_NFEV, verbose=0)
        err[t] = np.exp(r.x - truth_z[t]) - 1
        mse = float((r.fun ** 2).mean())
        nfev_all[t] = r.nfev; loss_all[t] = mse
        log.info("E3d[%s] t%d  nfev %d status %d (%.0fs)  mse %.2e  %s", arm, t, r.nfev,
                 r.status, time.time() - t0, mse,
                 " ".join(f"{n}={100*v:+.1f}%" for n, v in zip(NAMES9, err[t])))

    if subjects is None:
        old = np.load(OUT / "e3_recovery.npz")
        gi = NAMES9.index("g")
        log.info("--- E3d verdict ---------------------------------------------")
        for n in NAMES9:
            i = NAMES9.index(n)
            log.info("  %-3s  Adam %6.1f%%  ->  second-order %6.1f%%", n,
                     100 * np.median(np.abs(old["n2_err"][:, i])),
                     100 * np.median(np.abs(err[:, i])))
    else:
        log.info("subset run %s -- merge all subsets before reading any verdict", todo)
    tag = arm if subjects is None else f"{arm}_s{todo[0]}-{todo[-1]}"
    np.savez_compressed(OUT / f"e3d_lm_{tag}.npz", err=err, names=np.array(NAMES9),
                        subjects=np.array(todo),
                        nfev=np.array([nfev_all[t] for t in todo]),
                        mse=np.array([loss_all[t] for t in todo]))
    log.info("saved")


if __name__ == "__main__":
    import sys
    a = sys.argv[1] if len(sys.argv) > 1 else "plain"
    subj = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    main(a, subj)
