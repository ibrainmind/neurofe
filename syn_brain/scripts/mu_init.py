"""Does initialising the delay from the data remove the bimodality?

MECHANISM (measured, scripts/core_study.py analysis): the loss along mu has 3-5 LOCAL MINIMA
within +-0.75 in log-space. mu sets when the delayed echo arrives at the sensor; if the
student's echo lands one ripple away from the teacher's, that misalignment is itself a local
minimum. So a fit either falls into the true delay basin -- and then converges to near machine
precision, because the data are noise-free and the model exact -- or into a neighbouring
spurious one, where it stops and every parameter is wrong. That is the bimodality.

THE FIX THIS TESTS: before running Adam, scan mu on a 1-D grid with everything else at NOMINAL
and start from the best point. This uses no knowledge of the truth -- it is exactly what a
clinician could do, and it is cheap (one batched evaluation per grid point).

Arm name: full_muinit. Compared against the `full` arm, which is identical except for z0.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.mu_init
"""
from __future__ import annotations
import numpy as np, torch
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.fitting import fit
import syn_brain.scripts.core_study as C
from syn_brain.scripts.node1v2_study import OUT, NAMES9

GRID = np.linspace(-0.8, 0.8, 25)          # log-mu offsets from nominal; fixed before running


def main(n_nodes=2):
    log = get_logger("mu_init")
    C.NET = C.nets()[1] if n_nodes == 2 else ds.Net.from_anatomy(C.load_anatomy(n_nodes))
    n_t = len(C.SEEDS)
    truths = [draw_teacher(n_nodes, seed=s, spread=0.5).effective for s in C.SEEDS]
    theta_true = {k: torch.tensor([float(t[k]) for t in truths], dtype=torch.float64)
                  for k in ds.PARAM_NAMES}
    target = C.simulate(theta_true, C.AMPS)
    mi = NAMES9.index("mu")

    # --- 1-D scan over mu, everything else at NOMINAL. No truth used. ---
    z0 = np.zeros((n_t, len(NAMES9)))
    best = np.zeros(n_t)
    for t in range(n_t):
        th = {k: torch.full((len(GRID),), float(ds.NOMINAL_EFF[k]), dtype=torch.float64)
              for k in ds.PARAM_NAMES}
        th["mu"] = torch.tensor(ds.NOMINAL_EFF["mu"] * np.exp(GRID))
        pred = C.simulate(th, C.AMPS)                       # (grid, amp, chan, T)
        L = ((pred - target[t][None]) ** 2).mean(axis=(1, 2, 3))
        best[t] = GRID[int(np.argmin(L))]
        z0[t, mi] = best[t]
    true_mu_off = np.array([np.log(t["mu"] / ds.NOMINAL_EFF["mu"]) for t in truths])
    log.info("mu scan: median |picked - true| = %.3f in log-mu (start was %.3f)",
             np.median(np.abs(best - true_mu_off)), np.median(np.abs(true_mu_off)))

    r = fit(target.reshape(n_t * len(C.AMPS), *target.shape[-2:]), C.NET,
            C.batched_proto(n_t, C.AMPS), list(NAMES9), z0=z0,
            base={k: float(ds.NOMINAL_EFF[k]) for k in ds.PARAM_NAMES},
            iters=C.ITERS, window=C.WINDOW, log=log, log_every=100, n_fits=n_t)

    truth_z = np.stack([[np.log(t[n] / ds.NOMINAL_EFF[n]) for n in NAMES9] for t in truths])
    err = np.exp(r["z"][-1] - truth_z) - 1
    loss = np.asarray(r["loss"][-1]).reshape(-1)
    theta_fit = {k: torch.full((n_t,), float(ds.NOMINAL_EFF[k]), dtype=torch.float64)
                 for k in ds.PARAM_NAMES}
    for j, n in enumerate(NAMES9):
        theta_fit[n] = torch.tensor(ds.NOMINAL_EFF[n] * np.exp(r["z"][-1][:, j]))
    ho = C.heldout_err(theta_fit, theta_true)

    ref = ("core_full.npz" if n_nodes == 2 else f"core_full_N{n_nodes}.npz")
    if C.SEEDS[0] != 100:
        ref = f"core_full_s{C.SEEDS[0]}.npz"
    old = np.load(OUT / ref)
    acc = loss < C.GATE
    log.info("--- full_muinit (N=%d) vs full ---", n_nodes)
    log.info("fits passing the gate: %d/%d  (was %d/%d)",
             acc.sum(), n_t, (old["loss"] < C.GATE).sum(), n_t)
    for j, n in enumerate(NAMES9):
        e = 100 * np.abs(err[:, j]); o = 100 * np.abs(old["err"][:, j])
        log.info("  %-3s median %6.1f%% (was %6.1f%%)  worst %7.1f%% (was %7.1f%%)  %s",
                 n, np.median(e), np.median(o), e.max(), o.max(),
                 "IDENTIFIED" if (np.median(e) <= 10 and e.max() <= 25) else "-")
    log.info("held-out median %.2f%% (was %.2f%%)",
             100 * np.median(ho), 100 * np.median(old["heldout"]))
    tag = "full_muinit" if n_nodes == 2 else f"full_muinit_N{n_nodes}"
    if C.SEEDS[0] != 100:
        tag = f"{tag}_s{C.SEEDS[0]}"
    np.savez_compressed(OUT / f"core_{tag}.npz", err=err, loss=loss, heldout=ho,
                        names=np.array(NAMES9), seeds=np.array(C.SEEDS), mu_init=best)
    log.info("saved core_%s.npz", tag)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:                      # fresh cohort: validate the whole procedure
        C.SEEDS = list(range(int(sys.argv[2]), int(sys.argv[2]) + 16))
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
