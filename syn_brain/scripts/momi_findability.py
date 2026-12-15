"""D2: does the real-data fix stack make the momi coupling FINDABLE?

Context (DECISIONS.md 2026-12-11, COUPLING): momi's form carries MORE information than the
Laplacian (9/9 parameters with CRB <= 10% vs 6/9, and it breaks the c1*c2/c3*c4 structural
degeneracy) yet DELIVERS less (1 identified vs 3, held-out 30.5% vs 4.1%, matched fits
converge 52x worse). The verdict "keep the Laplacian" was explicitly provisional: momi was to
be re-tested "as soon as the search problem is addressed". The k-scaling attempt-2 stack then
fixed real-data fitting: bounds + informed init + selection by loss. This script applies that
same stack to the momi->momi cell, changing NOTHING else about the C3 protocol
(scripts/coupling_crossover.py: N=10, seeds 100-115, 9 free parameters, g*=100, 300 Adam
iterations, same windows and amplitudes), so the comparison to the recorded baseline is clean.

THE FIX STACK (each mirrors a component validated elsewhere in this project)
  A  bounds  z = B*tanh(u), half-width log(5) on all 9 names (truths drawn at spread 0.5,
     so every truth is comfortably interior). k-scaling FIX 1.
  B  mu-init 13-point 1-D scan of mu per teacher, everything else at base; argmin becomes
     z0 for mu. The 2026-12-11 mu-initialisation, and the data-driven-init principle.
  C  restarts  R = 4 starts per teacher (start 0: mu-init only; starts 1-3: + N(0, 0.25)
     log-perturbations, seed 1000+r), winner by FINAL LOSS. The ensemble/restart wrapper
     confirmed 2026-11-25; loss-as-selector confirmed 2026-11-23.
  Cubic delay interpolation is NOT used: optfix_mu_interp (2026-12-15) refuted it as a fix.

VERDICTS, fixed before running, against the recorded momi->momi baseline
(1 param IDENTIFIED, held-out 30.5%, loss 4.0e-03):
  RESTORED   >= 3 of the 8 shared params IDENTIFIED (median <= 10% AND worst <= 25%)
             AND held-out median <= 8% (~2x the Laplacian's matched 4.1%).
  IMPROVED   >= 2 IDENTIFIED, or held-out median <= 15%.
  UNCHANGED  neither. The search problem is NOT solved by the stack that fixed real data,
             which would locate the momi difficulty deeper than initialisation and bounds.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.momi_findability
Writes results/node1v2/momi_findability.npz
"""
from __future__ import annotations
import numpy as np, torch
from scipy.stats import spearmanr
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy
from syn_brain.core.fitting import fit
from syn_brain.scripts.node1v2_study import OUT, AMPS, PULSE, T, WARM, WINDOW, LATE, NAMES9
from syn_brain.scripts.coupling_crossover import proto, sim, GSTAR, SHARED, SEEDS, ITERS, N

MODE = "momi"
R_STARTS = 4
BOUND = np.log(5.0)
MU_GRID = 13


def main():
    log = get_logger("momi_findability")
    net = ds.Net.from_anatomy(load_anatomy(N))
    n_t = len(SEEDS)
    base = dict(ds.NOMINAL_EFF, g=GSTAR[MODE])
    log.info("D2 momi->momi with fix stack: bounds +-log5, mu-init %d-pt, %d restarts, "
             "N=%d, %d teachers, %d iters", MU_GRID, R_STARTS, N, n_t, ITERS)

    truths = [draw_teacher(N, seed=s, spread=0.5).effective for s in SEEDS]
    theta_true = {k: torch.tensor([float(t[k]) for t in truths], dtype=torch.float64)
                  for k in ds.PARAM_NAMES}
    theta_true["g"] = theta_true["g"] * (GSTAR[MODE] / ds.NOMINAL_EFF["g"])
    target = sim(net, theta_true, AMPS, MODE)                    # (n_t, A, C, T)
    y = ds.baseline_correct(torch.tensor(target))[..., WINDOW[0]:WINDOW[1]]

    # ---- FIX B: 13-point mu scan per teacher (no truth used; argmin of the same loss)
    mus = np.linspace(0.5, 1.5, MU_GRID) * base["mu"]
    th = {k: torch.full((n_t * MU_GRID,), float(base[k]), dtype=torch.float64)
          for k in ds.PARAM_NAMES}
    th["mu"] = torch.tensor(np.tile(mus, n_t), dtype=torch.float64)
    pr = proto(n_t * MU_GRID, AMPS)
    thr = {k: v.repeat_interleave(len(AMPS)) for k, v in th.items()}
    with torch.no_grad():
        e = ds.run(thr, net, pr, noise_scale=0.0, coupling_mode=MODE)
    sm = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]
    sm = sm.reshape(n_t, MU_GRID, len(AMPS), *sm.shape[-2:])
    L = ((sm - y[:, None]) ** 2).mean((2, 3, 4))
    z_mu0 = np.log(mus[np.argmin(L.numpy(), axis=1)] / base["mu"])
    log.info("mu-init done: median |z_mu0| %.2f", float(np.median(np.abs(z_mu0))))

    # ---- FIX A + C: 64 bounded fits in one batched pass
    j_mu = NAMES9.index("mu")
    F = n_t * R_STARTS
    z0 = np.zeros((F, len(NAMES9)))
    rng = np.random.default_rng(1000)
    for ti in range(n_t):
        for r in range(R_STARTS):
            row = ti * R_STARTS + r
            z0[row, j_mu] = z_mu0[ti]
            if r > 0:
                z0[row] += rng.normal(0, 0.25, len(NAMES9))
    z0 = np.clip(z0, -0.95 * BOUND, 0.95 * BOUND)
    tgtF = np.repeat(target, R_STARTS, axis=0)                   # teacher-major x restarts
    r = fit(tgtF.reshape(F * len(AMPS), *target.shape[-2:]), net, proto(F, AMPS),
            list(NAMES9), z0=z0, base=base, iters=ITERS, window=WINDOW, log=log,
            log_every=50, n_fits=F, coupling_mode=MODE,
            bounds=np.full(len(NAMES9), BOUND))

    lossF = np.asarray(r["loss"][-1]).reshape(n_t, R_STARTS)
    zF = r["z"][-1].reshape(n_t, R_STARTS, len(NAMES9))
    pick = lossF.argmin(1)
    loss = lossF[np.arange(n_t), pick]
    z = zF[np.arange(n_t), pick]
    log.info("restart winners: %s  (start 0 = mu-init only)", pick.tolist())

    truth_z = np.stack([[np.log(float(theta_true[n][i]) / base[n]) for n in NAMES9]
                        for i in range(n_t)])
    err = np.exp(z - truth_z) - 1

    theta_fit = {k: torch.full((n_t,), float(base[k]), dtype=torch.float64)
                 for k in ds.PARAM_NAMES}
    for j, n in enumerate(NAMES9):
        theta_fit[n] = torch.tensor(base[n] * np.exp(z[:, j]))
    HELD = (1500.0, 3000.0)
    bc = lambda x: ds.baseline_correct(torch.tensor(x))[..., LATE:].numpy()
    p_, t_ = bc(sim(net, theta_fit, HELD, MODE)), bc(sim(net, theta_true, HELD, MODE))
    ho = np.sqrt(((p_ - t_) ** 2).mean((-1, -2))) / np.sqrt((t_ ** 2).mean((-1, -2)))
    ho_med = 100 * float(np.median(ho))

    log.info("--- momi -> momi, WITH fix stack (baseline: 1 identified, 30.5%% held-out) ---")
    identified = []
    for n in SHARED:
        j = NAMES9.index(n)
        e = 100 * np.abs(err[:, j])
        rho = spearmanr(truth_z[:, j], z[:, j]).statistic
        iden = np.median(e) <= 10 and e.max() <= 25
        if iden:
            identified.append(n)
        log.info("  %-3s med %6.1f%%  worst %7.1f%%  rho %+5.2f  %s", n, np.median(e),
                 e.max(), rho, "IDENTIFIED" if iden else "-")
    log.info("held-out median %.2f%%   final loss median %.2e  (baseline 4.0e-03)",
             ho_med, np.median(loss))
    verdict = ("RESTORED" if len(identified) >= 3 and ho_med <= 8 else
               "IMPROVED" if len(identified) >= 2 or ho_med <= 15 else "UNCHANGED")
    log.info("VERDICT (fixed beforehand): %s  (%d identified: %s, held-out %.2f%%)",
             verdict, len(identified), identified, ho_med)
    np.savez_compressed(OUT / "momi_findability.npz", err=err, loss=loss, heldout=ho,
                        z_fit=z, truth_z=truth_z, pick=pick, z_mu0=z_mu0,
                        names=np.array(NAMES9), seeds=np.array(SEEDS))
    log.info("saved momi_findability.npz")


if __name__ == "__main__":
    main()
