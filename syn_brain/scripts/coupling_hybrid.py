"""The "both" hypothesis: laplacian as optimisation vehicle, momi as the physical model.

Pre-registration: the REFRAME ADDENDUM in docs/coupling_decision_prereg.txt (thresholds fixed
before this ran). On the 16 momi teachers: stage 1 fits a LAPLACIAN student with the fix
stack for 150 iterations; stage 2 switches the student form to MOMI, initialised at stage 1's
shared parameters (g restarts at the momi g*), and refines for 150 iterations. Total budget
matches D2's 300, so "hybrid vs direct momi" is a fair fight.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.coupling_hybrid
"""
from __future__ import annotations
import numpy as np, torch
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy
from syn_brain.core.fitting import fit
from syn_brain.scripts.node1v2_study import OUT, AMPS, WINDOW, LATE, NAMES9
from syn_brain.scripts.coupling_crossover import proto, sim, GSTAR, SHARED, SEEDS, N
from syn_brain.scripts.coupling_decision import MU_GRID, R_STARTS, BOUND, B_K, HELD

STAGE_ITERS = 150


def main():
    log = get_logger("coupling_hybrid")
    net = ds.Net.from_anatomy(load_anatomy(N))
    n_t = len(SEEDS)
    t_mode = "momi"
    base_l = dict(ds.NOMINAL_EFF, g=GSTAR["laplacian"])
    base_m = dict(ds.NOMINAL_EFF, g=GSTAR["momi"])
    log.info("HYBRID: momi teachers; stage 1 laplacian %d iters, stage 2 momi %d iters, "
             "%d restarts", STAGE_ITERS, STAGE_ITERS, R_STARTS)
    truths = [draw_teacher(N, seed=s, spread=0.5).effective for s in SEEDS]
    theta_true = {k: torch.tensor([float(t[k]) for t in truths], dtype=torch.float64)
                  for k in ds.PARAM_NAMES}
    theta_true["g"] = theta_true["g"] * (GSTAR[t_mode] / ds.NOMINAL_EFF["g"])
    target = sim(net, theta_true, AMPS, t_mode)
    y = ds.baseline_correct(torch.tensor(target))[..., WINDOW[0]:WINDOW[1]]

    # mu-init with the STAGE-1 (laplacian) student, as in coupling_decision
    mus = np.linspace(0.5, 1.5, MU_GRID) * base_l["mu"]
    th = {k: torch.full((n_t * MU_GRID,), float(base_l[k]), dtype=torch.float64)
          for k in ds.PARAM_NAMES}
    th["mu"] = torch.tensor(np.tile(mus, n_t), dtype=torch.float64)
    pr = proto(n_t * MU_GRID, AMPS)
    thr = {k: v.repeat_interleave(len(AMPS)) for k, v in th.items()}
    with torch.no_grad():
        e = ds.run(thr, net, pr, noise_scale=0.0, coupling_mode="laplacian")
    sm = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]
    sm = sm.reshape(n_t, MU_GRID, len(AMPS), *sm.shape[-2:])
    z_mu0 = np.log(mus[np.argmin(((sm - y[:, None]) ** 2).mean((2, 3, 4)).numpy(), axis=1)]
                   / base_l["mu"])

    j_mu = NAMES9.index("mu"); j_g = NAMES9.index("g")
    F = n_t * R_STARTS
    z0 = np.zeros((F, len(NAMES9)))
    rng = np.random.default_rng(1000)
    for ti in range(n_t):
        for r in range(R_STARTS):
            row = ti * R_STARTS + r
            z0[row, j_mu] = z_mu0[ti]
            if r > 0:
                z0[row] += rng.normal(0, 0.25, len(NAMES9))
    bounds = np.full(len(NAMES9), BOUND); bounds[NAMES9.index("k")] = B_K
    z0 = np.clip(z0, -0.95 * bounds, 0.95 * bounds)
    tgtF = np.repeat(target, R_STARTS, axis=0).reshape(F * len(AMPS), *target.shape[-2:])

    r1 = fit(tgtF, net, proto(F, AMPS), list(NAMES9), z0=z0, base=base_l,
             iters=STAGE_ITERS, window=WINDOW, log=log, log_every=50, n_fits=F,
             coupling_mode="laplacian", bounds=bounds)
    z1 = r1["z"][-1]
    log.info("stage 1 (laplacian vehicle) done: loss median %.2e",
             np.median(np.asarray(r1["loss"][-1])))

    z2_0 = z1.copy()
    z2_0[:, j_g] = 0.0                       # g restarts at the momi g* (not transferable)
    z2_0 = np.clip(z2_0, -0.95 * bounds, 0.95 * bounds)
    r2 = fit(tgtF, net, proto(F, AMPS), list(NAMES9), z0=z2_0, base=base_m,
             iters=STAGE_ITERS, window=WINDOW, log=log, log_every=50, n_fits=F,
             coupling_mode="momi", bounds=bounds)
    lossF = np.asarray(r2["loss"][-1]).reshape(n_t, R_STARTS)
    zF = r2["z"][-1].reshape(n_t, R_STARTS, len(NAMES9))
    pick = lossF.argmin(1)
    loss = lossF[np.arange(n_t), pick]
    z = zF[np.arange(n_t), pick]

    truth_z = np.stack([[np.log(float(theta_true[n][i]) / base_m[n]) for n in NAMES9]
                        for i in range(n_t)])
    err = np.exp(z - truth_z) - 1
    theta_fit = {k: torch.full((n_t,), float(base_m[k]), dtype=torch.float64)
                 for k in ds.PARAM_NAMES}
    for j, n in enumerate(NAMES9):
        theta_fit[n] = torch.tensor(base_m[n] * np.exp(z[:, j]))
    bc = lambda x: ds.baseline_correct(torch.tensor(x))[..., LATE:].numpy()
    p_ = bc(sim(net, theta_fit, HELD, "momi"))
    t_ = bc(sim(net, theta_true, HELD, t_mode))
    ho = np.sqrt(((p_ - t_) ** 2).mean((-1, -2))) / np.sqrt((t_ ** 2).mean((-1, -2)))
    ho_med = 100 * float(np.median(ho))

    identified = []
    log.info("--- HYBRID lap->momi warm start (D2 direct: 2 identified, held-out 6.23%%) ---")
    for n in SHARED:
        j = NAMES9.index(n)
        e_ = 100 * np.abs(err[:, j])
        iden = np.median(e_) <= 10 and e_.max() <= 25
        if iden:
            identified.append(n)
        log.info("  %-3s med %6.1f%%  worst %7.1f%%  %s", n, np.median(e_), e_.max(),
                 "IDENTIFIED" if iden else "-")
    log.info("held-out median %.2f%%  loss median %.2e", ho_med, np.median(loss))
    verdict = ("BOTH-IS-THE-ANSWER" if len(identified) >= 3 and ho_med <= 3.32 else
               "HYBRID USEFUL" if len(identified) >= 2 and ho_med < 6.23 else
               "HYBRID USELESS")
    log.info("VERDICT (addendum thresholds): %s  (%d identified %s, held-out %.2f%%)",
             verdict, len(identified), identified, ho_med)
    np.savez_compressed(OUT / "coupling_hybrid.npz", err=err, loss=loss, heldout=ho,
                        z_fit=z, z_stage1=z1, truth_z=truth_z, pick=pick,
                        names=np.array(NAMES9), seeds=np.array(SEEDS))
    log.info("saved coupling_hybrid.npz")


if __name__ == "__main__":
    main()
