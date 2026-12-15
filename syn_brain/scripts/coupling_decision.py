"""Coupling decision: re-run the crossover cells WITH the fix stack; apply the switch rule.

Pre-registration: docs/coupling_decision_prereg.txt (2026-12-15, switch rule fixed before the
missing cells were run). momi->momi is NOT re-run: D2's result (results/node1v2/
momi_findability.npz) is loaded as the M cell, exactly as declared.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.coupling_decision run <t_mode> <s_mode>
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.coupling_decision analyse
"""
from __future__ import annotations
import sys
import numpy as np, torch
from scipy.stats import spearmanr
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy
from syn_brain.core.fitting import fit
from syn_brain.scripts.node1v2_study import OUT, AMPS, PULSE, T, WARM, WINDOW, LATE, NAMES9
from syn_brain.scripts.coupling_crossover import proto, sim, GSTAR, SHARED, SEEDS, ITERS, N

R_STARTS = 4
BOUND = np.log(5.0)
B_K = np.log(50.0)
MU_GRID = 13
HELD = (1500.0, 3000.0)


def run_cell(t_mode, s_mode, log):
    net = ds.Net.from_anatomy(load_anatomy(N))
    n_t = len(SEEDS)
    base = dict(ds.NOMINAL_EFF, g=GSTAR[s_mode])
    log.info("CELL %s->%s with fix stack (bounds, mu-init, %d restarts)",
             t_mode, s_mode, R_STARTS)
    truths = [draw_teacher(N, seed=s, spread=0.5).effective for s in SEEDS]
    theta_true = {k: torch.tensor([float(t[k]) for t in truths], dtype=torch.float64)
                  for k in ds.PARAM_NAMES}
    theta_true["g"] = theta_true["g"] * (GSTAR[t_mode] / ds.NOMINAL_EFF["g"])
    target = sim(net, theta_true, AMPS, t_mode)
    y = ds.baseline_correct(torch.tensor(target))[..., WINDOW[0]:WINDOW[1]]

    # mu-init: scan mu with the STUDENT form against the teacher target (no truth used)
    mus = np.linspace(0.5, 1.5, MU_GRID) * base["mu"]
    th = {k: torch.full((n_t * MU_GRID,), float(base[k]), dtype=torch.float64)
          for k in ds.PARAM_NAMES}
    th["mu"] = torch.tensor(np.tile(mus, n_t), dtype=torch.float64)
    pr = proto(n_t * MU_GRID, AMPS)
    thr = {k: v.repeat_interleave(len(AMPS)) for k, v in th.items()}
    with torch.no_grad():
        e = ds.run(thr, net, pr, noise_scale=0.0, coupling_mode=s_mode)
    sm = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]
    sm = sm.reshape(n_t, MU_GRID, len(AMPS), *sm.shape[-2:])
    L = ((sm - y[:, None]) ** 2).mean((2, 3, 4))
    z_mu0 = np.log(mus[np.argmin(L.numpy(), axis=1)] / base["mu"])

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
    bounds = np.full(len(NAMES9), BOUND); bounds[NAMES9.index("k")] = B_K
    z0 = np.clip(z0, -0.95 * bounds, 0.95 * bounds)
    tgtF = np.repeat(target, R_STARTS, axis=0)
    r = fit(tgtF.reshape(F * len(AMPS), *target.shape[-2:]), net, proto(F, AMPS),
            list(NAMES9), z0=z0, base=base, iters=ITERS, window=WINDOW, log=log,
            log_every=50, n_fits=F, coupling_mode=s_mode, bounds=bounds)
    lossF = np.asarray(r["loss"][-1]).reshape(n_t, R_STARTS)
    zF = r["z"][-1].reshape(n_t, R_STARTS, len(NAMES9))
    pick = lossF.argmin(1)
    loss = lossF[np.arange(n_t), pick]
    z = zF[np.arange(n_t), pick]
    truth_z = np.stack([[np.log(float(theta_true[n][i]) / base[n]) for n in NAMES9]
                        for i in range(n_t)])
    err = np.exp(z - truth_z) - 1
    theta_fit = {k: torch.full((n_t,), float(base[k]), dtype=torch.float64)
                 for k in ds.PARAM_NAMES}
    for j, n in enumerate(NAMES9):
        theta_fit[n] = torch.tensor(base[n] * np.exp(z[:, j]))
    bc = lambda x: ds.baseline_correct(torch.tensor(x))[..., LATE:].numpy()
    p_ = bc(sim(net, theta_fit, HELD, s_mode))
    t_ = bc(sim(net, theta_true, HELD, t_mode))
    ho = np.sqrt(((p_ - t_) ** 2).mean((-1, -2))) / np.sqrt((t_ ** 2).mean((-1, -2)))
    np.savez_compressed(OUT / f"cross_fix_{t_mode}__{s_mode}.npz", err=err, loss=loss,
                        heldout=ho, z_fit=z, truth_z=truth_z, pick=pick,
                        names=np.array(NAMES9), seeds=np.array(SEEDS))
    log.info("saved cross_fix_%s__%s.npz  held-out median %.2f%%  loss median %.2e",
             t_mode, s_mode, 100 * np.median(ho), np.median(loss))


def cell_stats(err, heldout, names):
    iden = []
    for n in SHARED:
        j = list(names).index(n)
        e = 100 * np.abs(err[:, j])
        if np.median(e) <= 10 and e.max() <= 25:
            iden.append(n)
    return iden, 100 * float(np.median(heldout))


def analyse(log):
    cells = {}
    z = np.load(OUT / "momi_findability.npz")                 # D2 = the M cell, as declared
    cells["M"] = cell_stats(z["err"], z["heldout"], z["names"])
    for key, t, s in (("L", "laplacian", "laplacian"), ("LM", "laplacian", "momi"),
                      ("ML", "momi", "laplacian")):
        z = np.load(OUT / f"cross_fix_{t}__{s}.npz")
        cells[key] = cell_stats(z["err"], z["heldout"], z["names"])
    for k, (iden, ho) in cells.items():
        log.info("  cell %-3s identified %d %-28s held-out %6.2f%%", k, len(iden), iden, ho)
    L_, M_, LM_, ML_ = cells["L"], cells["M"], cells["LM"], cells["ML"]
    S1 = len(M_[0]) >= len(L_[0]) - 1 and M_[1] <= 1.5 * L_[1]
    S2 = LM_[1] <= 1.5 * ML_[1]
    log.info("S1 fittability parity: %s   (M %d ids vs L %d; held-out %.2f vs %.2f x1.5=%.2f)",
             S1, len(M_[0]), len(L_[0]), M_[1], L_[1], 1.5 * L_[1])
    log.info("S2 no extra fragility: %s   (LM %.2f%% <= 1.5 x ML %.2f%% = %.2f%%)",
             S2, LM_[1], ML_[1], 1.5 * ML_[1])
    verdict = ("SWITCH TO MOMI" if (S1 and S2) else
               "SPLIT DEFAULT (momi for intervention, laplacian for system-ID)" if S1
               else "KEEP LAPLACIAN")
    log.info("VERDICT (rule fixed in docs/coupling_decision_prereg.txt): %s", verdict)


def main():
    log = get_logger("coupling_decision")
    if sys.argv[1] == "analyse":
        analyse(log)
    else:
        run_cell(sys.argv[2], sys.argv[3], log)


if __name__ == "__main__":
    main()
