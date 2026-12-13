"""C3: what does assuming the WRONG coupling form cost?

Plan: syn_brain/docs/coupling_comparison_plan.txt. Thresholds fixed there before this ran.

Teacher simulated with form A, student fitted with form B, N=10, 16 teachers, all 9 parameters,
each form at its OWN calibrated g* (C1/C2 -- g is not the same physical quantity across forms,
so a shared g would be meaningless).

g IS EXCLUDED from the mismatched-cell error table on purpose: when teacher and student use
different forms, the teacher's g and the student's g are different quantities (a potential gain
vs a rate gain) and "recovery error" for it has no meaning. The shared, physically comparable
parameters -- a, b, c1-c4, mu, k -- are reported throughout, and held-out prediction is reported
for every cell because that is the quantity that survives the units problem.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.coupling_crossover <teacher> <student>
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

SEEDS = list(range(100, 116))
ITERS = 300
N = 10
HELD_AMPS = (1500.0, 3000.0)
GSTAR = {"laplacian": 30.0, "momi": 100.0,
         "non_diffusive": 100.0, "non_diffusive_centred": 300.0}
SHARED = [n for n in NAMES9 if n != "g"]       # g is not comparable across forms


def proto(n_sets, amps):
    ki = np.zeros((n_sets * len(amps), N)); ki[:, 0] = 1.0
    return ds.Protocol(ki=ki, amp=np.tile(np.asarray(amps, float), n_sets),
                       pulse=PULSE, T=T, warmup_ms=WARM)


def sim(net, theta, amps, mode):
    n = len(next(iter(theta.values())))
    th = {k: v.repeat_interleave(len(amps)) for k, v in theta.items()}
    with torch.no_grad():
        e = ds.run(th, net, proto(n, amps), noise_scale=0.0, coupling_mode=mode).mean(1)
    return e.numpy().reshape(n, len(amps), *e.shape[-2:])


def main(t_mode, s_mode):
    log = get_logger("coupling_crossover")
    net = ds.Net.from_anatomy(load_anatomy(N))
    n_t = len(SEEDS)
    log.info("C3 teacher=%s (g*=%g)  student=%s (g*=%g)  N=%d  %d teachers",
             t_mode, GSTAR[t_mode], s_mode, GSTAR[s_mode], N, n_t)

    t_base = dict(ds.NOMINAL_EFF, g=GSTAR[t_mode])
    s_base = dict(ds.NOMINAL_EFF, g=GSTAR[s_mode])
    truths = [draw_teacher(N, seed=s, spread=0.5).effective for s in SEEDS]
    # rescale each teacher's g to the TEACHER form's operating point
    theta_true = {k: torch.tensor([float(t[k]) for t in truths], dtype=torch.float64)
                  for k in ds.PARAM_NAMES}
    theta_true["g"] = theta_true["g"] * (GSTAR[t_mode] / ds.NOMINAL_EFF["g"])
    target = sim(net, theta_true, AMPS, t_mode)

    r = fit(target.reshape(n_t * len(AMPS), *target.shape[-2:]), net, proto(n_t, AMPS),
            list(NAMES9), z0=np.zeros((n_t, len(NAMES9))), base=s_base, iters=ITERS,
            window=WINDOW, log=log, log_every=100, n_fits=n_t, coupling_mode=s_mode)

    truth_z = np.stack([[np.log(float(theta_true[n][i]) / s_base[n]) for n in NAMES9]
                        for i in range(n_t)])
    err = np.exp(r["z"][-1] - truth_z) - 1
    loss = np.asarray(r["loss"][-1]).reshape(-1)

    theta_fit = {k: torch.full((n_t,), float(s_base[k]), dtype=torch.float64)
                 for k in ds.PARAM_NAMES}
    for j, n in enumerate(NAMES9):
        theta_fit[n] = torch.tensor(s_base[n] * np.exp(r["z"][-1][:, j]))
    bc = lambda x: ds.baseline_correct(torch.tensor(x))[..., LATE:].numpy()
    p_, t_ = bc(sim(net, theta_fit, HELD_AMPS, s_mode)), bc(sim(net, theta_true, HELD_AMPS, t_mode))
    ho = np.sqrt(((p_ - t_) ** 2).mean((-1, -2))) / np.sqrt((t_ ** 2).mean((-1, -2)))

    matched = t_mode == s_mode
    log.info("--- %s -> %s (%s) ---", t_mode, s_mode, "MATCHED" if matched else "MISMATCHED")
    # ACCURACY, BIAS and TRACKING are different questions and are kept separate.
    # Under misspecification an unbiased value is not a reasonable ask, but a biomarker only
    # has to RANK subjects correctly -- see docs/misspecification_plan.txt section 3.
    log.info("  %-3s %8s %8s %8s %7s  %s", "par", "med|e|", "worst", "bias", "rho", "verdict")
    track = {}
    for n in SHARED:
        j = NAMES9.index(n)
        e = 100 * np.abs(err[:, j]); signed = 100 * np.median(err[:, j])
        rho = spearmanr(truth_z[:, j], r["z"][-1][:, j]).statistic
        track[n] = float(rho)
        tags = []
        if rho >= 0.7:
            tags.append("TRACKS")
            if np.median(e) <= 25:
                tags.append("REPORTABLE")
        if np.median(e) <= 10 and e.max() <= 25:
            tags.append("IDENTIFIED")
        log.info("  %-3s %7.1f%% %7.1f%% %+7.1f%% %+6.2f  %s", n, np.median(e), e.max(),
                 signed, rho, " ".join(tags) or "-")
    log.info("  USABLE AS BIOMARKER (rho>=0.7): %d/%d  %s",
             sum(v >= 0.7 for v in track.values()), len(track),
             [n for n, v in track.items() if v >= 0.7])
    if matched:
        j = NAMES9.index("g"); e = 100 * np.abs(err[:, j])
        log.info("  %-3s median %6.1f%%  worst %7.1f%%   (matched only)", "g",
                 np.median(e), e.max())
    else:
        log.info("  g   excluded: not the same quantity under two different forms")
    log.info("held-out median %.2f%% / %.2f%%   final loss median %.2e",
             100 * np.median(ho[:, 0]), 100 * np.median(ho[:, 1]), np.median(loss))
    np.savez_compressed(OUT / f"cross_{t_mode}__{s_mode}.npz", err=err, loss=loss, heldout=ho,
                        names=np.array(NAMES9), seeds=np.array(SEEDS), z_fit=r["z"][-1],
                        truth_z=truth_z, track=np.array([track.get(n, np.nan) for n in NAMES9]),
                        t_mode=t_mode, s_mode=s_mode)
    log.info("saved cross_%s__%s.npz", t_mode, s_mode)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
