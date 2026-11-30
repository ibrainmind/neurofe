"""One node vs two nodes: run experiments E1-E4 and save arrays for the figures.

Design and rationale: syn_brain/docs/node1v2_study_plan.txt
Figures (separate, reviewable):  syn_brain/scripts/node1v2_figures.py

Everything goes through core/diffsim.py, which tests/test_diffsim.py pins to core/simulator.py
and thence to neurofe. No simulator is reimplemented here -- a parallel copy is exactly how the
sample-and-hold bug (E1) survived unnoticed.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_study
Writes syn_brain/results/node1v2/*.npz
"""

from __future__ import annotations

import numpy as np
import torch

from syn_brain.core.paths import RESULTS_DIR, get_logger
from syn_brain.core.anatomy import load_anatomy
from syn_brain.core.params import draw_teacher
from syn_brain.core.ladder import REAL_BASELINE_STD_UV
from syn_brain.core import diffsim as ds
from syn_brain.core.fitting import fit

OUT = RESULTS_DIR / "node1v2"
AMPS = (500.0, 1000.0, 2000.0)
PULSE, T, WARM = (110, 120), 400, 1000
WINDOW, LATE = (100, 400), 170
NAMES9 = tuple(n for n in ds.PARAM_NAMES if n != "std_in")           # a b g c1-c4 mu k
NAMES7 = tuple(n for n in NAMES9 if n not in ("g", "mu"))            # 1 node: no coupling
G_SWEEP = (250., 500., 750., 1000., 1500., 2000., 3000.)
SIGMA = REAL_BASELINE_STD_UV


def nets():
    """(net1, net2) -- the SAME parcel with and without its one partner.

    load_anatomy(2) keeps Schaefer parcels 0 and 199: one symmetric connection, true tract
    length 164.8 mm, true 62-channel leadfield columns. The 1-node arm is parcel 0 alone with
    w = 0; load_anatomy(1) cannot be used because normalising a 1x1 zero SC gives NaN.
    """
    a2 = load_anatomy(2)
    net2 = ds.Net.from_anatomy(a2)
    net1 = ds.Net(w_n=torch.zeros((1, 1), dtype=torch.float64),
                  dist=torch.zeros((1, 1), dtype=torch.float64),
                  lm_dm=net2.lm_dm[:, :1].clone(), n=1, c=net2.c)
    return net1, net2


def proto_for(n_nodes):
    """Single pulse into node 0, three amplitudes. Identical for both arms, so the arms differ
    only by the presence of the partner node."""
    ki = np.zeros((len(AMPS), n_nodes))
    ki[:, 0] = 1.0
    return ds.Protocol(ki=ki, amp=np.array(AMPS), pulse=PULSE, T=T, warmup_ms=WARM)


def theta_of(d, n=None):
    return {k: torch.tensor(float(d[k]), dtype=torch.float64) for k in ds.PARAM_NAMES}


def late_rms(eeg):
    y = ds.baseline_correct(eeg)[..., LATE:]
    return float((y - y.mean(-1, keepdim=True)).pow(2).mean().sqrt())


# ---------------------------------------------------------------- E1: the hold artefact
def e1(log):
    """Sweep g, 2 nodes, self term held for 1 ms vs updated every 0.1 ms.

    Swept with the input clip ON (U_BOUND = 500, as the model is normally run) and OFF
    (U_BOUND = 1e6). The clip is load-bearing for this question: with it on, the artefact is
    almost invisible in the EEG, which is why it went unnoticed for weeks; with it off the
    held scheme diverges while the correct one does not.
    """
    _, net2 = nets()
    p = proto_for(2)
    rows, traces = [], {}
    u_default = ds.U_BOUND
    for clip in (True, False):
        ds.U_BOUND = u_default if clip else 1e6
        for g in G_SWEEP:
            for hold in (False, True):
                th = theta_of(dict(ds.NOMINAL_EFF, g=g))
                with torch.no_grad():
                    eeg = ds.run(th, net2, p, noise_scale=0.0, selfterm_hold=hold)
                y = eeg[:, 0]                                  # (cond, chan, T)
                lr = late_rms(y) if torch.isfinite(y).all() else float("inf")
                rows.append((g, int(hold), int(clip), lr, float(y.abs().max())))
                if g in (500., 1000., 2000.):
                    traces[f"g{int(g)}_hold{int(hold)}_clip{int(clip)}"] = \
                        ds.baseline_correct(y)[1, 0].numpy()
                log.info("E1 clip=%d g=%6.0f hold=%d  late rms %9.4f uV  peak %9.3f uV",
                         clip, g, hold, lr, rows[-1][4])
    ds.U_BOUND = u_default
    # sub-step trace at one g: the staircase that IS the mechanism
    sub = {}
    for hold in (False, True):
        th = theta_of(dict(ds.NOMINAL_EFF, g=1000.0))
        with torch.no_grad():
            _, (c, E) = ds.run(th, net2, p, noise_scale=0.0, selfterm_hold=hold,
                               trace_substep=True)
        sub[f"coupling_hold{int(hold)}"] = c[:, 1, 0].numpy()   # cond 1 (amp 1000), node 0
        sub[f"E_hold{int(hold)}"] = E[:, 1, 0].numpy()
    np.savez_compressed(OUT / "e1_hold.npz", sweep=np.array(rows),
                        g_sweep=np.array(G_SWEEP), **traces, **sub)
    log.info("E1 saved")


# ------------------------------------------------- E2: what one connection does to the CRB
def jacobian(net, p, names, h=1e-4):
    """d EEG / d log-parameter by central differences, in float64."""
    base = {k: float(v) for k, v in ds.NOMINAL_EFF.items()}

    def eeg_at(z):
        zz = torch.zeros(len(ds.PARAM_NAMES), dtype=torch.float64)
        for i, n in enumerate(names):
            zz[ds.PARAM_NAMES.index(n)] = z[i]
        with torch.no_grad():
            e = ds.run(ds.theta_from_z(zz, base=base), net, p, noise_scale=0.0)
        return ds.baseline_correct(e[:, 0])[..., WINDOW[0]:WINDOW[1]].numpy()

    cols = []
    for i in range(len(names)):
        dz = np.zeros(len(names)); dz[i] = h
        cols.append((eeg_at(dz) - eeg_at(-dz)) / (2 * h))
    return np.stack(cols, -1)                                   # (cond, chan, t, p)


def crb(J, names, sigma=SIGMA):
    """Cramer-Rao bound per log-parameter.

    A parameter the data cannot see at all (the 1-node arm has NO coupling, so g and mu have
    identically zero Jacobian columns) leaves F singular. pinv then returns ~0 variance for
    that direction, which reads as "perfectly determined" -- the exact opposite of the truth.
    Those parameters are reported as inf instead.
    """
    Jm = J.reshape(-1, len(names))
    sens = np.sqrt((Jm ** 2).mean(0))
    F = Jm.T @ Jm / sigma ** 2
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(F, rcond=1e-15)), 0, None))
    se[sens <= 1e-300] = np.inf
    return se, np.linalg.eigvalsh(F), sens


def e2(log):
    net1, net2 = nets()
    out = {}
    for lab, net in (("n1", net1), ("n2", net2)):
        J = jacobian(net, proto_for(net.n), NAMES9)
        se, ev, sens = crb(J, NAMES9)
        out[f"{lab}_se"], out[f"{lab}_eig"], out[f"{lab}_sens"] = se, ev, sens
        log.info("E2 %s CRB: %s", lab,
                 "  ".join(f"{n}={100*v:.3g}%" if np.isfinite(v) and v < 1e3 else f"{n}=inf"
                           for n, v in zip(NAMES9, se)))
        log.info("E2 %s sensitivity (rms dEEG/dlog): %s", lab,
                 "  ".join(f"{n}={v:.2e}" for n, v in zip(NAMES9, sens)))
    np.savez_compressed(OUT / "e2_crb.npz", names=np.array(NAMES9), **out)
    log.info("E2 saved")


# ------------------------------------------------------- E3: teacher-student recovery, 1 vs 2
def e3(log, n_teachers=6, iters=300):
    """Fit n_teachers at once with core/fitting.fit(n_fits=...), which is the same arithmetic
    as fitting them one by one (bit-identical trajectories, tests/test_diffsim.py) but far
    cheaper -- the Euler loop is dispatch-bound, so widening the batch is nearly free."""
    net1, net2 = nets()
    res = {}
    for lab, net, names in (("n1", net1, NAMES7), ("n2", net2, NAMES9)):
        p1 = proto_for(net.n)
        truths = [draw_teacher(2, seed=t, spread=0.5).effective for t in range(n_teachers)]
        pb = ds.Protocol(ki=np.tile(p1.ki, (n_teachers, 1)), amp=np.tile(p1.amp, n_teachers),
                         pulse=PULSE, T=T, warmup_ms=WARM)
        thb = {k: torch.tensor(np.repeat([float(tr[k]) for tr in truths], len(AMPS)),
                               dtype=torch.float64) for k in ds.PARAM_NAMES}
        with torch.no_grad():
            tgt = ds.run(thb, net, pb, noise_scale=0.0)[:, 0].numpy()
        truth_z = np.stack([[np.log(tr[n] / ds.NOMINAL_EFF[n]) for n in names]
                            for tr in truths])
        r = fit(tgt, net, pb, names, z0=np.zeros((n_teachers, len(names))), iters=iters,
                window=WINDOW, log=log, log_every=50, n_fits=n_teachers)
        err = np.exp(r["z"][-1] - truth_z) - 1
        res[f"{lab}_err"] = err
        res[f"{lab}_loss"] = np.asarray(r["loss"][-1]).reshape(-1)
        res[f"{lab}_names"] = np.array(names)
        res[f"{lab}_truth_z"] = truth_z
        for t in range(n_teachers):
            log.info("E3 %s t%d loss %.2e  %s", lab, t, res[f"{lab}_loss"][t],
                     " ".join(f"{n}={100*v:+.1f}%" for n, v in zip(names, err[t])))
    np.savez_compressed(OUT / "e3_recovery.npz", **res)
    log.info("E3 saved")


# ------------------------------------------------------------- E4: integration step accuracy
def e4(log):
    """Issue B: step SIZE, not which terms are updated. Same correct scheme, finer dt."""
    _, net2 = nets()
    p = proto_for(2)
    out = {}
    for g in (1000., 2000.):
        for lab, step, hid in (("dt0.1ms", 1e-4, 10), ("dt0.01ms", 1e-5, 100)):
            th = theta_of(dict(ds.NOMINAL_EFF, g=g))
            with torch.no_grad():
                eeg = ds.run(th, net2, p, noise_scale=0.0, step_size=step, hidden=hid)
            y = ds.baseline_correct(eeg[:, 0])[1, 0].numpy()
            out[f"g{int(g)}_{lab}"] = y
            log.info("E4 g=%.0f %-9s late rms %.5f uV", g, lab, late_rms(eeg[:, 0]))
    np.savez_compressed(OUT / "e4_step.npz", **out)
    log.info("E4 saved")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = get_logger("node1v2_study")
    net1, net2 = nets()
    log.info("1-node arm: N=%d, coupling w=0 | 2-node arm: N=%d, w=%.4f, dist=%.1f mm, "
             "delay at nominal mu = %.1f ms", net1.n, net2.n, float(net2.w_n[0, 1]),
             float(net2.dist[0, 1]), float(net2.dist[0, 1]) / ds.NOMINAL_EFF["mu"])
    e1(log); e2(log); e4(log); e3(log)
    log.info("all experiments done -> %s", OUT)


if __name__ == "__main__":
    main()
