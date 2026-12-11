"""The identifiable core: how many parameters can we get, and do they generalize?

Plan and pre-registered thresholds: syn_brain/docs/identifiable_core_plan.txt

Three arms, all on the SAME sixteen fresh teachers (seeds 100-115), all 2-node, all with the
settings E3 used (Adam, 300 iterations, noise-free, same window):

    full          fit all 9 parameters                        -- confirmatory replication of E3
    core_oracle   fit {a, mu, k}, nuisance held at TRUE       -- is 3-D search easier than 9-D?
    core_nominal  fit {a, mu, k}, nuisance held at NOMINAL    -- THE REALISTIC ARM
    ext_nominal   fit {a, b, c3, mu, k}, nuisance at NOMINAL  -- only if core_nominal passes

The verdict is tied to core_nominal, the only arm that does not get to know the answer.

Held-out generalization is evaluated in the same pass, at stimulus amplitudes never fitted
(1500, and 3000 = 1.5x beyond the training range), with no re-fitting.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.core_study <arm>
"""

from __future__ import annotations

import numpy as np
import torch

from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy
from syn_brain.core.fitting import fit
from syn_brain.scripts.node1v2_study import (OUT, AMPS, PULSE, T, WARM, WINDOW, LATE,
                                             NAMES9, nets, proto_for)

SEEDS = list(range(100, 116))          # fresh: E3 used 0-5 and only nominated the core

# Quality gate, FIXED 2026-11-30 before it was ever applied to fresh data. A fit is ACCEPTED
# iff its final training loss is below this. The loss is normalised per fit by the target's
# mean square, so it is comparable across cohorts and across N. The value is the median final
# loss of the 16-teacher `full` arm (1.386e-2), rounded. Nothing about the truth enters it --
# which is the point: a clinician has the training loss and does not have the truth.
GATE = 1.5e-2
ITERS = 300
HELD_AMPS = (1500.0, 3000.0)
CORE = ("a", "mu", "k")
EXT = ("a", "b", "c3", "mu", "k")

ARMS = {                               # (fitted names, nuisance source)
    "full":         (NAMES9, None),
    "core_oracle":  (CORE,   "true"),
    "core_nominal": (CORE,   "nominal"),
    "ext_nominal":  (EXT,    "nominal"),
}


NET = None          # set by main(); the scale arm swaps the network and nothing else


def batched_proto(n_sets, amps):
    p1 = proto_for(NET.n)
    return ds.Protocol(ki=np.tile(p1.ki[:1], (n_sets * len(amps), 1)),
                       amp=np.tile(np.asarray(amps, float), n_sets),
                       pulse=PULSE, T=T, warmup_ms=WARM)


def simulate(theta_rows, amps):
    """theta_rows: dict name -> (n_sets,) tensor. Returns the RAW trace (n_sets, n_amp, chan, T).

    Deliberately unwindowed and not baseline-corrected: core/fitting.fit applies both to the
    target itself, so handing it a pre-windowed array silently mismatches by the warm-up length.
    """
    n_sets = len(next(iter(theta_rows.values())))
    p = batched_proto(n_sets, amps)
    th = {k: v.repeat_interleave(len(amps)) for k, v in theta_rows.items()}
    with torch.no_grad():
        e = ds.run(th, NET, p, noise_scale=0.0).mean(1)
    return e.numpy().reshape(n_sets, len(amps), *e.shape[-2:])


def heldout_err(theta_fit, theta_true):
    """Relative r.m.s. error on amplitudes never fitted, per (subject, amplitude).

    Same definition as scripts/node1v2_heldout.py: baseline-corrected, late window only.
    """
    f = lambda th: ds.baseline_correct(
        torch.tensor(simulate(th, HELD_AMPS)))[..., LATE:].numpy()
    p, t = f(theta_fit), f(theta_true)
    return (np.sqrt(((p - t) ** 2).mean((-1, -2))) / np.sqrt((t ** 2).mean((-1, -2))))


def main(arm, n_nodes=2):
    global NET
    NET = nets()[1] if n_nodes == 2 else ds.Net.from_anatomy(load_anatomy(n_nodes))
    names, nuisance = ARMS[arm]
    log = get_logger("core_study")
    n_t = len(SEEDS)
    log.info("arm %r, N=%d: fitting %s | nuisance=%s | %d teachers (seeds %d-%d)",
             arm, n_nodes, list(names), nuisance, n_t, SEEDS[0], SEEDS[-1])

    # the drawn parameters are global and identical at every N for a given seed, so changing
    # n_nodes changes ONLY the network -- a controlled scale test, not a different experiment
    truths = [draw_teacher(n_nodes, seed=s, spread=0.5).effective for s in SEEDS]
    theta_true = {k: torch.tensor([float(tr[k]) for tr in truths], dtype=torch.float64)
                  for k in ds.PARAM_NAMES}
    target = simulate(theta_true, AMPS)
    tgt_flat = target.reshape(n_t * len(AMPS), *target.shape[-2:])

    # base: what an un-fitted parameter is pinned to. Scalars broadcast; a (n_fits,) tensor
    # gives each teacher its own value, which is how the oracle arm pins nuisance to truth.
    if nuisance == "true":
        base = {k: (theta_true[k] if k not in names else float(ds.NOMINAL_EFF[k]))
                for k in ds.PARAM_NAMES}
    else:                                   # None or "nominal" -- unfitted stay at nominal
        base = {k: float(ds.NOMINAL_EFF[k]) for k in ds.PARAM_NAMES}

    r = fit(tgt_flat, NET, batched_proto(n_t, AMPS), list(names),
            z0=np.zeros((n_t, len(names))), base=base, iters=ITERS,
            window=WINDOW, log=log, log_every=50, n_fits=n_t)

    truth_z = np.stack([[np.log(tr[n] / ds.NOMINAL_EFF[n]) for n in names] for tr in truths])
    err = np.exp(r["z"][-1] - truth_z) - 1
    loss = np.asarray(r["loss"][-1]).reshape(-1)

    # recovered full parameter vector, for the held-out check
    theta_fit = dict(theta_true)
    for k in ds.PARAM_NAMES:
        theta_fit[k] = (theta_true[k].clone() if (nuisance == "true" and k not in names)
                        else torch.full((n_t,), float(ds.NOMINAL_EFF[k]), dtype=torch.float64))
    for j, n in enumerate(names):
        theta_fit[n] = torch.tensor(ds.NOMINAL_EFF[n] * np.exp(r["z"][-1][:, j]))
    ho = heldout_err(theta_fit, theta_true)

    log.info("--- arm %s: per-parameter (threshold: median<=10%% AND worst<=25%%) ---", arm)
    verdict = {}
    for j, n in enumerate(names):
        e = 100 * np.abs(err[:, j])
        ok = np.median(e) <= 10 and e.max() <= 25
        verdict[n] = bool(ok)
        log.info("  %-3s median %6.1f%%  worst %6.1f%%  within10 %2d/%d   %s",
                 n, np.median(e), e.max(), int((e <= 10).sum()), n_t,
                 "IDENTIFIED" if ok else "-")
    log.info("held-out rel err: median %s  (threshold <=5%% at both)",
             "  ".join(f"amp{int(a)}={100*np.median(ho[:, i]):.2f}%"
                       for i, a in enumerate(HELD_AMPS)))
    log.info("GENERALIZES: %s", bool(np.all(np.median(ho, 0) <= 0.05)))
    log.info("n IDENTIFIED = %d", sum(verdict.values()))

    acc = loss < GATE                       # the pre-registered gate; uses no truth
    log.info("--- gated at loss < %.1e: %d/%d fits accepted ---", GATE, acc.sum(), n_t)
    if acc.sum() >= 3:
        n_ident = 0
        for j, n in enumerate(names):
            e = 100 * np.abs(err[acc, j])
            ok = np.median(e) <= 10 and e.max() <= 25
            n_ident += ok
            log.info("  [gated] %-3s median %6.1f%%  worst %6.1f%%   %s",
                     n, np.median(e), e.max(), "IDENTIFIED" if ok else "-")
        log.info("[gated] held-out median %s",
                 "  ".join(f"amp{int(a)}={100*np.median(ho[acc, i]):.2f}%"
                           for i, a in enumerate(HELD_AMPS)))
        log.info("[gated] n IDENTIFIED = %d  GENERALIZES = %s", n_ident,
                 bool(np.all(np.median(ho[acc], 0) <= 0.05)))

    tag = arm if n_nodes == 2 else f"{arm}_N{n_nodes}"
    if SEEDS[0] != 100:
        tag = f"{tag}_s{SEEDS[0]}"
    np.savez_compressed(OUT / f"core_{tag}.npz", err=err, loss=loss, heldout=ho,
                        names=np.array(list(names)), truth_z=truth_z,
                        seeds=np.array(SEEDS), amps=np.array(HELD_AMPS))
    log.info("saved core_%s.npz", tag)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 3:                 # fresh cohort for validating the gate
        SEEDS = list(range(int(sys.argv[3]), int(sys.argv[3]) + 16))
    main(sys.argv[1] if len(sys.argv) > 1 else "full",
         int(sys.argv[2]) if len(sys.argv) > 2 else 2)
