"""Adversarial check: is the two-node failure just too small an iteration budget?

E3 ran 300 Adam iterations. If 10x more iterations converges the five failed subjects, then
"the optimiser fails" overstates it -- the honest statement would be "300 iterations is not
enough", which is a far more benign finding. This re-runs the 2-node arm at 3000 iterations,
everything else identical.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_iters
"""
from __future__ import annotations
import numpy as np, torch
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.fitting import fit
from syn_brain.scripts.node1v2_study import (OUT, AMPS, PULSE, T, WARM, WINDOW, NAMES9,
                                             nets, proto_for)

ITERS = 3000


def main():
    log = get_logger("node1v2_iters")
    _, net2 = nets()
    n_t = 6
    p1 = proto_for(2)
    truths = [draw_teacher(2, seed=t, spread=0.5).effective for t in range(n_t)]
    pb = ds.Protocol(ki=np.tile(p1.ki, (n_t, 1)), amp=np.tile(p1.amp, n_t),
                     pulse=PULSE, T=T, warmup_ms=WARM)
    thb = {k: torch.tensor(np.repeat([float(tr[k]) for tr in truths], len(AMPS)),
                           dtype=torch.float64) for k in ds.PARAM_NAMES}
    with torch.no_grad():
        tgt = ds.run(thb, net2, pb, noise_scale=0.0)[:, 0].numpy()
    truth_z = np.stack([[np.log(tr[n] / ds.NOMINAL_EFF[n]) for n in NAMES9] for tr in truths])
    r = fit(tgt, net2, pb, NAMES9, z0=np.zeros((n_t, len(NAMES9))), iters=ITERS,
            window=WINDOW, log=log, log_every=250, n_fits=n_t)
    err = np.exp(r["z"][-1] - truth_z) - 1
    loss = np.asarray(r["loss"][-1]).reshape(-1)
    old = np.load(OUT / "e3_recovery.npz")
    gi = NAMES9.index("g")
    log.info("subject | loss @300 -> @%d | err g @300 -> @%d", ITERS, ITERS)
    for t in range(n_t):
        log.info("  t%d    | %.1e -> %.1e | %+.1f%% -> %+.1f%%", t,
                 old["n2_loss"][t], loss[t],
                 100 * old["n2_err"][t, gi], 100 * err[t, gi])
    log.info("median |err g|: %.1f%% @300  ->  %.1f%% @%d",
             100 * np.median(np.abs(old["n2_err"][:, gi])),
             100 * np.median(np.abs(err[:, gi])), ITERS)
    np.savez_compressed(OUT / "e3c_iters.npz", err=err, loss=loss,
                        names=np.array(NAMES9), iters=ITERS)
    log.info("saved")


if __name__ == "__main__":
    main()
