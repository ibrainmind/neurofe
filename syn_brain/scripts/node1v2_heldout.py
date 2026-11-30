"""E3b: held-out prediction error for the fits produced by node1v2_study.e3().

The plan (docs/node1v2_study_plan.txt, E3) requires prediction and parameter recovery to be
reported SEPARATELY, because the 10-node study ended with predictions accurate to 0.1% while
loop gains were 10-30% wrong -- and that distinction is the single most useful thing it
produced.

"Held out" here means stimulus amplitudes the fit never saw. The fit used 500/1000/2000; this
evaluates at 1500 (interpolation) and 3000 (extrapolation, 1.5x beyond the training range).
Nothing is re-fitted: the recovered parameters are reconstructed exactly from the saved arrays
(err = exp(z_hat - z_true) - 1  =>  z_hat = z_true + log1p(err)) and simply re-simulated.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_heldout
"""

from __future__ import annotations

import numpy as np
import torch

from syn_brain.core.paths import RESULTS_DIR, get_logger
from syn_brain.core import diffsim as ds
from syn_brain.scripts.node1v2_study import OUT, PULSE, T, WARM, LATE, nets

HELD_AMPS = (1500.0, 3000.0)


def rel_err(pred, true):
    """Relative r.m.s. error over the response window, per (subject, condition)."""
    p, t = ds.baseline_correct(pred)[..., LATE:], ds.baseline_correct(true)[..., LATE:]
    num = (p - t).pow(2).mean((-1, -2)).sqrt()
    return (num / t.pow(2).mean((-1, -2)).sqrt()).numpy()


def main():
    log = get_logger("node1v2_heldout")
    d = np.load(OUT / "e3_recovery.npz")
    net1, net2 = nets()
    out = {}
    for lab, net in (("n1", net1), ("n2", net2)):
        names = [str(s) for s in d[f"{lab}_names"]]
        z_hat = d[f"{lab}_truth_z"] + np.log1p(d[f"{lab}_err"])     # exact reconstruction
        n_t = z_hat.shape[0]
        # full z vectors (unfitted parameters stay at nominal, i.e. z = 0) for student & teacher
        def theta_of(zrows):
            z = torch.zeros((n_t, len(HELD_AMPS), len(ds.PARAM_NAMES)), dtype=torch.float64)
            for i, n in enumerate(names):
                z[:, :, ds.PARAM_NAMES.index(n)] = torch.as_tensor(zrows[:, i:i + 1])
            th = ds.theta_from_z(z.reshape(-1, len(ds.PARAM_NAMES)), base=ds.NOMINAL_EFF)
            return th
        p = ds.Protocol(ki=np.tile(np.eye(net.n)[:1], (n_t * len(HELD_AMPS), 1)),
                        amp=np.tile(np.array(HELD_AMPS), n_t),
                        pulse=PULSE, T=T, warmup_ms=WARM)
        with torch.no_grad():
            pred = ds.run(theta_of(z_hat), net, p, noise_scale=0.0)[:, 0]
            true = ds.run(theta_of(d[f"{lab}_truth_z"]), net, p, noise_scale=0.0)[:, 0]
        e = rel_err(pred, true).reshape(n_t, len(HELD_AMPS))
        out[f"{lab}_heldout"] = e
        for t_i in range(n_t):
            log.info("E3b %s t%d  held-out rel err  %s   (training loss %.1e)", lab, t_i,
                     "  ".join(f"amp{int(a)}={100*v:.2f}%" for a, v in zip(HELD_AMPS, e[t_i])),
                     d[f"{lab}_loss"][t_i])
        log.info("E3b %s MEDIAN held-out %s", lab,
                 "  ".join(f"amp{int(a)}={100*v:.2f}%" for a, v in zip(HELD_AMPS, np.median(e, 0))))
    np.savez_compressed(OUT / "e3b_heldout.npz", amps=np.array(HELD_AMPS), **out)
    log.info("E3b saved")


if __name__ == "__main__":
    main()
