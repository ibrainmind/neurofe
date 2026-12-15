"""Optimiser fix, step: does cubic delay interpolation remove the mu-landscape ripple?

DECISIONS.md 2026-12-11 diagnosed the mu local-minima ripple as the 1 ms delay buffer's
LINEAR interpolation: it is kinked at every integer-ms crossing, so sweeping mu drags the
gradient across kinks. Measured there: 77 interior local minima at 201 mu grid points
(a pure grid-density artifact family: 3 at 13 points, 4 at 25); smoothing showed the true
landscape is a single bowl with its minimum at the truth. The proposed fix was cubic
(C1) interpolation. core/diffsim.py now has delay_interp="cubic" (default "linear",
regression-tested bit-identical).

PASS CRITERIA, fixed before running:
  P-A  interior local minima along mu (201-point grid, 0.5x..1.5x true mu, strict
       neighbour comparison) drop by >= 10x vs linear, and
  P-B  the cubic landscape's global minimum sits within one grid step of the true mu.
Teachers: draw_teacher(2, seed) for seeds 0..5 (the node1v2 two-node system where the
ripple was found); all parameters at truth except mu, loss = relative MSE against the
teacher's own (linear-interp) data -- the student arm is what changes interpolation.
Teacher data uses the matched protocol of node1v2 (noise-free; this is a landscape
measurement, not a recovery claim).

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.optfix_mu_interp
"""
from __future__ import annotations
import numpy as np
import torch
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
from syn_brain.core.params import draw_teacher
from syn_brain.scripts.node1v2_study import AMPS, PULSE, T, WARM, WINDOW, nets, proto_for

OUT = RESULTS_DIR / "optfix"
GRID = 201
SEEDS = range(6)


def landscape(theta_true, net, proto, y, interp):
    mus = np.linspace(0.5, 1.5, GRID) * float(theta_true["mu"])
    th = {k: (v.clone() if torch.is_tensor(v) else torch.tensor(float(v), dtype=torch.float64))
          for k, v in theta_true.items()}
    th["mu"] = torch.tensor(mus, dtype=torch.float64)       # per-row mu: one sim, 201 rows
    S = proto.n_cond
    ki2 = np.tile(proto.ki, (GRID, 1))
    amp2 = np.tile(proto.amp, GRID)
    pr = ds.Protocol(ki=ki2, amp=amp2, pulse=proto.pulse, T=proto.T,
                     warmup_ms=proto.warmup_ms)
    th["mu"] = torch.tensor(np.repeat(mus, S), dtype=torch.float64)
    with torch.no_grad():
        e = ds.run(th, net, pr, noise_scale=0.0, delay_interp=interp)
    sim = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]].reshape(GRID, S, net.c, -1)
    L = ((sim - y) ** 2).mean((1, 2, 3)) / (y ** 2).mean()
    return mus, L.numpy()


def interior_minima(L):
    return int(((L[1:-1] < L[:-2]) & (L[1:-1] < L[2:])).sum())


def main():
    log = get_logger("optfix_mu_interp")
    torch.set_num_threads(2)          # polite: the cohort fits own the machine tonight
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for seed in SEEDS:
        theta = draw_teacher(2, seed=seed, spread=0.5).effective
        net = nets()[1]
        proto = proto_for(2)
        with torch.no_grad():
            e = ds.run({k: torch.tensor(float(v), dtype=torch.float64) if not torch.is_tensor(v)
                        else v for k, v in theta.items()}, net, proto, noise_scale=0.0)
        y = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]
        row = {"seed": seed}
        for interp in ("linear", "cubic"):
            # DIAGNOSTIC RERUN after the pre-stated criteria FAILED on the first pass:
            # teacher and student now share the interpolation (matched), so a cubic student
            # has no linear-teacher mismatch floor. The first-run FAIL stands and is reported;
            # this rerun asks WHY. Recorded in DECISIONS.md 2026-12-15.
            with torch.no_grad():
                e2 = ds.run({k: torch.tensor(float(v), dtype=torch.float64)
                             for k, v in theta.items()}, net, proto, noise_scale=0.0,
                            delay_interp=interp)
            y = ds.baseline_correct(e2.mean(1))[..., WINDOW[0]:WINDOW[1]]
            mus, L = landscape(theta, net, proto, y, interp)
            n = interior_minima(L)
            am = int(np.argmin(L))
            off = abs(mus[am] - float(theta["mu"])) / (mus[1] - mus[0])
            row[interp] = (n, off)
            log.info("seed %d %-6s interior minima %3d  argmin offset %.1f grid steps  "
                     "L(min) %.2e", seed, interp, n, off, L.min())
        res.append(row)
    lin = np.array([r["linear"][0] for r in res]); cub = np.array([r["cubic"][0] for r in res])
    offs = np.array([r["cubic"][1] for r in res])
    pa = bool(np.median(cub) <= np.median(lin) / 10)
    pb = bool((offs <= 1).all())
    log.info("=" * 68)
    log.info("linear minima median %d; cubic median %d; cubic argmin offsets %s",
             int(np.median(lin)), int(np.median(cub)), offs.tolist())
    log.info("P-A (>=10x fewer minima): %s   P-B (argmin at truth +-1 step): %s",
             "PASS" if pa else "FAIL", "PASS" if pb else "FAIL")
    log.info("VERDICT: %s", "PASS" if (pa and pb) else "FAIL")
    np.savez_compressed(OUT / "mu_interp.npz",
                        lin=lin, cub=cub, offs=offs, seeds=np.array(list(SEEDS)))


if __name__ == "__main__":
    main()
