"""Does the mu-landscape ripple scale with the delay-buffer rate? The mechanism test.

Context: DECISIONS.md 2026-12-15 (D1) refuted cubic interpolation as the ripple fix; the
surviving hypothesis is the buffer's TEMPORAL quantisation (1 ms storage + held delayed
drive). diffsim now has buffer_rate (updates per ms; rate 1 bit-identical legacy; rates 2-10
verified self-consistent). William's directive: no obligation to neurofe semantics -- the
goal is understanding the backprop framework itself.

PREDICTIONS, fixed before running (teacher and student share the SAME rate -- this is a
landscape measurement):
  P-BUF1 (mechanism) the minima spacing, measured in DELAY (ms), scales as 1/rate:
         median spacing at rate r within +-30% of spacing(rate 1)/r, for r = 2 and 5,
         AND the interior-minima count grows with rate accordingly.
  P-BUF2 (practical payoff) at rate 10 (buffer = integration step), median ripple
         prominence drops >= 10x vs rate 1 -- i.e. the landscape is effectively smooth and
         mu becomes an honestly fittable parameter without the scan-init crutch.
  REFUTED if the spacing does not scale ~1/rate -- then the quantisation story is wrong too
         and the mechanism hunt reopens (recorded either way; this is the pitfalls paper's
         cleanest possible figure).

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.optfix_buffer_rate
"""
from __future__ import annotations
import numpy as np
import torch
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
from syn_brain.core.params import draw_teacher
from syn_brain.scripts.node1v2_study import WINDOW, nets, proto_for

OUT = RESULTS_DIR / "optfix"
GRID = 201
SEEDS = (0, 1, 2)
RATES = (1, 2, 5, 10)
DIST_MM = 164.8                     # the single two-node tract


def landscape(theta, net, proto, y, rate):
    mus = np.linspace(0.5, 1.5, GRID) * float(theta["mu"])
    S = proto.n_cond
    pr = ds.Protocol(ki=np.tile(proto.ki, (GRID, 1)), amp=np.tile(proto.amp, GRID),
                     pulse=proto.pulse, T=proto.T, warmup_ms=proto.warmup_ms)
    th = {k: torch.tensor(float(v), dtype=torch.float64) for k, v in theta.items()}
    th["mu"] = torch.tensor(np.repeat(mus, S), dtype=torch.float64)
    with torch.no_grad():
        e = ds.run(th, net, pr, noise_scale=0.0, buffer_rate=rate)
    sim = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]].reshape(
        GRID, S, net.c, -1)
    L = ((sim - y) ** 2).mean((1, 2, 3)) / (y ** 2).mean()
    return mus, L.numpy()


def minima_stats(mus, L):
    i = np.where((L[1:-1] < L[:-2]) & (L[1:-1] < L[2:]))[0] + 1
    prom = []
    for j in i:
        lo = L[j]
        left = L[:j][::-1]; right = L[j + 1:]
        pl = left[np.argmax(left > lo):].max() if (left > lo).any() else 0
        pr_ = right[np.argmax(right > lo):].max() if (right > lo).any() else 0
        prom.append(min(pl, pr_) - lo)
    d = DIST_MM / mus[i]                        # delay (ms) at each minimum
    spacing = np.median(np.abs(np.diff(np.sort(d)))) if len(d) > 1 else np.nan
    return len(i), spacing, (np.median(prom) if prom else 0.0)


def main():
    log = get_logger("optfix_buffer_rate")
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    net, proto = nets()[1], proto_for(2)
    res = {}
    for seed in SEEDS:
        theta = draw_teacher(2, seed=seed, spread=0.5).effective
        for rate in RATES:
            th = {k: torch.tensor(float(v), dtype=torch.float64) for k, v in theta.items()}
            with torch.no_grad():
                e = ds.run(th, net, proto, noise_scale=0.0, buffer_rate=rate)
            y = ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]
            mus, L = landscape(theta, net, proto, y, rate)
            n, sp, pm = minima_stats(mus, L)
            res.setdefault(rate, []).append((n, sp, pm))
            log.info("seed %d rate %2d: minima %3d  spacing %.3f ms delay  "
                     "median prominence %.2e", seed, rate, n, sp, pm)
    log.info("=" * 70)
    med = {r: tuple(np.nanmedian([v[k] for v in res[r]]) for k in range(3)) for r in RATES}
    for r in RATES:
        log.info("rate %2d: minima %5.0f  spacing %.3f ms  prominence %.2e",
                 r, *med[r])
    sp1 = med[1][1]
    ok1 = all(abs(med[r][1] - sp1 / r) <= 0.3 * (sp1 / r) for r in (2, 5))
    ok1 = ok1 and med[5][0] > med[1][0]
    ok2 = med[10][2] <= med[1][2] / 10
    log.info("P-BUF1 (spacing scales 1/rate): %s   [spacing: %.3f -> %.3f (pred %.3f) -> "
             "%.3f (pred %.3f)]", "PASS" if ok1 else "FAIL",
             sp1, med[2][1], sp1 / 2, med[5][1], sp1 / 5)
    log.info("P-BUF2 (rate 10 prominence >=10x down): %s   [%.2e -> %.2e]",
             "PASS" if ok2 else "FAIL", med[1][2], med[10][2])
    log.info("VERDICT: %s", "MECHANISM CONFIRMED" if ok1 else "MECHANISM REFUTED")
    np.savez_compressed(OUT / "buffer_rate.npz",
                        **{f"rate{r}": np.array(res[r]) for r in RATES})
    log.info("saved %s", OUT / "buffer_rate.npz")


if __name__ == "__main__":
    main()
