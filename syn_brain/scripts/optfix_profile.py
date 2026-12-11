"""Optimiser fix, step 1a: profile the training loss along g at two nodes.

Plan: syn_brain/docs/toolset_roadmap.txt, step 1a. Follows node1v2 E3/E3c
(results/node1v2/e3_recovery.npz, e3c_iters.npz): same 6 teachers (draw_teacher(2, seed=t,
spread=0.5)), same 2-node anatomy, protocol, window, lr, 300 iterations, noise-free matched
teacher -- deliberately identical so the only thing that changes is that g is HELD.

WHAT IT DOES
  For each subject, hold g fixed at GRID x true g, plus at the g where E3c stalled, and fit
  the other 8 parameters (a b c1-c4 mu k). Two starts for those 8 per grid point:
    "nominal" -- all at nominal values, exactly as E3 did   (what the real search reaches)
    "truth"   -- at the teacher's true values               (the best reachable near truth)
  The profile loss at each g is the lower of the two.

INTERPRETATION RULES (fixed before the real run; revised after a 2-iteration smoke test
showed the first version was vacuous -- see below)
  Noise-free + matched means P(1.0x) = 0 exactly (the truth start sits on the teacher), so
  "the minimum is at the true g" holds BY CONSTRUCTION and cannot test anything. Loss
  differences are therefore judged against realistic noise: a likelihood-ratio test at the
  E2/CRB noise level (sigma = REAL_BASELINE_STD_UV per sample) detects a loss difference when
      delta P > THR = 3.84 * sigma^2 / (N * ms(y)),     N = conditions x channels x samples,
  ms(y) = the target's mean square, i.e. the loss normaliser (3.84 = chi^2_1 at 95%).
  Let P(g) = profile loss (min over the two starts), stall = the E3c stall point. Per subject:
    C  CLAIM WRONG  P(0.85x) < THR or P(1.15x) < THR: at realistic noise the data cannot tell
       g from a value 15% away, so the 46% errors are partly an information limit, contrary
       to the CRB (0.75%) -> step 1 changes course.
    A  SEPARATE VALLEY  a local minimum of P at or next to the stall point, with both grid
       neighbours >= 1.5x higher (1.5x tolerance because each P is itself an imperfect fit).
       -> trapped in a second basin: multi-start / global search (steps 1b, 1c).
    B  NO BARRIER ALONG g  from the stall point to 1.0x, P never rises by more than 1.5x
       step to step.
       -> the stall is not a minimum in g; g is trapped through its trade-off with the other
          8 parameters: conditioning / staged fitting (step 1d).
    A* a barrier on the path to the truth but not at the stall point: reported, not counted.
  Majority verdict (>= 4 of 6) decides the next sub-step; a split is reported as a split.
  Secondary: if the NOMINAL start at 1.0x ends above THR, the other 8 parameters are trapped
  even with g known exactly, i.e. the problem is not specific to g.

SANITY CHECK (blocks the run): truth start at 1.0x must have initial loss < 1e-10 (the student
reproduces the teacher exactly); also the regenerated truths must equal E3's saved truth_z.

    cd neurofe && PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.optfix_profile
Writes syn_brain/results/optfix/profile_g.npz
"""
from __future__ import annotations

import subprocess
import time

import numpy as np
import torch

from syn_brain.core.paths import RESULTS_DIR, get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.fitting import fit
from syn_brain.scripts.node1v2_study import (OUT as N1V2, AMPS, PULSE, T, WARM, WINDOW,
                                             NAMES9, SIGMA, nets, proto_for)

OUT = RESULTS_DIR / "optfix"
GRID = (0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.4, 2.0)   # multiples of the true g
N_T = 6
ITERS, LR = 300, 0.03                                # as E3
NAMES8 = tuple(n for n in NAMES9 if n != "g")
STARTS = ("nominal", "truth")


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = get_logger("optfix_profile")
    _, net2 = nets()
    p1 = proto_for(2)
    S = len(AMPS)
    truths = [draw_teacher(2, seed=t, spread=0.5).effective for t in range(N_T)]

    # ---- sanity: same teachers as E3, and where E3c stalled
    e3 = np.load(N1V2 / "e3_recovery.npz")
    e3c = np.load(N1V2 / "e3c_iters.npz")
    gi9 = list(NAMES9).index("g")
    tz9 = np.stack([[np.log(tr[n] / ds.NOMINAL_EFF[n]) for n in NAMES9] for tr in truths])
    assert np.allclose(tz9, e3["n2_truth_z"]), "teachers differ from E3"
    g_true = np.array([float(tr["g"]) for tr in truths])
    stall_mult = 1.0 + e3c["err"][:, gi9]                  # g_stall / g_true per subject
    loss_e3c = e3c["loss"]

    # per subject: GRID points + its own stall point -> (N_T, G) multipliers
    mults = np.array([sorted(set(GRID) | {round(float(m), 4)}) for m in stall_mult])
    G = mults.shape[1]
    assert all(len(set(r)) == G for r in mults)

    # targets, one per subject (S amplitudes each)
    pb_t = ds.Protocol(ki=np.tile(p1.ki, (N_T, 1)), amp=np.tile(p1.amp, N_T),
                       pulse=PULSE, T=T, warmup_ms=WARM)
    thb = {k: torch.tensor(np.repeat([float(tr[k]) for tr in truths], S), dtype=torch.float64)
           for k in ds.PARAM_NAMES}
    with torch.no_grad():
        tgt_sub = ds.run(thb, net2, pb_t, noise_scale=0.0)[:, 0].numpy()   # (N_T*S, C, T)
    tz8 = np.stack([[np.log(tr[n] / ds.NOMINAL_EFF[n]) for n in NAMES8] for tr in truths])

    # ---- batch layout: fit index f = ((start * N_T) + subject) * G + grid
    subj, gidx, sidx = [], [], []
    for s in range(len(STARTS)):
        for t in range(N_T):
            for j in range(G):
                subj.append(t); gidx.append(j); sidx.append(s)
    subj, gidx, sidx = map(np.array, (subj, gidx, sidx))
    F = len(subj)
    g_fixed = g_true[subj] * mults[subj, gidx]
    base = dict(ds.NOMINAL_EFF)
    base["g"] = torch.tensor(g_fixed, dtype=torch.float64)     # per-fit held g
    z0 = np.where(sidx[:, None] == STARTS.index("truth"), tz8[subj], 0.0)
    target = np.concatenate([tgt_sub[t * S:(t + 1) * S] for t in subj])
    proto = ds.Protocol(ki=np.tile(p1.ki, (F, 1)), amp=np.tile(p1.amp, F),
                        pulse=PULSE, T=T, warmup_ms=WARM)
    log.info("1a profile: %d fits (%d subjects x %d g-points x %d starts), %d rows, %d iters",
             F, N_T, G, len(STARTS), F * S, ITERS)

    # ---- sanity (blocks): truth start at 1.0x reproduces the teacher, loss ~ 0
    sel = np.where((sidx == 1) & (mults[subj, gidx] == 1.0))[0]
    b_s = dict(ds.NOMINAL_EFF); b_s["g"] = torch.tensor(g_fixed[sel], dtype=torch.float64)
    pr_s = ds.Protocol(ki=np.tile(p1.ki, (len(sel), 1)), amp=np.tile(p1.amp, len(sel)),
                       pulse=PULSE, T=T, warmup_ms=WARM)
    tgt_s = np.concatenate([tgt_sub[t * S:(t + 1) * S] for t in subj[sel]])
    r0 = fit(tgt_s, net2, pr_s, NAMES8, z0=z0[sel], base=b_s, iters=1, lr=LR, window=WINDOW,
             n_fits=len(sel))
    l0 = np.asarray(r0["loss"][0])
    log.info("sanity: initial loss of truth start at 1.0x per subject: %s",
             " ".join(f"{v:.1e}" for v in l0))
    assert np.all(l0 < 1e-10), f"sanity FAILED: truth start does not reproduce teacher {l0}"

    # ---- the run
    t0 = time.time()
    r = fit(target, net2, proto, NAMES8, z0=z0, base=base, iters=ITERS, lr=LR,
            window=WINDOW, log=log, log_every=25, n_fits=F)
    secs = time.time() - t0
    loss_final = np.asarray(r["loss"][-1])                       # (F,)
    loss_min = np.asarray(r["loss"]).min(0)                      # best along trajectory
    z_final = r["z"][-1]                                         # (F, 8)

    L = np.full((len(STARTS), N_T, G), np.nan)
    Z = np.full((len(STARTS), N_T, G, len(NAMES8)), np.nan)
    for f in range(F):
        L[sidx[f], subj[f], gidx[f]] = loss_final[f]
        Z[sidx[f], subj[f], gidx[f]] = z_final[f]
    P = L.min(0)                                                 # profile (N_T, G)

    # ---- verdicts by the fixed rules
    y = ds.baseline_correct(torch.tensor(tgt_sub))[..., WINDOW[0]:WINDOW[1]].numpy()
    n_obs = S * y.shape[1] * y.shape[2]
    ms = np.array([np.mean(y[t * S:(t + 1) * S] ** 2) for t in range(N_T)])
    thr = 3.84 * SIGMA ** 2 / (n_obs * ms)
    TOL = 1.5
    verdicts = []
    for t in range(N_T):
        m, p = mults[t], P[t]
        jt = int(np.where(m == 1.0)[0][0])
        js = int(np.where(np.isclose(m, stall_mult[t], atol=1e-4))[0][0])
        j85, j115 = int(np.where(m == 0.85)[0][0]), int(np.where(m == 1.15)[0][0])
        if p[j85] < thr[t] or p[j115] < thr[t]:
            v = "C"
        else:
            near = [k for k in (js - 1, js, js + 1) if 0 < k < G - 1 and k != jt]
            local = any(p[k - 1] >= TOL * p[k] and p[k + 1] >= TOL * p[k] for k in near)
            step = 1 if jt > js else -1
            path = p[js:jt + step:step]                      # stall -> truth
            mono = np.all(path[1:] <= TOL * path[:-1])
            v = "A" if local else ("B" if mono else "A*")
        verdicts.append(v)
        log.info("t%d g_true %.0f stall %.2fx (E3c loss %.1e) THR %.1e | P: %s | verdict %s | "
                 "nominal start at 1.0x ends at %.1e (%s THR)", t, g_true[t], stall_mult[t],
                 loss_e3c[t], thr[t], " ".join(f"{mm:.2f}x={pp:.1e}" for mm, pp in zip(m, p)),
                 v, L[0, t, jt], ">" if L[0, t, jt] > thr[t] else "<=")
    counts = {k: verdicts.count(k) for k in "ABC"}
    major = [k for k, c in counts.items() if c >= 4]
    log.info("verdicts %s -> %s", counts, major[0] if major else "SPLIT")
    log.info("run time %.0f s", secs)

    np.savez_compressed(
        OUT / "profile_g.npz", mults=mults, g_true=g_true, stall_mult=stall_mult,
        loss_e3c=loss_e3c, L=L, L_min_traj=np.array([[[loss_min[f] for f in range(F)
                                                      if sidx[f] == s and subj[f] == t]
                                                     for t in range(N_T)] for s in range(2)]),
        Z=Z, truth_z8=tz8, names8=np.array(NAMES8), starts=np.array(STARTS), P=P,
        verdicts=np.array(verdicts), thr=thr, sigma=SIGMA, loss_traj=np.asarray(r["loss"]), subj=subj, gidx=gidx,
        sidx=sidx, iters=ITERS, lr=LR, seconds=secs, git=git_hash())
    log.info("saved %s", OUT / "profile_g.npz")


if __name__ == "__main__":
    main()
