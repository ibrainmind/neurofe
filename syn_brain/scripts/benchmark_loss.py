"""Generalization benchmark, round 1: does the LOSS FUNCTION explain the hold-out failure?

docs/generalization_benchmark.txt section 0: on this protocol the early window takes 92.9% of
a plain MSE's squared-error budget while the LATE window carries nearly all the loop-gain
information (late-only CRB c1 7.4% vs early-only 43%). Propagating the CRB says the best
possible late-window prediction is 0.70% when fitting the whole window, against 5-30% observed.
So the loss weighting is the prime suspect, and this races it directly.

One invocation = one (loss_mode, restart) cell: all teachers fitted TOGETHER in one batched
pass (core/fitting.fit(n_fits=...)), which is ~5.6x the throughput of one process per teacher.

Every restart's metrics are written out per teacher, and NO selection rule is applied here --
lowest-training-loss, lowest-validation-loss and ensemble-average can all be computed later
from the same runs, so axis B of the benchmark costs no extra compute.

Metrics are reported for every hold-out this design supports, not just the primary one:
  train          the conditions fitted
  heldout_site   the 4 sites never stimulated during fitting        (H3)
  *_early/_late  the same, split at `split` (H1 -- the temporal question)
  per-amplitude  held-out-site error by amplitude                   (H2-flavoured; not a true
                 intensity hold-out, since every amplitude was seen at the TRAINED sites)

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.benchmark_loss \\
        --loss-mode per_window --init-seed 10
Outputs: results/benchmark/<tag>_<loss_mode>_i<seed>.json
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from syn_brain.core.paths import RESULTS_DIR, get_logger, save_json
from syn_brain.core.anatomy import load_anatomy, pick_sites, site_weights
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.fitting import fit

NAMES = tuple(n for n in ds.PARAM_NAMES if n != "std_in")
AMPS = (500.0, 1000.0, 2000.0)
N_SITES, TRAIN_SITES, SPLIT, WINDOW = 8, 4, 170, (100, 400)


def rel_rmse(sim, ref, a, b):
    """Relative RMSE over samples [a, b) of the baseline-corrected response."""
    s = ds.baseline_correct(sim)[..., a:b]
    r = ds.baseline_correct(ref)[..., a:b]
    return float((((s - r) ** 2).mean() / (r ** 2).mean()) ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss-mode", default="mse", choices=["mse", "per_window"])
    ap.add_argument("--init-seed", type=int, default=-1, help="-1 = start at nominal")
    ap.add_argument("--n-teachers", type=int, default=8)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--spread", type=float, default=0.5)
    ap.add_argument("--coupling-mode", default="laplacian")
    ap.add_argument("--tag", default="bench")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run = f"{args.tag}_{args.loss_mode}_i{args.init_seed}"
    log = get_logger(f"benchmark_{run}")

    anat = load_anatomy(10)
    net = ds.Net.from_anatomy(anat)
    sites = pick_sites(anat, N_SITES, seed=0)
    ki_all = np.stack([site_weights(anat, int(s))[:, 0] for s in sites])
    T = args.n_teachers

    # full design: every (site, amp), site-major. Training = first TRAIN_SITES sites.
    ki_full = np.repeat(ki_all, len(AMPS), axis=0)
    amp_full = np.tile(np.array(AMPS), N_SITES)
    train_rows = [s * len(AMPS) + j for s in range(TRAIN_SITES) for j in range(len(AMPS))]
    held_rows = [r for r in range(N_SITES * len(AMPS)) if r not in train_rows]

    truths = [draw_teacher(anat.n_nodes, seed=t, spread=args.spread).effective for t in range(T)]
    # teacher responses on the FULL design, one batched pass
    full_b = ds.Protocol(ki=np.tile(ki_full, (T, 1)), amp=np.tile(amp_full, T))
    th_b = {n: torch.tensor(np.repeat([float(tr[n]) for tr in truths], len(amp_full)),
                            dtype=torch.float64) for n in ds.PARAM_NAMES}
    with torch.no_grad():
        teach = ds.run(th_b, net, full_b, noise_scale=0.0,
                       coupling_mode=args.coupling_mode)[:, 0]
    teach = teach.reshape(T, len(amp_full), *teach.shape[1:])          # (T, 24, C, Tt)

    # training slice, teacher-major
    train_b = ds.Protocol(ki=np.tile(ki_full[train_rows], (T, 1)),
                          amp=np.tile(amp_full[train_rows], T))
    target = teach[:, train_rows].reshape(-1, *teach.shape[2:]).numpy()

    z0 = (np.zeros((T, len(NAMES))) if args.init_seed < 0 else
          np.random.default_rng(args.init_seed).uniform(np.log(0.5), np.log(1.5), (T, len(NAMES))))
    log.info("%d teachers | loss=%s | init=%s | train %d cond, held-out %d cond",
             T, args.loss_mode, args.init_seed, len(train_rows), len(held_rows))

    res = fit(target, net, train_b, NAMES, z0=z0, iters=args.iters, lr=args.lr,
              coupling_mode=args.coupling_mode, loss_mode=args.loss_mode, split=SPLIT,
              window=WINDOW, log=log, log_every=25, n_fits=T)

    # predict the FULL design with the fitted parameters
    zf = res["z"][-1]                                                   # (T, len(NAMES))
    zs = np.zeros((T, len(ds.PARAM_NAMES)))
    for i, n in enumerate(NAMES):
        zs[:, ds.PARAM_NAMES.index(n)] = zf[:, i]
    th_s = {n: torch.tensor(np.repeat(
        ds.NOMINAL_EFF[n] * np.exp(zs[:, ds.PARAM_NAMES.index(n)]), len(amp_full)),
        dtype=torch.float64) for n in ds.PARAM_NAMES}
    with torch.no_grad():
        pred = ds.run(th_s, net, full_b, noise_scale=0.0,
                      coupling_mode=args.coupling_mode)[:, 0]
    pred = pred.reshape(T, len(amp_full), *pred.shape[1:])

    out = []
    for t in range(T):
        m = {"teacher": t, "final_loss": float(np.asarray(res["loss"][-1]).reshape(-1)[t])}
        for lab, rows in (("train", train_rows), ("heldout_site", held_rows)):
            for wlab, (a, b) in (("", WINDOW), ("_early", (WINDOW[0], SPLIT)),
                                 ("_late", (SPLIT, WINDOW[1]))):
                m[lab + wlab] = rel_rmse(pred[t, rows], teach[t, rows], a, b)
        for j, amp in enumerate(AMPS):          # held-out sites, broken down by amplitude
            rows = [r for r in held_rows if r % len(AMPS) == j]
            m[f"heldout_amp{int(amp)}"] = rel_rmse(pred[t, rows], teach[t, rows], *WINDOW)
        m["fitted"] = {n: float(ds.NOMINAL_EFF[n] * np.exp(zf[t, i])) for i, n in enumerate(NAMES)}
        m["truth"] = {n: float(truths[t][n]) for n in NAMES}
        out.append(m)
        log.info("t%d loss %.3e | train %.4f (late %.4f) | held-out site %.4f (late %.4f)",
                 t, m["final_loss"], m["train"], m["train_late"],
                 m["heldout_site"], m["heldout_site_late"])

    d = RESULTS_DIR / "benchmark"
    d.mkdir(parents=True, exist_ok=True)
    save_json({"run": run, "args": vars(args), "split": SPLIT, "window": WINDOW,
               "train_rows": train_rows, "heldout_rows": held_rows,
               "per_teacher": out, "seconds": res["seconds"]}, d / f"{run}.json")
    log.info("saved %s", d / f"{run}.json")


if __name__ == "__main__":
    main()
