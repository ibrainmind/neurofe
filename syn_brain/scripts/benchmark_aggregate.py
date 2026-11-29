"""Aggregate the generalization benchmark: loss mode x selection rule.

scripts/benchmark_loss.py deliberately applies NO selection rule and saves every restart's
per-teacher metrics, so the selection axis (B in docs/generalization_benchmark.txt) is settled
here at zero extra compute.

Three selection rules, reported separately because they answer different questions:
  train_loss  pick the restart with the lowest final TRAINING loss. What you can actually do
              with real data, and what the study has used so far.
  oracle      pick the restart with the lowest HELD-OUT error. NOT ACHIEVABLE -- it peeks at
              the answer. Reported only as the ceiling that better selection could approach.
  mean        average the restarts' errors. A crude stand-in for ensemble prediction
              averaging (true averaging would average the PREDICTIONS, which needs the
              per-condition traces, not just the summary errors -- see the caveat printed).

Medians are always shown with the per-teacher spread: every gate in this study so far has had
medians pass while a third of the subjects failed.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.benchmark_aggregate
"""

from __future__ import annotations

import json

import numpy as np

from syn_brain.core.paths import RESULTS_DIR

METRICS = ["train", "train_early", "train_late",
           "heldout_site", "heldout_site_early", "heldout_site_late",
           "heldout_amp500", "heldout_amp1000", "heldout_amp2000"]
FLOOR = 0.70        # % -- analytic best-possible late-window error (benchmark doc, section 0)


def load(mode):
    """-> {teacher: {metric: [one value per restart]}} plus the training losses."""
    cells = sorted((RESULTS_DIR / "benchmark").glob(f"bench_{mode}_i*.json"))
    if not cells:
        return None, []
    per, loss = {}, {}
    for c in cells:
        for row in json.load(open(c))["per_teacher"]:
            t = row["teacher"]
            per.setdefault(t, {m: [] for m in METRICS})
            loss.setdefault(t, [])
            for m in METRICS:
                per[t][m].append(row[m])
            loss[t].append(row["final_loss"])
    return (per, loss), [c.name for c in cells]


def select(per, loss, rule):
    """-> {metric: array over teachers}"""
    out = {m: [] for m in METRICS}
    for t in sorted(per):
        if rule == "mean":
            for m in METRICS:
                out[m].append(float(np.mean(per[t][m])))
            continue
        i = (int(np.argmin(loss[t])) if rule == "train_loss"
             else int(np.argmin(per[t]["heldout_site"])))
        for m in METRICS:
            out[m].append(per[t][m][i])
    return {m: np.array(v) for m, v in out.items()}


def fmt(a):
    return f"{100*np.median(a):6.2f}%  [{100*a.min():5.2f}-{100*a.max():6.2f}]"


def main():
    data = {}
    for mode in ("mse", "per_window"):
        d, files = load(mode)
        if d is None:
            print(f"!! no cells for {mode}")
            continue
        data[mode] = d
        print(f"{mode}: {len(files)} restarts x {len(d[0])} teachers  ({', '.join(files)})")
    if len(data) < 2:
        print("\n(only one loss mode present -- comparison deferred)")

    for rule in ("train_loss", "oracle", "mean"):
        tag = {"train_loss": "selected by lowest TRAINING loss (achievable)",
               "oracle": "selected by lowest HELD-OUT error (ORACLE -- not achievable)",
               "mean": "mean over restarts (proxy for ensemble averaging)"}[rule]
        print(f"\n=== {tag} ===")
        print(f"{'metric':<20}" + "".join(f"{m:>26}" for m in data) + "      ratio")
        sel = {m: select(*data[m], rule) for m in data}
        for met in METRICS:
            row = f"{met:<20}" + "".join(f"{fmt(sel[m][met]):>26}" for m in sel)
            if len(sel) == 2:
                a, b = (np.median(sel[m][met]) for m in ("mse", "per_window"))
                row += f"   {b/a:5.2f}x"
            print(row)
        if "per_window" in sel:
            lw = np.median(sel["per_window"]["heldout_site_late"]) * 100
            print(f"  late held-out vs analytic floor {FLOOR}% : {lw/FLOOR:.0f}x the floor")

    print("\nmedian [min-max] across teachers. 'ratio' = per_window / mse on the medians;"
          "\n<1 means per_window is better. The oracle row is an upper bound on what a better"
          "\nselection rule could buy, not a result. 'mean' averages ERRORS, not predictions,"
          "\nso it understates true ensemble averaging -- treat it as a lower bound on that.")


if __name__ == "__main__":
    main()
