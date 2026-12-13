"""Reviewer: run the pointwise V' check on a selected subset of grid certificates (all with m_M < 0.05,
plus every 12th of the rest). usage: rr_vdot_grid.py worker nworkers"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import json, sys, time
import numpy as np
sys.path.insert(0, "syn_brain/paper/cdc_margins/steps/S3/review_scratch")
import vdot_check as vc
from syn_brain.paper.cdc_margins.code import certificate as ce, margins as mg
w, nw = int(sys.argv[1]), int(sys.argv[2])
g = json.load(open(vc.R+"s3_grid.json"))
items = [(pt, e) for pt in g["points"] for e in pt["equilibria"] if e.get("stable_eig") and e["region"]["popov_x"]["ok"]]
sel = [it for k, it in enumerate(items) if it[1]["m_M"] < 0.05 or k % 12 == 0]
sel = sel[w::nw]
out = []; t0 = time.time()
for pt, e in sel:
    t = mg.theta_for(pt["m"]); x = mg.equilibria(t, pt["p"])[e["eq_index"]]; pl = ce.Plant(t, pt["p"], x)
    C = vc.Cert(pt["m"], pt["p"], x, e["region"]["popov_x"]["cert"], pl.cch, pl.sig)
    o = vc.check(C, n=120, nopt=2, seed=pt["i"]*100+pt["j"]); o.update(m=pt["m"], p=pt["p"], eq=e["eq_index"], m_M=e["m_M"])
    out.append(o)
    if o["n_pos"] or not o["rate_ok"] or not o["inbox"]: print("FLAG", o, flush=True)
json.dump(out, open(f"syn_brain/paper/cdc_margins/steps/S3/review_scratch/rr_vdot_grid_{w}.json", "w"), indent=1)
print("worker", w, "n", len(out), "time", time.time()-t0, flush=True)
