"""Reviewer check D: independent simulation (explainer _rhs, solve_ivp DOP853 rtol 1e-9) from own samples on the
boundary of Omega (vdot_check.to_boundary, own V), horizon T = min(60, max(3, 12/lead_rate)) s.
Flags: leaves box, V increases (> 1e-7 V0), not converged at T (V(T)/V0 > 1e-3). usage: rr_sim.py worker nworkers"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import json, sys, time
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, "syn_brain/paper/cdc_margins/steps/S3/review_scratch")
import vdot_check as vc
from syn_brain.scripts import jr_parameters_explainer as ex
from syn_brain.paper.cdc_margins.code import certificate as ce, margins as mg
w, nw = int(sys.argv[1]), int(sys.argv[2])
g = json.load(open(vc.R+"s3_grid.json"))
items = [(pt, e) for pt in g["points"] for e in pt["equilibria"] if e.get("stable_eig") and e["region"]["popov_x"]["ok"]]
order = np.argsort([e["m_M"] for _, e in items])
rng = np.random.default_rng(123)
pick = list(order[:24]) + list(rng.choice(order[24:], 24, replace=False))
pick = pick[w::nw]
out = []; t0 = time.time()
for k in pick:
    pt, e = items[k]
    t = mg.theta_for(pt["m"]); x = mg.equilibria(t, pt["p"])[e["eq_index"]]; pl = ce.Plant(t, pt["p"], x)
    C = vc.Cert(pt["m"], pt["p"], x, e["region"]["popov_x"]["cert"], pl.cch, pl.sig)
    tex = ex.ei_params(pt["m"])
    w_, U_ = np.linalg.eigh(C.P); Pmh = U_ @ np.diag(w_**-0.5) @ U_.T
    D0 = vc.to_boundary(C, Pmh @ np.random.default_rng(k).standard_normal((6, 8))) * (1 - 1e-9)
    T = float(min(60.0, max(3.0, 12.0 / e["lead_rate"])))
    for j in range(D0.shape[1]):
        sol = solve_ivp(lambda tt, z: ex._rhs(z, tex, pt["p"]), (0, T), x + D0[:, j], method="DOP853", rtol=1e-9, atol=1e-12,
                        t_eval=np.linspace(0, T, 2001))
        D = sol.y - x[:, None]
        V = C.V(D); q = C.Cq @ D
        left = bool(np.abs(q[0]).max() > C.box[0]*(1+1e-6) or np.abs(q[1]).max() > C.box[1]*(1+1e-6))
        incr = bool((np.diff(V) > 1e-7*V[0]).any())
        conv = bool(V[-1]/V[0] < 1e-3)
        o = dict(m=pt["m"], p=pt["p"], eq=e["eq_index"], m_M=e["m_M"], T=T, left=left, V_incr=incr, conv=conv,
                 VT=float(V[-1]/V[0]), ok=sol.success)
        out.append(o)
        if left or incr or not conv or not sol.success: print("FLAG", o, flush=True)
json.dump(out, open(f"syn_brain/paper/cdc_margins/steps/S3/review_scratch/rr_sim_{w}.json", "w"), indent=1)
print("worker", w, "n", len(out), "time", time.time()-t0, flush=True)
