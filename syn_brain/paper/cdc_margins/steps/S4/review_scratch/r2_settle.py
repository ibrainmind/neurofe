"""Reviewer scratch (session 2): settle-transient leakage. (1) output in the window with NO pulse (pure residual of
the transient from the zero initial state), rms in uV, for study points and ringing teachers; (2) CRB of m_F, m_M,
c's at the three study points, RICH and SP1000, settle 1500 ms (worker) vs 8000 ms."""
import json, numpy as np, dataclasses, torch
from syn_brain.core import node
from syn_brain.paper.cdc_margins.code import margins as mg
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
gain = s4._gain()
d = np.load(s4.PARTS / "teachers.npz")
null = node.Stim("NULL", ((node.ONSET, 10, 0.0),))
def run(rows, stims, settle):
    rows = np.atleast_2d(rows); N, S = rows.shape[0], len(stims)
    with torch.no_grad():
        y = node.simulate_rows(s4.th_dict(rows), np.repeat(np.arange(N), S), stims * N, settle_ms=settle, gain=gain)
    return y.numpy().reshape(N, S, -1)
out = {"null_rms_uV": {}, "crb": {}}
pts = {n: np.array([mg.theta_for(m)[k] for k in s4.ALL]) for n, (m, p) in mg.STUDY_POINTS.items()}
for n, (m, p) in mg.STUDY_POINTS.items():
    st = [dataclasses.replace(null, tonic=p)]
    for settle in (1500, 8000):
        y = run(pts[n], st, settle)[0, 0]
        out["null_rms_uV"][f"{n}_settle{settle}"] = float(np.sqrt(np.mean(y ** 2)))
st = [dataclasses.replace(null, tonic=150.0)]
for settle in (1500, 8000):
    y = run(d["teachers"], st, settle)[:, 0]
    out["null_rms_uV"][f"teachers_settle{settle}"] = np.round(np.sqrt(np.mean(y ** 2, -1)), 3).tolist()
print(json.dumps(out["null_rms_uV"]), flush=True)
def jac(row, stims, settle, h=1e-4):
    th = [row[None]]
    for i in range(7):
        for s in (1, -1):
            t = row[None].copy(); t[0, i] *= np.exp(s * h); th.append(t)
    y = run(np.concatenate(th), stims, settle).reshape(15, -1)
    return np.stack([(y[1 + 2 * i] - y[2 + 2 * i]) / (2 * h) for i in range(7)], -1)
for n, (m, p) in mg.STUDY_POINTS.items():
    v = float(s4.settled_v(pts[n], p)[0])
    base, G = s4.margin_grad(pts[n], p, v)
    for prot in ("SP1000", "RICH"):
        for settle in (1500, 8000):
            J = jac(pts[n], s4.stims_for(prot, p), settle)
            cov = np.linalg.pinv(J.T @ J / s4.SIGMA ** 2, rcond=1e-15)
            r = {"m_F": 100 * np.sqrt(G[0] @ cov @ G[0]) / base["m_F"], "m_M": 100 * np.sqrt(G[1] @ cov @ G[1]) / base["m_M"]}
            for lab, co in {"c1": {"c1": 1}, "c4": {"c4": 1}, "c1*c2": {"c1": 1, "c2": 1}, "c3*c4": {"c3": 1, "c4": 1}}.items():
                r[lab] = 100 * s4.lin_se(cov, co)
            out["crb"][f"{n}_{prot}_settle{settle}"] = {k: round(float(x), 2) for k, x in r.items()}
            print(n, prot, settle, out["crb"][f"{n}_{prot}_settle{settle}"], flush=True)
json.dump(out, open(s4.ROOT / "steps/S4/review_scratch/r2_settle.json", "w"), indent=1)
