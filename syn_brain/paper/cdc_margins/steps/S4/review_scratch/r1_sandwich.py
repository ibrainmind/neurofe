"""Reviewer scratch: (1) recompute coverage from s4_posterior.json; (2) the baseline-corrected noise is not iid:
noise' = C n with C = I - 1 w^T (w = pre-window mean). Compare naive Laplace SE (J^T J / s^2)^-1 with
(a) the correct-likelihood Fisher J^T (C C^T)^+ J  and (b) the OLS sandwich, per teacher at the MAP."""
import json, sys, numpy as np
from syn_brain.core import node
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
R = s4.RES
post = json.load(open(R / "s4_posterior.json"))["rows"]
tj = json.load(open(R / "s4_teachers.json"))
cov = [r["map"]["m_F"]["covered"] for r in post]
print("recomputed m_F coverage", sum(cov), len(cov), "missed", [r["teacher"] for r in post if not r["map"]["m_F"]["covered"]])
print("z m_F", np.round([r["map"]["m_F"]["z"] for r in post], 2).tolist())
gain = s4._gain()
st = s4.stims_for("RICH", s4.P_POINT)
Tn, PRE = node.T_WIN, node.PRE
w = np.zeros(Tn); w[:PRE] = 1.0 / PRE
C = np.eye(Tn) - np.outer(np.ones(Tn), w)
Sig1 = C @ C.T                       # per-stim noise covariance / sigma^2
Sig1p = np.linalg.pinv(Sig1, rcond=1e-10)
S = len(st)
def blockify(M):
    return np.kron(np.eye(S), M)
SigP, Sig = blockify(Sig1p), blockify(Sig1)
out = []
for G in range(4):
    p = json.load(open(s4.PARTS / f"post_{G}.json"))
    rows = np.array(p["map"])
    v = s4.settled_v(rows, s4.P_POINT)
    J, _ = s4.jac_y(rows, st, gain, 1e-3)
    for j, t in enumerate(p["tidx"]):
        Jt = J[j]
        F0 = Jt.T @ Jt / s4.SIGMA**2
        Fc = Jt.T @ SigP @ Jt / s4.SIGMA**2
        A = np.linalg.pinv(F0, rcond=1e-15)
        Sand = A @ (Jt.T @ Sig @ Jt / s4.SIGMA**2) @ A
        base, Gm = s4.margin_grad(rows[j], s4.P_POINT, v[j])
        g = Gm[0]
        se0 = np.sqrt(g @ A @ g); sec = np.sqrt(g @ np.linalg.pinv(Fc, rcond=1e-15) @ g); ses = np.sqrt(g @ Sand @ g)
        tr = tj["truth"][t]["m_F"]
        out.append(dict(t=t, est=base["m_F"], truth=tr, se_naive=se0, se_correct_lik=sec, se_sandwich=ses,
                        z_naive=(base["m_F"]-tr)/se0, z_sand=(base["m_F"]-tr)/ses))
        print(t, round(base["m_F"],4), round(tr,4), "se", round(se0,4), round(sec,4), round(ses,4), "z", round(out[-1]["z_naive"],2), round(out[-1]["z_sand"],2), flush=True)
zs = np.array([o["z_sand"] for o in out]); zn = np.array([o["z_naive"] for o in out])
print("coverage naive", np.sum(np.abs(zn) <= s4.Z90), "sandwich", np.sum(np.abs(zs) <= s4.Z90), "of", len(out))
print("z sd naive", zn.std(ddof=1), "sandwich", zs.std(ddof=1), "median se ratio sand/naive", np.median([o["se_sandwich"]/o["se_naive"] for o in out]))
json.dump(out, open(s4.ROOT / "steps/S4/review_scratch/r1_sandwich.json", "w"), indent=1)
