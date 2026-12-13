"""Reviewer scratch: (1) SE(m_F) at the MAP with h = 1e-3 (worker) vs 1e-4 vs 1e-5 for all 32 teachers, coverage
under each; (2) teacher 26: output along the c3 direction on a fine grid (discontinuity?), settle residual."""
import json, numpy as np, torch
from syn_brain.core import node
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
torch.set_flush_denormal(False)
tj = json.load(open(s4.RES / "s4_teachers.json"))
gain = s4._gain(); st = s4.stims_for("RICH", s4.P_POINT)
rows, tids = [], []
for G in range(4):
    p = json.load(open(s4.PARTS / f"post_{G}.json")); rows += p["map"]; tids += p["tidx"]
rows = np.array(rows)
v = s4.settled_v(rows, s4.P_POINT)
Gs = [s4.margin_grad(rows[j], s4.P_POINT, v[j]) for j in range(len(rows))]
res = {}
for h in (1e-3, 1e-4, 1e-5):
    J, _ = s4.jac_y(rows, st, gain, h)
    se = []
    for j in range(len(rows)):
        F = J[j].T @ J[j] / s4.SIGMA ** 2
        c = np.linalg.pinv(F, rcond=1e-15); g = Gs[j][1][0]
        se.append(float(np.sqrt(g @ c @ g)))
    res[h] = np.array(se)
for j, t in enumerate(tids):
    err = Gs[j][0]["m_F"] - tj["truth"][t]["m_F"]
    print(t, "SE h1e-3/1e-4/1e-5", np.round([res[h][j] for h in res], 4).tolist(), "z(1e-5)", round(err / res[1e-5][j], 2))
for h in res:
    z = np.array([(Gs[j][0]["m_F"] - tj["truth"][t]["m_F"]) / res[h][j] for j, t in enumerate(tids)])
    print("h", h, "coverage", int(np.sum(np.abs(z) <= s4.Z90)), "z sd", round(z.std(ddof=1), 3))
# teacher 26 fine scan
j = tids.index(26); r0 = rows[j]
ss = np.linspace(-2e-3, 2e-3, 41)
R = np.repeat(r0[None], len(ss), 0); R[:, 4] *= np.exp(ss)
y = s4.run_student(R, st, gain).reshape(len(ss), -1)
d = np.abs(np.diff(y, axis=0)).max(1)
print("teacher 26 c3 scan: max |dy| between neighbours (uV)", np.round(d, 4).tolist())
_, x = __import__("syn_brain.paper.cdc_margins.code.sim", fromlist=["x"]).simulate_rows_h(s4.th_dict(r0), [0], [st[0]], hidden=10, T=node.T_WIN)
print("teacher 26 settled state", x[:, 0].tolist())
