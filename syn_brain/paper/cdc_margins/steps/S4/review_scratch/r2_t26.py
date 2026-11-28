"""Reviewer scratch (session 2): is teacher 26's MAP / truth at a settled equilibrium? Settle-length check and
eigen-analysis at MAP and truth; plus all teachers' settle residual (velocity states after 1.5 s settle)."""
import json, numpy as np, dataclasses
from syn_brain.core import node
from syn_brain.paper.cdc_margins.code import sim as sm, margins as mg
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
tj = json.load(open(s4.RES / "s4_teachers.json"))
d = np.load(s4.PARTS / "teachers.npz")
maps = {}
for G in range(4):
    p = json.load(open(s4.PARTS / f"post_{G}.json"))
    for j, t in enumerate(p["tidx"]):
        maps[t] = np.array(p["map"][j])
st = [dataclasses.replace(node.STIMS["SP250"], tonic=150.0)]
def settle(rows, T, hidden=10, method="euler"):
    rows = np.atleast_2d(rows)
    _, x = sm.simulate_rows_h(s4.th_dict(rows), np.arange(len(rows)), st * len(rows), hidden=hidden, T=T, method=method)
    return x
print("PRE", node.PRE, "T_WIN", node.T_WIN)
for lab, rows in (("MAP", np.array([maps[t] for t in range(32)])), ("truth", d["teachers"])):
    x = settle(rows, node.PRE + 1)
    vel = np.abs(x[3:]).max(0)
    print(lab, "max |velocity state| after standard settle, per teacher:", np.round(vel, 4).tolist())
for t in (26, 15, 6, 0):
    for lab, r in (("MAP", maps[t]), ("truth", d["teachers"][t])):
        th = {n: float(r[i]) for i, n in enumerate(s4.ALL)}
        eqs = mg.equilibria(th, 150.0)
        info = []
        for e in eqs:
            q = mg.loop(th, e); m = mg.margins(q["a"], q["b"], q["lamE"], q["lamI"])
            J = mg.jacobian_fd(th, e, 150.0); ev = np.linalg.eigvals(J)
            info.append(dict(v=round(float(e[1]-e[2]), 3), mF=round(m["m_F"], 3), mM=round(m["m_M"], 3), Z=m["Z_nyq"],
                             eig=round(float(ev.real.max()), 3)))
        x = settle(r, node.PRE + 1)
        print(t, lab, "settled v", round(float(x[1]-x[2]), 3), "vel", np.round(x[3:, 0], 4).tolist(), "eqs", info)
