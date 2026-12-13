"""Reviewer check of S2(c): (1) re-scan the 33 no-bifurcation edges at 401 points (missed bifurcations?);
(2) at 12 random located bifurcations, confirm with explainer eigenvalues that stability/count changes across
the point (+-1e-4 of a cell) and m_M of the critical equilibrium there."""
import json, numpy as np
from syn_brain.scripts import jr_parameters_explainer as X
from syn_brain.paper.cdc_margins.code import margins as M
B = json.load(open("syn_brain/paper/cdc_margins/results/s2_boundaries.json"))
def sig_ex(m, p):
    e = X.equilibria(p, m); return (len(e), sum(q["stable"] for q in e))
nb = [r for r in B["edges"] if not r["is_bifurcation_edge"]]
missed = 0
for r in nb:
    a, b = r["cell_a"], r["cell_b"]
    ss = np.linspace(0, 1, 401)
    sigs = {sig_ex(float(np.exp(np.log(a["m"]) + s * (np.log(b["m"]) - np.log(a["m"])))), a["p"] + s * (b["p"] - a["p"])) for s in ss}
    if len(sigs) > 1: missed += 1; print("CHANGE on no-bif edge", a, b, sigs)
print("no-bif edges rescanned:", len(nb), "with signature change:", missed)
rng = np.random.default_rng(3)
allb = [(r, b) for r in B["edges"] for b in r["bifurcations"]]
for idx in rng.choice(len(allb), 12, replace=False):
    r, b = allb[idx]
    a_, c_ = r["cell_a"], r["cell_b"]
    pt = lambda s: (float(np.exp(np.log(a_["m"]) + s * (np.log(c_["m"]) - np.log(a_["m"])))), a_["p"] + s * (c_["p"] - a_["p"]))
    s0 = b["s"]
    lo, hi = sig_ex(*pt(s0 - 1e-4)), sig_ex(*pt(s0 + 1e-4))
    print(f"{b['kind'][:4]} m={b['m']:.3f} p={b['p']:.2f}  explainer sig {lo}->{hi}  mM@bnd {b['mM_at_boundary']:.1e}  "
          f"approach {[(d, round(v, 4)) for d, v in b['approach'][:3]]}")
