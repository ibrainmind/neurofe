"""Reviewer check of S2(b) off-grid: explainer's own equilibria/eigs vs margins.margins Nyquist count;
also Z == number of RHP eigenvalues (stronger than sign), and literal m_M>0 reading; plus linearity vs amplitude."""
import numpy as np
from syn_brain.scripts import jr_parameters_explainer as X
from syn_brain.paper.cdc_margins.code import margins as M
rng = np.random.default_rng(7)
n = agree = agree_lit = zcount_ok = tot_eq = 0
mism = []
for _ in range(400):
    m = float(np.exp(rng.uniform(np.log(1/3), np.log(3)))); p = float(rng.uniform(0, 282))
    t = M.theta_for(m)
    exq = X.equilibria(p, m)
    mine = M.equilibria(t, p)
    if len(exq) != len(mine):
        mism.append((m, p, len(exq), len(mine))); continue
    for e, x in zip(sorted(exq, key=lambda q: q["v"]), mine):
        q = M.loop(t, x); mg = M.margins(q["a"], q["b"], q["lamE"], q["lamI"])
        J = M.jacobian_fd(t, x, p); nr = int((np.linalg.eigvals(J).real > 0).sum())
        tot_eq += 1
        agree += (mg["m_F"] > 0 and mg["Z_nyq"] == 0) == e["stable"]
        agree_lit += (mg["m_F"] > 0 and mg["m_M"] > 0) == e["stable"]
        zcount_ok += (mg["Z_nyq"] == nr)
print(f"equilibria {tot_eq}: signed agree {agree}, literal agree {agree_lit}, Z==#RHP eigs {zcount_ok}; "
      f"count mismatches explainer(6k) vs margins(100k): {len(mism)} {mism[:5]}")
