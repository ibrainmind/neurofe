"""Reviewer scratch: H1 recheck. RICH Fisher at balanced and I-dominant with (a) h = 1e-4 (as worker), (b) h = 1e-3,
(c) the correct likelihood for baseline-corrected noise (Jacobian with its 400-sample mean removed per stim);
m_F gradient checked against 1 - lamE + lamI identity."""
import json, numpy as np
from syn_brain.core import node
from syn_brain.paper.cdc_margins.code import margins as mg
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4
gain = s4._gain()
out = {}
for name in ("balanced", "I-dominant"):
    m, p = mg.STUDY_POINTS[name]
    th = mg.theta_for(m); row = np.array([th[n] for n in s4.ALL])
    v = float(s4.settled_v(row, p)[0])
    base, G = s4.margin_grad(row, p, v)
    gid = G[2] * -1 + G[3]       # d(1 - lamE + lamI)
    st = s4.stims_for("RICH", p)
    r = dict(mF=base["m_F"], grad_identity_maxdiff=float(np.abs(gid - G[0]).max()))
    for h in (1e-4, 1e-3):
        J, _ = s4.jac_y(row, st, gain, h)
        J = J[0]
        F = J.T @ J / s4.SIGMA ** 2
        Jr = J.reshape(len(st), node.T_WIN, -1)
        Jc = (Jr - Jr.mean(1, keepdims=True)).reshape(-1, J.shape[1])
        Fc = Jc.T @ Jc / s4.SIGMA ** 2
        for tag, FF in (("iid", F), ("correct_lik", Fc)):
            c = np.linalg.pinv(FF, rcond=1e-15)
            r[f"h{h}_{tag}_mF_rel_pct"] = float(100 * np.sqrt(G[0] @ c @ G[0]) / base["m_F"])
            r[f"h{h}_{tag}_mM_rel_pct"] = float(100 * np.sqrt(G[1] @ c @ G[1]) / base["m_M"])
    out[name] = r
    print(name, json.dumps(r), flush=True)
json.dump(out, open(s4.ROOT / "steps/S4/review_scratch/r1_h1.json", "w"), indent=1)
