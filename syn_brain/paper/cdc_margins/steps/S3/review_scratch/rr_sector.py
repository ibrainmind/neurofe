"""Reviewer check C: stored sector bounds [alpha, mu] contain every chord slope psi_i(q)/q on the stored box
(own psi from explainer params, 400001-point grid, plus bounded local optimisation of the chord slope)."""
import json, numpy as np
from scipy.optimize import minimize_scalar
from syn_brain.scripts import jr_parameters_explainer as ex
from syn_brain.paper.cdc_margins.code import margins as mg
U = 500.0
def S(z, t): return t["vmax"]/(1+np.exp(t["r"]*(t["v0"]-z)))
def psi(t, x, i, q):
    P0, E0, I0 = x[:3]
    if i == 0: f = lambda z: U*np.tanh(S(z, t)/U); z0 = E0-I0
    elif i == 1: f = lambda z: U*np.tanh(t["c2"]*S(t["c1"]*z, t)/U); z0 = P0
    else: f = lambda z: U*np.tanh(t["c4"]*S(t["c3"]*z, t)/U); z0 = P0
    return f(z0+q)-f(z0)
g = json.load(open("syn_brain/paper/cdc_margins/results/s3_grid.json"))
worst_lo = worst_hi = np.inf; n = 0; bad = 0
for pt in g["points"]:
    for e in pt["equilibria"]:
        if not e.get("stable_eig") or not e["region"]["popov_x"]["ok"]: continue
        c = e["region"]["popov_x"]["cert"]; t = ex.ei_params(pt["m"]); x = mg.equilibria(mg.theta_for(pt["m"]), pt["p"])[e["eq_index"]]
        Rs = [c["box"][0], c["box"][1], c["box"][1]]
        for i in range(3):
            q = np.linspace(-Rs[i], Rs[i], 400001); q = q[np.abs(q) > Rs[i]*1e-4]
            ch = psi(t, x, i, q)/q
            lo, hi = ch.min(), ch.max()
            for sgn in (-1, 1):
                r = minimize_scalar(lambda s: psi(t, x, i, s)/s, bounds=sorted([sgn*Rs[i]*1e-3, sgn*Rs[i]]), method="bounded"); lo = min(lo, r.fun)
                r = minimize_scalar(lambda s: -psi(t, x, i, s)/s, bounds=sorted([sgn*Rs[i]*1e-3, sgn*Rs[i]]), method="bounded"); hi = max(hi, -r.fun)
            mlo = (lo - c["alpha"][i])/abs(lo); mhi = (c["mu"][i] - hi)/abs(hi)
            worst_lo = min(worst_lo, mlo); worst_hi = min(worst_hi, mhi); n += 1
            if mlo < -1e-12 or mhi < -1e-12: bad += 1; print("BAD", mlo, mhi, pt["m"], pt["p"], i, lo, c["alpha"][i], hi, c["mu"][i])
print("n sectors", n, "violations", bad, "min rel slack lower", worst_lo, "upper", worst_hi)
