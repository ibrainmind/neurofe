"""Reviewer check B: rho* certifies the sector [(1-rho)sig,(1+rho)sig]; constant gains in that box are
admissible nonlinearities, so every constant-gain Jacobian in the box must be Hurwitz. Independent Jacobian
(built from explainer ei_params + own derivative of the composite maps), finer grid (11^3) + Nelder-Mead
local maximisation of the spectral abscissa from the 3 worst grid points."""
import json, numpy as np
from scipy.optimize import minimize
from syn_brain.scripts import jr_parameters_explainer as ex
from syn_brain.paper.cdc_margins.code import margins as mg
R = "syn_brain/paper/cdc_margins/results/"
U = 500.0
def S(z, t): return t["vmax"]/(1+np.exp(t["r"]*(t["v0"]-z)))
def own_slopes(t, x):
    h = 1e-6; P0, E0, I0 = x[:3]
    f1 = lambda z: U*np.tanh(S(z, t)/U); f2 = lambda z: U*np.tanh(t["c2"]*S(t["c1"]*z, t)/U); f3 = lambda z: U*np.tanh(t["c4"]*S(t["c3"]*z, t)/U)
    d = lambda f, z: (f(z+h)-f(z-h))/(2*h)
    return np.array([d(f1, E0-I0), d(f2, P0), d(f3, P0)])
def jac(t, g):
    a, b, A, B = t["a"], t["b"], t["A"], t["B"]
    J = np.zeros((6, 6)); J[0,3]=J[1,4]=J[2,5]=1
    J[3,0]=-a*a; J[4,1]=-a*a; J[5,2]=-b*b; J[3,3]=J[4,4]=-2*a; J[5,5]=-2*b
    J[3,1]+=A*a*g[0]; J[3,2]-=A*a*g[0]; J[4,0]+=A*a*g[1]; J[5,0]+=B*b*g[2]
    return J
def sa(t, g): return np.linalg.eigvals(jac(t, g)).real.max()
g = json.load(open(R+"s3_grid.json"))
st = json.load(open(R+"s3_study.json"))["points"]
items = [(pt["m"], pt["p"], e) for pt in g["points"] for e in pt["equilibria"] if e.get("stable_eig")]
items += [(r["m"], r["p"], dict(r, eq_index=-1)) for r in st.values()]
worst = {}; nflag = 0; slope_err = 0
for m, p, e in items:
    t = ex.ei_params(m); x = mg.equilibria(mg.theta_for(m), p)[e["eq_index"]]
    res = np.abs(ex._rhs(x, t, p)).max()
    sig = own_slopes(t, x); slope_err = max(slope_err, np.max(np.abs(sig/np.array(e["sigma"])-1)))
    for v in ("circle", "popov_x"):
        rho = e["rho_star"][v]
        if rho <= 0: continue
        f = np.linspace(1-rho, 1+rho, 11)
        F = np.array(np.meshgrid(f, f, f, indexing="ij")).reshape(3, -1).T
        vals = np.array([sa(t, sig*ff) for ff in F])
        best = vals.max()
        for j in np.argsort(vals)[-3:]:
            obj = lambda z: -sa(t, sig*np.clip(z, 1-rho, 1+rho))
            r = minimize(obj, F[j], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=300))
            best = max(best, -r.fun)
        key = (round(m,4), p, e["eq_index"], v)
        worst[key] = best
        if best >= 0:
            nflag += 1; print("FLAG", key, rho, best, "m_M", e["m_M"])
print("n checked", len(worst), "n flagged (non-Hurwitz constant gain inside certified sector)", nflag)
print("max spectral abscissa inside certified sectors", max(worst.values()), "max eq residual seen", res, "max rel slope diff vs stored sigma", slope_err)
json.dump(dict(n=len(worst), n_flag=nflag, max_sa=max(worst.values()), slope_err=slope_err), open("syn_brain/paper/cdc_margins/steps/S3/review_scratch/rr_rho_hurwitz.json","w"))
