"""Reviewer: independent pointwise Lyapunov-derivative check of stored Popov/circle certificates.
Uses the explainer's _rhs/ei_params (independent of margins.rhs) and own gradient of V.
Checks on many points in Omega={V<=1}: (1) V'<0, (2) V' <= -decay_rate*V, (3) box containment,
(4) adversarial local maximisation of V'/V on Omega."""
import json, sys
import numpy as np
from scipy.optimize import minimize
from syn_brain.scripts import jr_parameters_explainer as ex
from syn_brain.paper.cdc_margins.code import certificate as ce
from syn_brain.paper.cdc_margins.code import margins as mg

R = "syn_brain/paper/cdc_margins/results/"

def Sg(z, t): return t["vmax"] / (1 + np.exp(t["r"] * (t["v0"] - z)))

def psi_own(t, x, i, q):
    P0, E0, I0 = x[:3]; U = 500.0
    if i == 0: f = lambda z: U*np.tanh(Sg(z, t)/U); return f(E0-I0+q) - f(E0-I0)
    if i == 1: f = lambda z: U*np.tanh(t["c2"]*Sg(t["c1"]*z, t)/U)
    else:      f = lambda z: U*np.tanh(t["c4"]*Sg(t["c3"]*z, t)/U)
    return f(P0+q) - f(P0)

def own_int(t, x, i, q, alpha, n=400):
    # int_0^q (psi(s)-alpha s) ds, trapezoid with n nodes (independent of their Gauss rule)
    s = np.linspace(0, 1, n)[:, None] * q[None, :]
    f = psi_own(t, x, i, s) - alpha*s
    return np.trapz(f, s, axis=0)

class Cert:
    def __init__(s, m, p, x, c, cch, sig):
        s.t = ex.ei_params(m); s.p = p; s.x = np.asarray(x, float)
        s.P = np.array(c["P"]); s.H = np.array(c["H"]); s.alpha = np.array(c["alpha"]); s.mu=np.array(c["mu"])
        s.eta = np.diag(s.H) * cch**2 / sig      # V term: 2 eta_i int phi_i dq, phi in physical units
        s.box = c["box"]; s.decay = c["decay_rate"]
        Cq = np.zeros((3, 6)); Cq[0,1]=1; Cq[0,2]=-1; Cq[1,0]=1; Cq[2,0]=1; s.Cq = Cq
        s.res = np.abs(ex._rhs(s.x, s.t, s.p)).max()
    def V(s, D):
        v = np.einsum("in,ij,jn->n", D, s.P, D); q = s.Cq @ D
        for i in range(3):
            if s.eta[i] > 0: v = v + 2*s.eta[i]*own_int(s.t, s.x, i, q[i], s.alpha[i])
        return v
    def Vdot(s, D):
        q = s.Cq @ D
        f = np.array([ex._rhs(s.x[:, None] + D[:, j:j+1], s.t, s.p)[:, 0] for j in range(D.shape[1])]).T
        g = 2 * s.P @ D
        for i in range(3):
            if s.eta[i] > 0:
                g = g + 2*s.eta[i]*(psi_own(s.t, s.x, i, q[i]) - s.alpha[i]*q[i])[None, :]*s.Cq[i][:, None]
        return np.einsum("in,in->n", g, f)

def to_boundary(C, D):
    out = D.copy()
    for j in range(D.shape[1]):
        lo, hi = 0.0, 1.0
        d = D[:, j]
        while C.V(d[:, None]*hi)[0] < 1: hi *= 2
        for _ in range(45):
            mid = 0.5*(lo+hi)
            if C.V(d[:, None]*mid)[0] <= 1: lo = mid
            else: hi = mid
        out[:, j] = d*lo
    return out

def check(C, n=400, nopt=6, seed=0):
    rng = np.random.default_rng(seed)
    w, U_ = np.linalg.eigh(C.P); Pmh = U_ @ np.diag(w**-0.5) @ U_.T
    Dn = Pmh @ rng.standard_normal((6, n))
    Db = to_boundary(C, Dn)
    r = rng.uniform(size=n)**(1/6)
    Dall = np.concatenate([Db, Db*r[None, :], Db*1e-3], axis=1)
    V = C.V(Dall); Vd = C.Vdot(Dall)
    q = C.Cq @ Dall
    inbox = (np.abs(q[0]) <= C.box[0]*(1+1e-6)).all() and (np.abs(q[1]) <= C.box[1]*(1+1e-6)).all()
    ratio = Vd / V
    # adversarial: maximise V'/V over the boundary of Omega
    best = ratio.max()
    for k in range(nopt):
        j0 = int(np.argsort(ratio)[-1-k])
        z0 = np.linalg.solve(Pmh, Dall[:, j0]); z0 /= np.linalg.norm(z0)
        def obj(z):
            d = to_boundary(C, (Pmh @ (z/np.linalg.norm(z)))[:, None])
            return -(C.Vdot(d)/C.V(d))[0]
        res = minimize(obj, z0, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-6, fatol=1e-12))
        best = max(best, -res.fun)
    return dict(res_eq=float(C.res), max_Vdot_over_V=float(best), max_Vdot_over_V_samples=float(ratio.max()),
                n_pos=int((Vd >= 0).sum()), certified_rate=-C.decay, rate_ok=bool(best <= -C.decay*(1-1e-6)),
                inbox=bool(inbox), Vmax=float(V.max()))

if __name__ == "__main__":
    mode = sys.argv[1]
    out = []
    if mode == "study":
        st = json.load(open(R+"s3_study.json"))["points"]
        for name, r in st.items():
            t = mg.theta_for(r["m"]); x = mg.equilibria(t, r["p"])[-1]; pl = ce.Plant(t, r["p"], x)
            for v in ("circle", "popov_x"):
                C = Cert(r["m"], r["p"], x, r["region"][v]["cert"], pl.cch, pl.sig)
                o = check(C); o.update(name=name, variant=v); print(o); out.append(o)
    else:
        k0, k1, stride = map(int, sys.argv[2:5])
        g = json.load(open(R+"s3_grid.json"))
        items = [(pt, e) for pt in g["points"] for e in pt["equilibria"] if e.get("stable_eig") and e["region"]["popov_x"]["ok"]]
        sel = items[k0:k1:stride]
        for pt, e in sel:
            t = mg.theta_for(pt["m"]); x = mg.equilibria(t, pt["p"])[e["eq_index"]]; pl = ce.Plant(t, pt["p"], x)
            C = Cert(pt["m"], pt["p"], x, e["region"]["popov_x"]["cert"], pl.cch, pl.sig)
            o = check(C, n=150, nopt=2); o.update(m=pt["m"], p=pt["p"], eq=e["eq_index"], m_M=e["m_M"]); out.append(o)
            if o["n_pos"] or not o["rate_ok"] or not o["inbox"]: print("FLAG", o)
        print("n", len(out), "n_flag_pos", sum(o["n_pos"]>0 for o in out), "n_rate_viol", sum(not o["rate_ok"] for o in out),
              "max ratio", max(o["max_Vdot_over_V"] for o in out))
    json.dump(out, open(f"syn_brain/paper/cdc_margins/steps/S3/review_scratch/vdot_{mode}_{'_'.join(sys.argv[2:])}.json", "w"), indent=1)
