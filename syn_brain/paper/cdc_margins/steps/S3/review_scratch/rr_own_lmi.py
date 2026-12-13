"""Reviewer check E: own circle / Popov LMI (theory 5.3 un-transformed sector form, own scaling, own Jacobian
pieces) for rho* at the three study points. Compare with s3_study.json."""
import json, numpy as np, cvxpy as cp
from syn_brain.scripts import jr_parameters_explainer as ex
from syn_brain.paper.cdc_margins.code import margins as mg
U = 500.0
def S(z, t): return t["vmax"]/(1+np.exp(t["r"]*(t["v0"]-z)))
def slopes(t, x):
    h = 1e-5; P0, E0, I0 = x[:3]
    fs = [lambda z: U*np.tanh(S(z, t)/U), lambda z: U*np.tanh(t["c2"]*S(t["c1"]*z, t)/U), lambda z: U*np.tanh(t["c4"]*S(t["c3"]*z, t)/U)]
    zs = [E0-I0, P0, P0]
    return np.array([(f(z+h)-f(z-h))/(2*h) for f, z in zip(fs, zs)])
def data(t, x):
    a, b, A, B = t["a"], t["b"], t["A"], t["B"]
    A0 = np.zeros((6, 6)); A0[:3, 3:] = np.eye(3); A0[3:, :3] = -np.diag([a*a, a*a, b*b]); A0[3:, 3:] = -np.diag([2*a, 2*a, 2*b])
    Bp = np.zeros((6, 3)); Bp[3, 0] = A*a; Bp[4, 1] = A*a; Bp[5, 2] = B*b
    Cq = np.zeros((3, 6)); Cq[0, 1] = 1; Cq[0, 2] = -1; Cq[1, 0] = 1; Cq[2, 0] = 1
    sig = slopes(t, x)
    # own scaling: time by a, positions by 1, velocities by a, then channel scaling psi_hat = psi/sig
    Dg = np.diag([1, 1, 1, a, a, a])
    A0s = np.linalg.inv(Dg) @ A0 @ Dg / a
    Bps = np.linalg.inv(Dg) @ Bp @ np.diag(sig) / a
    Cqs = Cq @ Dg
    # balance q vs Bp channel scaling
    c = np.sqrt(np.linalg.norm(Bps, axis=0)/np.linalg.norm(Cqs, axis=1))
    return A0s, Bps/c[None, :], c[:, None]*Cqs
def feas(A0, Bp, Cq, rho, popov):
    Ka = np.diag([1-rho]*3); Km = np.diag([1+rho]*3)
    P = cp.Variable((6, 6), symmetric=True); tau = cp.Variable(3, nonneg=True); T = cp.diag(tau)
    eta = cp.Variable(3, nonneg=True) if popov else None
    M11 = A0.T @ P + P @ A0 - Cq.T @ (Ka @ T @ Km + Km @ T @ Ka) @ Cq
    M12 = P @ Bp + Cq.T @ (Ka + Km) @ T
    M22 = -2*T
    if popov:
        # Popov term d/dt 2 sum eta_i int_0^q psi: 2 psi' H Cq (A0 x + Bp psi)
        H = cp.diag(eta)
        M12 = M12 + A0.T @ Cq.T @ H
        M22 = M22 + H @ Cq @ Bp + Bp.T @ Cq.T @ H
    M = cp.bmat([[M11, M12], [M12.T, M22]])
    pr = cp.Problem(cp.Minimize(0), [P >> np.eye(6), (M+M.T)/2 << -1e-7*np.eye(9)])
    try: pr.solve(solver="CLARABEL")
    except Exception: return False
    if pr.status not in ("optimal",): return False
    Mv = np.block([[A0.T@P.value+P.value@A0 - Cq.T@(Ka@np.diag(tau.value)@Km+Km@np.diag(tau.value)@Ka)@Cq,
                    P.value@Bp + Cq.T@(Ka+Km)@np.diag(tau.value) + (A0.T@Cq.T@np.diag(eta.value) if popov else 0)],
                   [np.zeros((3, 6)), -2*np.diag(tau.value) + ((np.diag(eta.value)@Cq@Bp + Bp.T@Cq.T@np.diag(eta.value)) if popov else 0)]])
    Mv[6:, :6] = Mv[:6, 6:].T
    return np.linalg.eigvalsh((Mv+Mv.T)/2).max() < 0 and np.linalg.eigvalsh(P.value).min() > 0
st = json.load(open("syn_brain/paper/cdc_margins/results/s3_study.json"))["points"]
out = {}
for name, r in st.items():
    t = ex.ei_params(r["m"]); x = mg.equilibria(mg.theta_for(r["m"]), r["p"])[-1]
    A0, Bp, Cq = data(t, x)
    res = {}
    for v, pop in (("circle", False), ("popov", True)):
        lo, hi = 0.0, 0.999
        if not feas(A0, Bp, Cq, 0.0, pop): res[v] = 0.0; continue
        if feas(A0, Bp, Cq, hi, pop): res[v] = hi; continue
        while hi - lo > 1e-3:
            mid = (lo+hi)/2
            if feas(A0, Bp, Cq, mid, pop): lo = mid
            else: hi = mid
        res[v] = lo
    out[name] = dict(own=res, worker=r["rho_star"], rho_lin=r["rho_lin"])
    print(name, out[name], flush=True)
json.dump(out, open("syn_brain/paper/cdc_margins/steps/S3/review_scratch/rr_own_lmi.json", "w"), indent=1)
