"""Nonlinear (Lur'e) stability certificate for a Jansen-Rit node around an equilibrium (step S3).

Lur'e form of the deviation system (theory/theory.txt section 5.1), physical units, time in s:
    dx' = A0 dx + Bp psi(q),   q = Cq dx,   q1 = dE - dI (= dv),  q2 = q3 = dP
    psi_1(q) = beta(S(v*+q)) - beta(S(v*)),  psi_2, psi_3 the excitatory / inhibitory interneuron maps.
Each psi_i is increasing with psi_i(0) = 0, psi_i'(0) = sigma_i.

Sector conditions. On a box |q1| <= Rv, |q2| = |q3| <= RP (q2 and q3 are the SAME variable dP, so
the box has two radii, not three), every psi_i lies in the chord sector
    alpha_i q^2 <= psi_i(q) q <= mu_i q^2,   alpha_i = min chord slope, mu_i = max chord slope on the box.
(The circle and Popov criteria need only sector bounds; slope bounds imply them.)  Chord bounds are
computed on a 20001-point grid and then widened by a relative safety factor SAFETY (both sides).

Certificate (loop-transformed about alpha; phi = psi - Ka q lies in [0, Kd q], Kd = Km - Ka):
    V(x) = x'Px + 2 sum_i eta_i int_0^{q_i} phi_hat_i(s) ds     (eta = 0: circle; eta >= 0: Popov)
    M = [[Aa'P + P Aa,               P Bp + Aa'Cq'H + Cq'Kd T'],
         [ (.)',                     H Cq Bp + Bp'Cq'H - T - T']]  <  0
with Aa = A0 + Bp Ka Cq, H = diag(eta) >= 0, T >= 0 elementwise with nonzero pattern diag (+ the
off-diagonal pair (2,3),(3,2) when cross=True: valid because q2 = q3, so
phi_2 (Kd_3 q - phi_3) >= 0 and phi_3 (Kd_2 q - phi_2) >= 0).  Cq Bp = 0 here (positions vs velocities).
All LMIs are solved in scaled coordinates (state balancing, time scaled by 1/a, psi channels scaled
by 1/sigma_i) and every solution is RE-VERIFIED in numpy after clipping multipliers to their cones;
only re-verified solutions count as certificates.

Two outputs:
  rho_star(variant): sector-robustness margin, the largest rho with the LMI feasible for the symmetric
      relative sector [(1 - rho) sigma_i, (1 + rho) sigma_i] (theory 5.4(a); bisection).
  region(variant): certified region of attraction Omega = {V <= 1} inside a box whose sectors are the
      exact (chord) sectors of the nonlinearity on that box; the box scale is searched and the LMI
      objective maximises the linearised 10 ms TMS pulse amplitude whose post-pulse state lies in Omega.
Linear comparators: rho_lin (all constant gains in the box Hurwitz), rho_sg (structured small gain on
L(jw)), rho_mM (unstructured small gain from m_M alone, a function of identifiable quantities).
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp
from scipy.linalg import expm, matrix_balance

from syn_brain.paper.cdc_margins.code import margins as mg

U = mg.U_BOUND
SAFETY = 1e-3                 # relative widening of numerically computed chord-sector bounds
N_CHORD = 20001
VARIANTS = {                  # name: (popov, cross)
    "circle": (False, False),
    "circle_x": (False, True),
    "popov_x": (True, True),
}


# ============================================================================ plant
def _beta(w):
    return U * np.tanh(w / U)


class Plant:
    """Lur'e data of one equilibrium x* of the node (theta t, tonic drive p)."""

    def __init__(self, t: dict, p: float, x: np.ndarray):
        self.t, self.p, self.x = dict(t), float(p), np.asarray(x, float)
        a, b, A, B = t["a"], t["b"], t["A"], t["B"]
        self.P0, self.E0, self.I0 = self.x[:3]
        self.v0 = self.E0 - self.I0
        self.sig = np.array(mg.slopes(t, self.x))
        A0 = np.zeros((6, 6))
        A0[0, 3] = A0[1, 4] = A0[2, 5] = 1.0
        A0[3, 0], A0[4, 1], A0[5, 2] = -a * a, -a * a, -b * b
        A0[3, 3], A0[4, 4], A0[5, 5] = -2 * a, -2 * a, -2 * b
        Bp = np.zeros((6, 3)); Bp[3, 0] = A * a; Bp[4, 1] = A * a; Bp[5, 2] = B * b
        Cq = np.zeros((3, 6)); Cq[0, 1] = 1; Cq[0, 2] = -1; Cq[1, 0] = 1; Cq[2, 0] = 1
        self.A0, self.Bp, self.Cq = A0, Bp, Cq
        self.Ac = A0 + Bp @ np.diag(self.sig) @ Cq           # Jacobian
        self.lead_rate = float(-np.linalg.eigvals(self.Ac).real.max())   # > 0 iff stable (1/s)
        self.Bu = np.zeros(6); self.Bu[4] = A * a * t["k"]   # TMS input column (per unit u)
        # scaling: z = Sinv x, tau = a t, psi_hat = psi / sigma
        _, (sc, _) = matrix_balance(self.Ac, permute=False, separate=True)
        self.S = np.diag(sc); self.Sinv = np.diag(1 / sc)
        self.ts = a
        self.A0z = self.Sinv @ A0 @ self.S / self.ts
        self.Bpz = self.Sinv @ Bp @ np.diag(self.sig) / self.ts
        self.Cqz0 = Cq @ self.S                                # physical q, scaled state
        # channel scaling q_hat = c q, phi_tilde = c phi_hat (sector ratios unchanged)
        self.cch = np.sqrt(np.linalg.norm(self.Bpz, axis=0) / np.linalg.norm(self.Cqz0, axis=1))
        self.Bpz = self.Bpz / self.cch[None, :]
        self.Cqz = self.cch[:, None] * self.Cqz0
        # linearised post-pulse state of a 10 ms unit pulse (SP-type), physical units
        n = 6
        Mx = np.zeros((n + 1, n + 1)); Mx[:n, :n] = self.Ac * 0.010; Mx[:n, n] = self.Bu * 0.010
        self.d_pulse = expm(Mx)[:n, n]

    # ------------------------------------------------------------------ nonlinearities
    def psi(self, i: int, q):
        t = self.t
        q = np.asarray(q, float)
        if i == 0:
            return _beta(mg.S_(self.v0 + q, t)) - _beta(mg.S_(self.v0, t))
        if i == 1:
            return _beta(t["c2"] * mg.S_(t["c1"] * (self.P0 + q), t)) - _beta(t["c2"] * mg.S_(t["c1"] * self.P0, t))
        return _beta(t["c4"] * mg.S_(t["c3"] * (self.P0 + q), t)) - _beta(t["c4"] * mg.S_(t["c3"] * self.P0, t))

    def chord_sector(self, i: int, R: float) -> tuple[float, float]:
        """min / max of psi_i(q)/q on 0 < |q| <= R (widened by SAFETY), physical units."""
        q = np.linspace(-R, R, N_CHORD)
        q = q[np.abs(q) > R * 1e-9]
        c = self.psi(i, q) / q
        c = np.concatenate([c, [self.sig[i]]])
        lo, hi = float(c.min()), float(c.max())
        return max(0.0, lo * (1 - SAFETY)), hi * (1 + SAFETY)

    def box_sectors(self, Rv: float, RP: float):
        s = [self.chord_sector(0, Rv), self.chord_sector(1, RP), self.chord_sector(2, RP)]
        return np.array([x[0] for x in s]), np.array([x[1] for x in s])


# ============================================================================ LMI
def _assemble(pl: Plant, Pz, T, H, ka_h, kd_h):
    """Numerical M (scaled coordinates) for given multipliers; ka_h, kd_h in sigma units."""
    Aa = pl.A0z + pl.Bpz @ np.diag(ka_h) @ pl.Cqz
    CqKdT = pl.Cqz.T @ np.diag(kd_h) @ T.T
    M11 = Aa.T @ Pz + Pz @ Aa
    M12 = Pz @ pl.Bpz + Aa.T @ pl.Cqz.T @ H + CqKdT
    M22 = H @ pl.Cqz @ pl.Bpz + pl.Bpz.T @ pl.Cqz.T @ H - T - T.T
    return np.block([[M11, M12], [M12.T, M22]])


def _build_problem(pl: Plant, popov, cross, region_mode, gz, delta, d):
    """Parametrised (DPP) cvxpy problem; parameters ka, kd (sigma units) and, in region mode, R2 = (Rv^2, RP^2)."""
    ka = cp.Parameter(3)
    kd = cp.Parameter(3, nonneg=True)
    Pz = cp.Variable((6, 6), symmetric=True)
    tdiag = cp.Variable(3, nonneg=True)
    T = cp.diag(tdiag)
    t23 = None
    if cross:
        t23 = cp.Variable(2, nonneg=True)
        E23 = np.zeros((3, 3)); E23[1, 2] = 1
        T = T + t23[0] * E23 + t23[1] * E23.T
    h = None
    if popov:
        h = cp.Variable(3, nonneg=True)
        H = cp.diag(h)
    else:
        H = np.zeros((3, 3))
    Aa = pl.A0z + pl.Bpz @ cp.diag(ka) @ pl.Cqz
    M11 = Aa.T @ Pz + Pz @ Aa + 2 * gz * Pz
    M12 = Pz @ pl.Bpz + Aa.T @ (pl.Cqz.T @ H) + pl.Cqz.T @ cp.diag(kd) @ T.T
    M22 = H @ pl.Cqz @ pl.Bpz + pl.Bpz.T @ pl.Cqz.T @ H - T - T.T
    M = cp.bmat([[M11, M12], [M12.T, M22]])
    Ms = (M + M.T) / 2
    cons = [Ms << -delta * np.eye(9)]
    R2 = None
    if not region_mode:
        cons += [Pz >> np.eye(6)]
        obj = cp.Minimize(cp.trace(Pz) + cp.sum(tdiag) + (cp.sum(h) if popov else 0))
    else:
        R2 = cp.Parameter(2, nonneg=True)
        cons += [Pz >> 1e-9 * np.eye(6)]
        for i in (0, 1):
            c = pl.Cqz0[i:i + 1, :]
            cons += [cp.bmat([[cp.reshape(R2[i], (1, 1)), c], [c.T, Pz]]) >> 0]
        dz = pl.Sinv @ d
        qd = pl.Cq @ d
        obj_expr = dz @ Pz @ dz
        if popov:
            obj_expr = obj_expr + cp.sum(cp.multiply(h, cp.multiply(kd, (pl.cch * qd) ** 2)))
        obj = cp.Minimize(obj_expr)
    prob = cp.Problem(obj, cons)
    return dict(prob=prob, Pz=Pz, tdiag=tdiag, t23=t23, h=h, ka=ka, kd=kd, R2=R2)


def solve_lmi(pl: Plant, alpha, mu, popov=False, cross=False, box=None, d=None, delta=1e-6,
              solver="CLARABEL", gamma_frac: float = 0.0) -> dict:
    """Feasibility (box=None) or region mode (box=(Rv,RP), objective along physical direction d).

    alpha, mu: physical sector bounds (length 3). Returns dict with ok (re-verified), P (physical),
    Pz, T, H, maxeig (of verified M, scaled), and in region mode the objective value.
    """
    ka_h = np.asarray(alpha, float) / pl.sig
    kd_h = (np.asarray(mu, float) - np.asarray(alpha, float)) / pl.sig
    gz = gamma_frac * pl.lead_rate / pl.ts            # requested rate in scaled time: V_quad' <= -2 gz x'Px
    region_mode = box is not None
    dkey = None if d is None else np.asarray(d, float).tobytes()
    key = (popov, cross, region_mode, float(gz), float(delta), dkey)
    cache = pl.__dict__.setdefault("_lmi_cache", {})
    if key not in cache:                               # compile once per plant / variant (DPP parameters)
        cache[key] = _build_problem(pl, popov, cross, region_mode, gz, delta, d)
    Bq = cache[key]
    Bq["ka"].value = ka_h
    Bq["kd"].value = np.maximum(kd_h, 0.0)
    if region_mode:
        Bq["R2"].value = np.array([box[0] ** 2, box[1] ** 2], float)
    prob, Pz, tdiag, t23, h = Bq["prob"], Bq["Pz"], Bq["tdiag"], Bq["t23"], Bq["h"]
    try:
        prob.solve(solver=solver)
    except Exception as e:                                     # noqa: BLE001
        return dict(ok=False, status=f"error {type(e).__name__}")
    if Pz.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return dict(ok=False, status=prob.status)
    # ---- re-verify in numpy after projecting multipliers onto their cones
    Pv = (Pz.value + Pz.value.T) / 2
    Tv = np.diag(np.maximum(tdiag.value, 0))
    if cross:
        Tv[1, 2] = max(t23.value[0], 0); Tv[2, 1] = max(t23.value[1], 0)
    Hv = np.diag(np.maximum(h.value, 0)) if popov else np.zeros((3, 3))
    if box is not None:
        # exact containment: scale (P, T, H) jointly (M is homogeneous in them) so that
        # max_{x'Px<=1} |q_i| <= R_i holds to machine precision
        Pphys = pl.Sinv.T @ Pv @ pl.Sinv
        qm2 = np.einsum("ij,jk,ik->i", pl.Cq[:2], np.linalg.inv(Pphys), pl.Cq[:2])
        fac = max(1.0, qm2[0] / box[0] ** 2, qm2[1] / box[1] ** 2) * (1 + 1e-9)
        Pv, Tv, Hv = Pv * fac, Tv * fac, Hv * fac
    Mv = _assemble(pl, Pv, Tv, Hv, ka_h, kd_h)
    Mv[:6, :6] += 2 * gz * Pv
    Mv = (Mv + Mv.T) / 2
    maxeig = float(np.linalg.eigvalsh(Mv).max())
    mineigP = float(np.linalg.eigvalsh(Pv).min())
    ok = maxeig < 0 and mineigP > 0
    out = dict(ok=bool(ok), status=prob.status, maxeig=maxeig, mineigP=mineigP, Pz=Pv, T=Tv, H=Hv,
               ka_h=ka_h, kd_h=kd_h, alpha=np.asarray(alpha, float), mu=np.asarray(mu, float), popov=popov,
               cross=cross)
    out["P"] = pl.Sinv.T @ Pv @ pl.Sinv
    if not ok:
        return out
    if box is not None:
        Rv, RP = box
        # containment re-check: max |q_i| on {x'Px <= 1} must be <= R_i
        Pinv = np.linalg.inv(out["P"])
        qmax = np.sqrt(np.einsum("ij,jk,ik->i", pl.Cq, Pinv, pl.Cq))
        out["qmax"] = qmax
        out["contained"] = bool(qmax[0] <= Rv * (1 + 1e-9) and qmax[1] <= RP * (1 + 1e-9))
        out["ok"] = bool(out["ok"] and out["contained"])
        out["box"] = (float(Rv), float(RP))
        Vd = V_of(pl, out, d[:, None])[0]
        out["u_lin"] = float(1 / np.sqrt(Vd)) if Vd > 0 else np.inf     # linearised pulse amplitude certified
        # guaranteed decay rate of V (1/s). In scaled time V' <= -2 gz z'Pz z (+ maxeig |z|^2 < 0), and
        # V <= kap z'Pz z with kap = 1 + lmax(Pz^-1/2 Cqz' diag(eta kd) Cqz Pz^-1/2) (int_0^q phi <= kd q^2/2).
        Wm = pl.Cqz.T @ np.diag(np.diag(Hv) * kd_h) @ pl.Cqz
        try:
            Li = np.linalg.inv(np.linalg.cholesky(Pv))
            kap = 1.0 + float(np.linalg.eigvalsh(Li @ Wm @ Li.T).max())
        except np.linalg.LinAlgError:                       # P not PD: not a certificate anyway
            out["ok"] = False
            kap = np.inf
        out["kappa_V"] = kap
        out["decay_rate"] = float(2 * gz * pl.ts / kap)
    return out


# ============================================================================ V and integral term
def _phi_int(pl: Plant, cert: dict, i: int, q: np.ndarray) -> np.ndarray:
    """int_0^q phi_hat_i(s) ds, phi_hat = (psi - alpha s)/sigma (Gauss-Legendre, 24 nodes)."""
    xs, ws = np.polynomial.legendre.leggauss(24)
    s = 0.5 * (xs[:, None] + 1) * q[None, :]
    f = (pl.psi(i, s) - cert["alpha"][i] * s) / pl.sig[i]
    return 0.5 * q * (ws[:, None] * f).sum(0)


def V_of(pl: Plant, cert: dict, X: np.ndarray) -> np.ndarray:
    """Lyapunov function at deviations X (6, N), physical units."""
    X = np.atleast_2d(X)
    v = np.einsum("in,ij,jn->n", X, cert["P"], X)
    if cert.get("popov") and np.any(np.diag(cert["H"]) > 0):
        q = pl.Cq @ X
        for i in range(3):
            eta = cert["H"][i, i] * pl.cch[i] ** 2
            if eta > 0:
                v = v + 2 * eta * _phi_int(pl, cert, i, q[i])
    return v


# ============================================================================ rho*
def sym_sectors(pl: Plant, rho: float):
    return (1 - rho) * pl.sig, (1 + rho) * pl.sig


def rho_star(pl: Plant, variant: str, tol: float = 2e-3, rho_max: float = 0.999) -> dict:
    """sup rho with the LMI feasible (re-verified) for the sector [(1-rho)sigma, (1+rho)sigma]."""
    popov, cross = VARIANTS[variant]
    lo_ok = solve_lmi(pl, *sym_sectors(pl, 0.0), popov=popov, cross=cross)
    if not lo_ok["ok"]:
        return dict(rho=0.0, feasible_at_0=False, n_solves=1)
    top = solve_lmi(pl, *sym_sectors(pl, rho_max), popov=popov, cross=cross)
    if top["ok"]:
        return dict(rho=rho_max, feasible_at_0=True, capped=True, n_solves=2)
    lo, hi, n = 0.0, rho_max, 2
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = solve_lmi(pl, *sym_sectors(pl, mid), popov=popov, cross=cross)
        n += 1
        if r["ok"]:
            lo = mid
        else:
            hi = mid
    return dict(rho=lo, feasible_at_0=True, capped=False, n_solves=n)


# ============================================================================ linear comparators
def hurwitz_box(pl: Plant, rho: float, n: int = 7) -> bool:
    """All constant gains g in [(1-rho)sigma, (1+rho)sigma]^3 (n^3 grid incl. vertices) give Hurwitz A."""
    f = np.linspace(1 - rho, 1 + rho, n)
    for f0 in f:
        for f1 in f:
            for f2 in f:
                g = pl.sig * np.array([f0, f1, f2])
                if np.linalg.eigvals(pl.A0 + pl.Bp @ np.diag(g) @ pl.Cq).real.max() >= 0:
                    return False
    return True


def rho_lin(pl: Plant, tol: float = 1e-3, rho_max: float = 0.999) -> float:
    if not hurwitz_box(pl, 0.0, 1):
        return 0.0
    if hurwitz_box(pl, rho_max):
        return rho_max
    lo, hi = 0.0, rho_max
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if hurwitz_box(pl, mid):
            lo = mid
        else:
            hi = mid
    return lo


def rho_smallgain(pl: Plant) -> dict:
    """Small-gain radii from L(jw) (all slopes scaled by factors in [1-rho, 1+rho]):
    lamE, lamI change by relative amounts of at most 2 rho + rho^2, so stability is preserved if
    (2 rho + rho^2) * gamma < 1, gamma = sup_w (lamE |Na|^2 + lamI |Na Nb|) / |1 - L(jw)|  (rho_sg),
    or, using only m_M and |Na|, |Nb| <= 1:  (2 rho + rho^2)(lamE + lamI) < m_M   (rho_mM).
    """
    q = mg.loop(pl.t, pl.x)
    a, b, lE, lI = q["a"], q["b"], q["lamE"], q["lamI"]
    w = mg.W_GRID
    s = 1j * w
    Na, Nb = a * a / (s + a) ** 2, b * b / (s + b) ** 2
    num = lE * np.abs(Na) ** 2 + lI * np.abs(Na * Nb)
    den = np.abs(1 - (lE * Na ** 2 - lI * Na * Nb))
    gam = float(np.max(num / den))
    m = mg.margins(a, b, lE, lI)
    rho_sg = float(np.sqrt(1 + 1 / gam) - 1) if m["stable_nyq"] and m["m_F"] > 0 else 0.0
    rho_mM = float(np.sqrt(1 + m["m_M"] / (lE + lI)) - 1) if m["stable_nyq"] and m["m_F"] > 0 else 0.0
    return dict(rho_sg=min(rho_sg, 0.999), rho_mM=min(rho_mM, 0.999), gamma=gam, **m, lamE=lE, lamI=lI)


# ============================================================================ region of attraction
def region(pl: Plant, variant: str = "popov_x", ratios=(1.0,), scales=None, d=None, gamma_frac: float = 0.1) -> dict:
    """Search box shape/scale; maximise the linearised pulse amplitude certified (Omega = {V <= 1}).

    The box is |dv| <= Rv, |dP| <= RP with RP = Rv * ratio * r0, r0 = |dP/dv| of the pulse direction.
    """
    popov, cross = VARIANTS[variant]
    d = pl.d_pulse if d is None else d
    r0 = abs(d[0]) / max(abs(d[1] - d[2]), 1e-30)
    if scales is None:
        scales = np.logspace(-2.5, 1.5, 13)            # Rv in mV
    best, tried = None, []
    for ratio in ratios:
        for Rv in scales:
            RP = Rv * ratio * r0
            al, mu = pl.box_sectors(Rv, RP)
            r = solve_lmi(pl, al, mu, popov=popov, cross=cross, box=(Rv, RP), d=d, gamma_frac=gamma_frac)
            tried.append(dict(ratio=float(ratio), Rv=float(Rv), RP=float(RP), ok=bool(r["ok"]),
                              u_lin=float(r.get("u_lin", 0.0)) if r["ok"] else 0.0))
            if r["ok"] and (best is None or r["u_lin"] > best["u_lin"]):
                best = r
    return dict(best=best, tried=tried, r0=float(r0), gamma_frac=gamma_frac)


# ============================================================================ simulation
def rhs_vec(X, t, p, uE=0.0):
    return mg.rhs(X, t, p, uE=uE)


def simulate(pl: Plant, X0: np.ndarray, T: float, dt: float = 1e-4, method: str = "rk4", every: int = 10):
    """Integrate many initial states X0 (6, N, absolute coordinates) at once. Returns (ts, Xs[k, 6, N])."""
    X = np.array(X0, float)
    t, p = pl.t, pl.p
    nstep = int(round(T / dt))
    out, ts = [X.copy()], [0.0]
    for k in range(1, nstep + 1):
        if method == "rk4":
            k1 = rhs_vec(X, t, p); k2 = rhs_vec(X + 0.5 * dt * k1, t, p)
            k3 = rhs_vec(X + 0.5 * dt * k2, t, p); k4 = rhs_vec(X + dt * k3, t, p)
            X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:                                            # forward Euler, as node.py
            X = X + dt * rhs_vec(X, t, p)
        if k % every == 0:
            out.append(X.copy()); ts.append(k * dt)
        if not np.all(np.isfinite(X)):
            break
    return np.array(ts), np.array(out)


def sample_omega(pl: Plant, cert: dict, n_bnd: int = 10, n_int: int = 6, seed: int = 0) -> tuple[np.ndarray, list]:
    """Deviation states in Omega = {V <= 1}: random boundary + interior points and adversarial points
    (extremes of dv and dP, +-pulse direction, slow eigenvector). Returns (X (6,N), labels)."""
    rng = np.random.default_rng(seed)
    P = cert["P"]
    w, Vv = np.linalg.eigh(P)
    Pmh = Vv @ np.diag(w ** -0.5) @ Vv.T
    dirs, labels = [], []
    for _ in range(n_bnd):
        u = rng.standard_normal(6); dirs.append(Pmh @ (u / np.linalg.norm(u))); labels.append("bnd")
    Pinv = np.linalg.inv(P)
    for i in (0, 1):
        c = pl.Cq[i]
        e = Pinv @ c / np.sqrt(c @ Pinv @ c)
        dirs += [e, -e]; labels += [f"qmax{i}+", f"qmax{i}-"]
    dp = pl.d_pulse / np.sqrt(pl.d_pulse @ P @ pl.d_pulse)
    dirs += [dp, -dp]; labels += ["pulse+", "pulse-"]
    ev, evec = np.linalg.eig(pl.Ac)
    j = int(np.argmax(ev.real))
    for vv, lab in ((evec[:, j].real, "slow_re"), (evec[:, j].imag, "slow_im")):
        if np.linalg.norm(vv) > 1e-12:
            dirs.append(vv / np.sqrt(vv @ P @ vv)); labels.append(lab)
    X = []
    for dvec in dirs:                                    # x'Px = 1; shrink to V = 1 (Popov term)
        lo, hi = 0.0, 1.0
        if V_of(pl, cert, dvec[:, None])[0] > 1:
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if V_of(pl, cert, (mid * dvec)[:, None])[0] <= 1:
                    lo = mid
                else:
                    hi = mid
            dvec = lo * dvec
        X.append(dvec * (1 - 1e-9))
    for _ in range(n_int):
        u = rng.standard_normal(6); u /= np.linalg.norm(u)
        r = rng.uniform() ** (1 / 6)
        X.append(r * 0.999 * Pmh @ u); labels.append("int")      # x'Px < 1 -> V may exceed 1 (Popov): fix
    X = np.array(X).T
    Vx = V_of(pl, cert, X)
    for j in np.where(Vx > 1)[0]:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if V_of(pl, cert, (mid * X[:, j])[:, None])[0] <= 1:
                lo = mid
            else:
                hi = mid
        X[:, j] *= lo
    return X, labels


def falsify(pl: Plant, cert: dict, T: float = 3.0, dt: float = 1e-4, method: str = "rk4", seed: int = 0,
            n_bnd: int = 10, n_int: int = 6, tol_rel: float = 1e-7) -> dict:
    """Simulate from initial states in Omega. A FALSE CERTIFICATE at an initial state means any of:
       (i) the trajectory leaves the box (|dv| > Rv or |dP| > RP) or becomes non-finite;
      (ii) V increases along the trajectory (beyond tol_rel * V(0), sampled every 1 ms);
     (iii) V(T) exceeds the certified exponential bound V(0) exp(-decay_rate T) (x 1.01);
      (iv) behavioural: the final deviation is not smaller than the initial one (divergence, or a sustained
           oscillation, or convergence to another state).
    (i)-(iii) are violations of the certificate's own claims; (iv) is the plan's definition."""
    X0, labels = sample_omega(pl, cert, n_bnd=n_bnd, n_int=n_int, seed=seed)
    ts, Xs = simulate(pl, pl.x[:, None] + X0, T, dt=dt, method=method)
    D = Xs - pl.x[None, :, None]
    nT, _, N = D.shape
    Vt = np.array([V_of(pl, cert, D[k]) for k in range(nT)])           # (nT, N)
    q = np.einsum("ij,kjn->kin", pl.Cq, D)
    Rv, RP = cert["box"]
    finite = np.all(np.isfinite(D), axis=(0, 1)) & (len(ts) == int(round(T / dt / 10)) + 1)
    left_box = (np.abs(q[:, 0]).max(0) > Rv * (1 + 1e-6)) | (np.abs(q[:, 1]).max(0) > RP * (1 + 1e-6))
    dV = np.diff(Vt, axis=0)
    V_incr = (dV > tol_rel * Vt[0][None, :]).any(0)
    bound = Vt[0] * np.exp(-cert["decay_rate"] * ts[-1]) * 1.01 + 1e-14
    V_bound_viol = Vt[-1] > bound
    n0 = np.linalg.norm(pl.Sinv @ D[0], axis=0)
    nT_ = np.linalg.norm(pl.Sinv @ D[-1], axis=0)
    behav = ~(nT_ < n0)
    false_any = (~finite) | left_box | V_incr | V_bound_viol | behav
    return dict(n=int(N), n_false=int(false_any.sum()), n_left_box=int(left_box.sum()), n_V_incr=int(V_incr.sum()),
                n_V_bound=int(V_bound_viol.sum()), n_behav=int(behav.sum()), n_nonfinite=int((~finite).sum()),
                V0_max=float(Vt[0].max()), VT_over_V0_max=float((Vt[-1] / np.maximum(Vt[0], 1e-300)).max()),
                labels_false=[labels[j] for j in np.where(false_any)[0]], T=T, dt=dt, method=method)


def other_equilibria_in_omega(pl: Plant, cert: dict) -> int:
    """Number of other fixed points inside Omega (any > 0 would itself be a false certificate)."""
    n = 0
    for x in mg.equilibria(pl.t, pl.p):
        dx = x - pl.x
        if np.linalg.norm(dx) < 1e-9:
            continue
        if V_of(pl, cert, dx[:, None])[0] <= 1:
            n += 1
    return n
