"""Step S1: symbolic and numerical verification of L(s), T(s), D(s) for the JR node as coded.

    cd <repo root> && PYTHONPATH=. .venv/bin/python -m syn_brain.paper.cdc_margins.theory.check_symbolic

Part A (sympy, fully symbolic): build the 6-state right-hand side exactly as in core/node.py
  (sub-step function `sub`: tanh bounds on all three firing-rate inputs, input k*u and tonic p
  added OUTSIDE the tanh of the E channel), linearise at a symbolic equilibrium, and verify
    - the Jacobian entries are A a sigma_P, A a sigma_E, B b sigma_I with the composite slopes
      sigma_P = beta'(S(v*)) S'(v*), sigma_E = beta'(c2 S(c1 P*)) c2 c1 S'(c1 P*),
      sigma_I = beta'(c4 S(c3 P*)) c4 c3 S'(c3 P*);
    - the input column is (0,0,0,0,A a k,0) independently of the equilibrium (no tanh slope);
    - det(sI - J) = D(s) / a^4 b^2 ... exactly D(s) (monic, degree 6);
    - gamma (E - I) transfer function = kappa a^2 (s+a)^2 (s+b)^2 / D(s), kappa = gamma k A / a;
    - 1 - L(s) = D(s) / ((s+a)^4 (s+b)^2) with L = lamE N_a^2 - lamI N_a N_b.
Part B (sympy): identifiability algebra used in the lemma of theory.txt
    - top three coefficients of D do not depend on (lamE, lamI); s^5 coefficient is 4a + 2b;
    - the (lamE, lamI) linear system has determinant a^6 b^2 (b^2 - a^2);
    - D(-a) D(-b) = -lamE lamI a^6 b^2 (a - b)^4 (coprimality condition);
    - at a = b only lamE - lamI enters D (the condition a != b is sharp).
Part C (numerical, at the three study points): equilibrium from the explainer, finite-difference
  Jacobian of a node.py-literal RHS, eigenvalues vs roots of D, lambda's vs regime_linear,
  frequency response C (sI-J)^-1 B vs T(jw), round-trip recovery of (kappa, a, b, lamE, lamI)
  from the coefficients of T, Jacobian rank of theta -> (kappa, a, b, lamE, lamI), margins.
Writes results/s1_check.json. Exit code 1 if any check fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
U_BOUND = 500.0
S2O = 5e-4
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"   [{detail}]" if detail else ""))
    if not ok:
        FAIL.append(name)
    return bool(ok)


# ============================================================================ Part A
def part_a():
    s = sp.symbols("s")
    a, b, A, B, c1, c2, c3, c4, k, U, vmax, r, v0, gam, p = sp.symbols(
        "a b A B c1 c2 c3 c4 k U vmax r v0 gamma p", positive=True)
    u = sp.symbols("u", real=True)
    P, E, I, Pv, Ev, Iv = X = sp.symbols("P E I Pv Ev Iv", real=True)
    S = lambda z: vmax / (1 + sp.exp(r * (v0 - z)))                     # noqa: E731
    # --- literal transcription of node.py `sub` (continuous time: (x_next - x)/DT)
    rP = U * sp.tanh(S(E - I) / U)
    rE = U * sp.tanh(c2 * S(c1 * P) / U) + (k * u + p)                 # uE = k*u + tonic, OUTSIDE tanh
    rI = U * sp.tanh(c4 * S(c3 * P) / U)
    f = sp.Matrix([Pv, Ev, Iv,
                   A * a * rP - 2 * a * Pv - a ** 2 * P,
                   A * a * rE - 2 * a * Ev - a ** 2 * E,
                   B * b * rI - 2 * b * Iv - b ** 2 * I])
    J = f.jacobian(X)
    Bu = f.diff(u)
    # composite local slopes at (P, E, I) (the equilibrium is left symbolic)
    z = sp.symbols("z", real=True)
    beta = lambda w: U * sp.tanh(w / U)                                  # noqa: E731
    sigP_e = sp.diff(beta(S(z)), z).subs(z, E - I)
    sigE_e = sp.diff(beta(c2 * S(c1 * z)), z).subs(z, P)
    sigI_e = sp.diff(beta(c4 * S(c3 * z)), z).subs(z, P)
    check("A1 J[3,1] = A a sigma_P (dPv'/dE)", sp.simplify(J[3, 1] - A * a * sigP_e) == 0)
    check("A1 J[3,2] = -A a sigma_P (dPv'/dI)", sp.simplify(J[3, 2] + A * a * sigP_e) == 0)
    check("A1 J[4,0] = A a sigma_E (dEv'/dP)", sp.simplify(J[4, 0] - A * a * sigE_e) == 0)
    check("A1 J[5,0] = B b sigma_I (dIv'/dP)", sp.simplify(J[5, 0] - B * b * sigI_e) == 0)
    check("A2 input column = (0,0,0,0,A a k,0), no tanh slope on the input",
          sp.simplify(Bu - sp.Matrix([0, 0, 0, 0, A * a * k, 0])) == sp.zeros(6, 1))
    # replace the slope expressions by symbols, keep everything else exact
    sP, sE, sI = sp.symbols("sigma_P sigma_E sigma_I", positive=True)
    Jl = sp.Matrix(6, 6, lambda i, j: 0)
    for i in range(3):
        Jl[i, i + 3] = 1
    Jl[3, 0], Jl[3, 3], Jl[3, 1], Jl[3, 2] = -a ** 2, -2 * a, A * a * sP, -A * a * sP
    Jl[4, 1], Jl[4, 4], Jl[4, 0] = -a ** 2, -2 * a, A * a * sE
    Jl[5, 2], Jl[5, 5], Jl[5, 0] = -b ** 2, -2 * b, B * b * sI
    same = all(sp.simplify(J[i, j] - Jl[i, j].subs({sP: sigP_e, sE: sigE_e, sI: sigI_e})) == 0
               for i in range(6) for j in range(6))
    check("A3 full 6x6 Jacobian equals the slope-parametrised Jacobian", same)
    lE, lI, kap = sp.symbols("lambda_E lambda_I kappa", positive=True)
    lam_sub = {sE: lE * a ** 2 / (A ** 2 * sP), sI: lI * a * b / (A * B * sP)}   # lamE=(A/a)^2 sP sE, lamI=(A/a)(B/b) sP sI
    D = sp.expand((s + a) ** 4 * (s + b) ** 2 - lE * a ** 4 * (s + b) ** 2 + lI * a ** 2 * b ** 2 * (s + a) ** 2)
    M = s * sp.eye(6) - Jl
    detM = sp.expand(M.det(method="berkowitz").subs(lam_sub))
    check("A4 det(sI - J) = D(s)", sp.simplify(detM - D) == 0)
    Cy = sp.Matrix([[0, gam, -gam, 0, 0, 0]])
    Bul = sp.Matrix([0, 0, 0, 0, A * a * k, 0])
    num = sp.expand((Cy * M.adjugate() * Bul)[0, 0].subs(lam_sub))
    T_formula_num = sp.expand((gam * k * A / a) * a ** 2 * (s + a) ** 2 * (s + b) ** 2)
    check("A5 numerator of C (sI-J)^-1 Bu = kappa a^2 (s+a)^2 (s+b)^2, kappa = gamma k A / a",
          sp.simplify(num - T_formula_num) == 0)
    Na, Nb = a ** 2 / (s + a) ** 2, b ** 2 / (s + b) ** 2
    L = lE * Na ** 2 - lI * Na * Nb
    check("A6 1 - L(s) = D(s) / ((s+a)^4 (s+b)^2)",
          sp.simplify((1 - L) - D / ((s + a) ** 4 * (s + b) ** 2)) == 0)
    T_loop = kap * Na / (1 - L)
    check("A7 kappa N_a / (1 - L) = kappa a^2 (s+a)^2 (s+b)^2 / D",
          sp.simplify(T_loop - kap * a ** 2 * (s + a) ** 2 * (s + b) ** 2 / D) == 0)
    return dict(s=s, a=a, b=b, lE=lE, lI=lI, D=D)


# ============================================================================ Part B
def part_b(sym):
    s, a, b, lE, lI, D = (sym[n] for n in ("s", "a", "b", "lE", "lI", "D"))
    Dp = sp.Poly(D, s)
    D0 = sp.Poly(sp.expand((s + a) ** 4 * (s + b) ** 2), s)
    co, co0 = Dp.all_coeffs(), D0.all_coeffs()
    check("B1 deg D = 6, monic", Dp.degree() == 6 and co[0] == 1)
    check("B2 coefficients of s^5, s^4, s^3 do not involve lambdas",
          all(sp.simplify(co[i] - co0[i]) == 0 for i in (1, 2, 3)))
    check("B3 s^5 coefficient = 4a + 2b", sp.simplify(co[1] - (4 * a + 2 * b)) == 0)
    R = sp.expand(D - D0.as_expr())                       # = -lE a^4 (s+b)^2 + lI a^2 b^2 (s+a)^2
    Rp = sp.Poly(R, s).all_coeffs()                       # [s^2, s^1, s^0]
    Mx = sp.Matrix([[sp.diff(Rp[0], lE), sp.diff(Rp[0], lI)], [sp.diff(Rp[2], lE), sp.diff(Rp[2], lI)]])
    det = sp.factor(Mx.det())
    check("B4 det of (lamE, lamI) system from s^2 and s^0 coefficients = a^6 b^2 (b^2 - a^2)",
          sp.simplify(det - a ** 6 * b ** 2 * (b ** 2 - a ** 2)) == 0, str(det))
    prod = sp.factor(D.subs(s, -a) * D.subs(s, -b))
    check("B5 D(-a) D(-b) = -lamE lamI a^6 b^2 (a-b)^4",
          sp.simplify(prod + lE * lI * a ** 6 * b ** 2 * (a - b) ** 4) == 0, str(prod))
    Dab = sp.factor(D.subs(b, a))
    check("B6 at a = b, D depends on lamE, lamI only through lamE - lamI",
          sp.simplify(sp.diff(Dab, lE) + sp.diff(Dab, lI)) == 0, str(Dab))
    # m_F = D(0) / (a^4 b^2)
    check("B7 D(0) = a^4 b^2 (1 - lamE + lamI) = a^4 b^2 m_F",
          sp.simplify(D.subs(s, 0) - a ** 4 * b ** 2 * (1 - lE + lI)) == 0)
    # pole-zero structure of S = 1/(1-L): zeros of 1 - L are roots of D
    return dict(det=str(det), resultant_like=str(prod))


# ============================================================================ Part C (numerical)
def S_(z, t):
    return t["vmax"] / (1 + np.exp(t["r"] * (t["v0"] - z)))


def dS_(z, t):
    q = S_(z, t)
    return t["r"] * q * (1 - q / t["vmax"])


def rhs_node(x, t, p, u=0.0):
    """Literal numpy copy of node.py `sub` divided by DT (input k*u + p outside the E tanh)."""
    P, E, I, Pv, Ev, Iv = x
    rP = U_BOUND * np.tanh(S_(E - I, t) / U_BOUND)
    rE = U_BOUND * np.tanh(t["c2"] * S_(t["c1"] * P, t) / U_BOUND) + (t["k"] * u + p)
    rI = U_BOUND * np.tanh(t["c4"] * S_(t["c3"] * P, t) / U_BOUND)
    a, b, A, B = t["a"], t["b"], t["A"], t["B"]
    return np.array([Pv, Ev, Iv, A * a * rP - 2 * a * Pv - a * a * P, A * a * rE - 2 * a * Ev - a * a * E,
                     B * b * rI - 2 * b * Iv - b * b * I])


def active_equilibrium(t, p):
    """Largest-v fixed point (same scalar root search as the explainer's `equilibria`, any theta)."""
    from scipy.optimize import brentq
    U = U_BOUND

    def EI(P):
        return (t["A"] / t["a"] * (U * np.tanh(t["c2"] * S_(t["c1"] * P, t) / U) + p),
                t["B"] / t["b"] * U * np.tanh(t["c4"] * S_(t["c3"] * P, t) / U))

    def g(P):
        E, I = EI(P)
        return t["A"] / t["a"] * U * np.tanh(S_(E - I, t) / U) - P
    Ps = np.linspace(0, t["A"] / t["a"] * t["vmax"] * 1.02, 6000)
    gs = g(Ps)
    roots = [brentq(g, Ps[i], Ps[i + 1], xtol=1e-14) for i in np.where(np.sign(gs[:-1]) != np.sign(gs[1:]))[0]]
    P = max(roots, key=lambda q: EI(q)[0] - EI(q)[1])
    E, I = EI(P)
    return np.array([P, E, I, 0.0, 0.0, 0.0])


def loop_quantities(t, p, gamma=1.0):
    x = active_equilibrium(t, p)
    P, E, I = x[:3]
    U = U_BOUND
    sech2 = lambda w: 1 / np.cosh(w / U) ** 2                             # noqa: E731
    sigP = sech2(S_(E - I, t)) * dS_(E - I, t)
    sigE = sech2(t["c2"] * S_(t["c1"] * P, t)) * t["c2"] * t["c1"] * dS_(t["c1"] * P, t)
    sigI = sech2(t["c4"] * S_(t["c3"] * P, t)) * t["c4"] * t["c3"] * dS_(t["c3"] * P, t)
    lamE = (t["A"] / t["a"]) ** 2 * sigP * sigE
    lamI = (t["A"] / t["a"]) * (t["B"] / t["b"]) * sigP * sigI
    kappa = gamma * S2O * t["k"] * t["A"] / t["a"]          # y in node units: gain * 5e-4 * (E - I)
    return dict(x=x, sigP=sigP, sigE=sigE, sigI=sigI, lamE=lamE, lamI=lamI, kappa=kappa, a=t["a"], b=t["b"])


def D_coeffs(a, b, lE, lI):
    base = np.polymul(np.poly([-a] * 4), np.poly([-b] * 2))
    corr = -lE * a ** 4 * np.poly([-b, -b]) + lI * a ** 2 * b ** 2 * np.poly([-a, -a])
    out = base.copy()
    out[-3:] += corr
    return out


def L_jw(w, a, b, lE, lI):
    s = 1j * np.asarray(w)
    Na, Nb = a ** 2 / (s + a) ** 2, b ** 2 / (s + b) ** 2
    return lE * Na ** 2 - lI * Na * Nb


def margins(a, b, lE, lI):
    from scipy.optimize import minimize_scalar
    mF = 1 - lE + lI
    w = np.concatenate([[0.0], np.logspace(-1, np.log10(2 * np.pi * 500), 20000)])
    g = np.abs(1 - L_jw(w, a, b, lE, lI))
    i = int(np.argmin(g))
    if 0 < i < len(w) - 1:
        rr = minimize_scalar(lambda q: abs(1 - L_jw(q, a, b, lE, lI)), bounds=(w[i - 1], w[i + 1]),
                             method="bounded", options={"xatol": 1e-10})
        wstar, mM = float(rr.x), float(rr.fun)
    else:
        wstar, mM = float(w[i]), float(g[i])
    return dict(m_F=float(mF), m_M=mM, w_star=wstar, f_star_Hz=wstar / (2 * np.pi))


def recover_from_T(num, den):
    """Invert T = num/den (den monic deg 6, num deg 4) -> (kappa, a, b, lamE, lamI), as in the lemma proof."""
    z = np.roots(num)
    zs = np.sort(-z.real)                       # double zeros at -a, -b
    cand = [zs[:2].mean(), zs[2:].mean()]
    c5 = den[1]
    # label: 4a + 2b = c5
    if abs(4 * cand[0] + 2 * cand[1] - c5) < abs(4 * cand[1] + 2 * cand[0] - c5):
        a, b = cand
    else:
        b, a = cand
    kappa = num[0] / a ** 2
    R = den - np.polymul(np.poly([-a] * 4), np.poly([-b] * 2))
    Mx = np.array([[-a ** 4, a ** 2 * b ** 2], [-a ** 4 * b ** 2, a ** 4 * b ** 2]])
    lE, lI = np.linalg.solve(Mx, np.array([R[-3], R[-1]]))
    return dict(kappa=kappa, a=a, b=b, lamE=lE, lamI=lI)


def part_c():
    from syn_brain.scripts import jr_parameters_explainer as X
    out = {}
    for name, (m, p) in X.STUDY_POINTS.items():
        t = X.ei_params(m)
        q = loop_quantities(t, p)
        x = q["x"]
        ref = X.regime_linear(m, p)
        eqs = X.equilibria(p, m)
        check(f"C1 [{name}] equilibrium matches explainer (|dv| < 1e-8)",
              abs((x[1] - x[2]) - ref["v"]) < 1e-8, f"v*={x[1] - x[2]:.6f}")
        check(f"C2 [{name}] lamE, lamI match regime_linear (rel 1e-6)",
              abs(q["lamE"] / ref["lamE"] - 1) < 1e-6 and abs(q["lamI"] / ref["lamI"] - 1) < 1e-6,
              f"lamE={q['lamE']:.6g}, lamI={q['lamI']:.6g}")
        # finite-difference Jacobian of the literal RHS
        J = np.zeros((6, 6))
        for j in range(6):
            dx = np.zeros(6); dx[j] = 1e-6 * max(1.0, abs(x[j]))
            J[:, j] = (rhs_node(x + dx, t, p) - rhs_node(x - dx, t, p)) / (2 * dx[j])
        Bu = (rhs_node(x, t, p, u=1e-3) - rhs_node(x, t, p, u=-1e-3)) / 2e-3
        check(f"C3 [{name}] input column = A a k e5 (rel 1e-8)",
              abs(Bu[4] / (t["A"] * t["a"] * t["k"]) - 1) < 1e-8 and np.abs(np.delete(Bu, 4)).max() == 0)
        dc = D_coeffs(q["a"], q["b"], q["lamE"], q["lamI"])
        ev = np.sort_complex(np.linalg.eigvals(J))
        rt = np.sort_complex(np.roots(dc))
        err = np.max(np.abs(ev - rt)) / np.max(np.abs(rt))
        # compare characteristic-polynomial coefficients (well conditioned); eigenvalues of a near-
        # quadruple root at -a (lamE ~ 0 at the E-dominant point) move like (FD error)^(1/4), so the
        # eigenvalue distance is reported but not tested.
        cp = np.poly(J)
        cerr = np.max(np.abs(cp - dc) / np.maximum(np.abs(dc), 1e-300))
        check(f"C4 [{name}] charpoly(J) = D(s) coefficientwise (rel 1e-6)", cerr < 1e-6,
              f"coef rel err {cerr:.1e}; eig-vs-root rel dist {err:.1e}")
        C = np.array([0, 1, -1, 0, 0, 0.0]) * S2O
        Bv = np.zeros(6); Bv[4] = t["A"] * t["a"] * t["k"]
        ws = 2 * np.pi * np.array([0.0, 1, 5, 10, 20, 50, 200])
        Gss = np.array([C @ np.linalg.solve(1j * w * np.eye(6) - J, Bv) for w in ws])
        Ta = q["kappa"] * q["a"] ** 2 * np.polyval(np.polymul(np.poly([-q['a']] * 2), np.poly([-q['b']] * 2)), 1j * ws) \
            / np.polyval(dc, 1j * ws)
        e2 = np.max(np.abs(Gss - Ta) / np.abs(Ta))
        check(f"C5 [{name}] C(jwI-J)^-1 B = T(jw) at 7 frequencies (rel 1e-6)", e2 < 1e-6, f"rel err {e2:.1e}")
        # round-trip identifiability
        num = q["kappa"] * q["a"] ** 2 * np.polymul(np.poly([-q['a']] * 2), np.poly([-q['b']] * 2))
        rec = recover_from_T(num, dc)
        rerr = {n: abs(rec[n] / q[n] - 1) for n in ("kappa", "a", "b", "lamE", "lamI")}
        check(f"C6 [{name}] (kappa,a,b,lamE,lamI) recovered from T coefficients (rel 1e-5)",
              max(rerr.values()) < 1e-5, ", ".join(f"{n} {v:.0e}" for n, v in rerr.items()))
        # near pole-zero cancellation: |D(-a)| relative to the size of D's coefficients at that scale
        Dm_a = abs(np.polyval(dc, -q["a"])) / (q["a"] ** 4 * (q["a"] - q["b"]) ** 2)
        Dm_b = abs(np.polyval(dc, -q["b"])) / (q["a"] ** 2 * q["b"] ** 2 * (q["a"] - q["b"]) ** 2)
        # margins
        mg = margins(q["a"], q["b"], q["lamE"], q["lamI"])
        stable = bool(np.max(ev.real) < 0)
        check(f"C7 [{name}] m_M <= min(1, |m_F|) and stable <-> (m_F > 0, m_M > 0 on stable branch)",
              mg["m_M"] <= min(1.0, abs(mg["m_F"])) + 1e-12 and stable == (mg["m_F"] > 0 and mg["m_M"] > 0),
              f"m_F={mg['m_F']:.4f}, m_M={mg['m_M']:.4f}, f*={mg['f_star_Hz']:.2f} Hz")
        lead = ev[np.argmax(ev.real)]
        # Jacobian rank of theta -> (kappa, a, b, lamE, lamI), with the equilibrium recomputed
        names = ["a", "b", "c1", "c2", "c3", "c4", "k", "A", "B", "v0", "r", "vmax"]
        h = 1e-5

        def phi(tt):
            qq = loop_quantities(tt, p)
            return np.log([qq["kappa"], qq["a"], qq["b"], qq["lamE"], qq["lamI"]])
        Jt = []
        for n in names:
            tp, tm = dict(t), dict(t)
            tp[n] *= np.exp(h); tm[n] *= np.exp(-h)
            Jt.append((phi(tp) - phi(tm)) / (2 * h))
        Jt = np.array(Jt).T                                        # 5 x 12 (log-log)
        sv7 = np.linalg.svd(Jt[:, :7], compute_uv=False)
        sv12 = np.linalg.svd(Jt, compute_uv=False)
        rank7 = int(np.sum(sv7 > 1e-6 * sv7[0]))
        check(f"C8 [{name}] rank d(kappa,a,b,lamE,lamI)/d(7 fitted log-params) = 5 (null space dim 2)", rank7 == 5,
              "sv=" + ", ".join(f"{v:.2e}" for v in sv7))
        out[name] = dict(m=m, p=p, v_star=float(x[1] - x[2]), P_star=float(x[0]),
                         sigma_P=float(q["sigP"]), sigma_E=float(q["sigE"]), sigma_I=float(q["sigI"]),
                         lamE=float(q["lamE"]), lamI=float(q["lamI"]), a=t["a"], b=t["b"],
                         kappa_per_unit_gain=float(q["kappa"]), **mg, stable=stable,
                         lead_eig_re=float(lead.real), lead_eig_f_Hz=float(abs(lead.imag) / (2 * np.pi)),
                         poles=[[float(z.real), float(z.imag)] for z in rt],
                         rel_D_minus_a=float(Dm_a), rel_D_minus_b=float(Dm_b),
                         sv_theta7=[float(v) for v in sv7], sv_theta12=[float(v) for v in sv12],
                         rel_err_eig_vs_D=float(err), rel_err_charpoly=float(cerr), rel_err_T=float(e2),
                         euler_shift_lead_re=float(abs(lead.imag) ** 2 * 1e-4 / 2))
    return out


def main():
    print("== Part A: symbolic linearisation"); sym = part_a()
    print("== Part B: identifiability algebra"); pb = part_b(sym)
    print("== Part C: numerical checks at the study points"); pc = part_c()
    RES.mkdir(parents=True, exist_ok=True)
    out = dict(step="S1", part_b=pb, study_points=pc, failed=FAIL,
               notes=("kappa_per_unit_gain = 5e-4 * k * A / a, i.e. kappa for readout gain ||lm|| = 1; "
                      "multiply by the parcel's leadfield norm for EEG microvolts. "
                      "rel_D_minus_a = |D(-a)| / (a^4 (a-b)^2) = lamE (near-cancellation index at s=-a); "
                      "rel_D_minus_b = lamI."))
    json.dump(out, open(RES / "s1_check.json", "w"), indent=1)
    print(f"\nwrote {RES / 's1_check.json'};  {len(FAIL)} failed checks")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
