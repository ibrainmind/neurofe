"""Reviewer independent check of S2(a): explainer's own RHS (independent code), Radau integrator,
T(s) built from state space of the FD Jacobian (not from margins.T_E), plus check against margins.T_E."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import ss2tf, lsim, StateSpace
from scipy.linalg import expm
from syn_brain.scripts import jr_parameters_explainer as X
from syn_brain.paper.cdc_margins.code import margins as M

def jac(f, x, h=1e-6):
    J = np.zeros((6, 6))
    for j in range(6):
        d = np.zeros(6); d[j] = h * max(1, abs(x[j])); J[:, j] = (f(x + d) - f(x - d)) / (2 * d[j])
    return J

for name, (m, p) in X.STUDY_POINTS.items():
    t = X.ei_params(m)
    eq = max(X.equilibria(p, m), key=lambda e: e["v"])
    x0 = np.array([eq["P"], eq["E"], eq["I"], 0, 0, 0.])
    k = t["k"]
    J = jac(lambda x: X._rhs(x, t, p), x0)
    B = (X._rhs(x0, t, p + k) - X._rhs(x0, t, p - k)) / 2      # input column for u (p enters like k*u)
    C = 5e-4 * np.array([0, 1, -1, 0, 0, 0.])
    dt = 1e-4; N = 3000
    # exact ZOH 10 ms box per unit u
    n = 6; Mx = np.zeros((7, 7)); Mx[:6, :6] = J * dt; Mx[:6, 6] = B * dt; E = expm(Mx)
    Ad, Bd = E[:6, :6], E[:6, 6]
    z = np.zeros(6); yT = [0.0]
    for i in range(N):
        z = Ad @ z + Bd * (1.0 if i < 100 else 0.0); yT.append(C @ z)
    yT = np.array(yT)
    ts = np.arange(N + 1) * dt
    def run(amp):
        f1 = lambda _, x: X._rhs(x, t, p + k * amp); f0 = lambda _, x: X._rhs(x, t, p)
        s1 = solve_ivp(f1, (0, 0.01), x0, method="Radau", rtol=1e-10, atol=1e-12, t_eval=ts[:101])
        s2 = solve_ivp(f0, (0.01, 0.3), s1.y[:, -1], method="Radau", rtol=1e-10, atol=1e-12, t_eval=ts[100:])
        Y = np.concatenate([s1.y, s2.y[:, 1:]], 1); return 5e-4 * (Y[1] - Y[2])
    y_one = (run(0.5) - run(0.0)) / 0.5          # one-sided (no quadratic cancellation): stricter
    y_cd = (run(0.5) - run(-0.5)) / 1.0
    e1 = np.linalg.norm(y_one - yT) / np.linalg.norm(yT); e2 = np.linalg.norm(y_cd - yT) / np.linalg.norm(yT)
    # margins.T_E vs state-space T
    q = M.loop(M.theta_for(m), M.active_equilibrium(M.theta_for(m), p))
    num, den = M.T_E(q)
    w = 2 * np.pi * np.array([0, 1, 5, 10, 30, 100.])
    G = np.array([C @ np.linalg.solve(1j * ww * np.eye(6) - J, B) for ww in w])
    eT = np.max(np.abs(G - np.polyval(num, 1j * w) / np.polyval(den, 1j * w)) / np.abs(G))
    # actual SP1000 amplitude: nonlinearity of the real TMS pulse (information for later steps)
    y1000 = (run(1000.0) - run(0.0)) / 1000.0
    e1000 = np.linalg.norm(y1000 - yT) / np.linalg.norm(yT)
    # D roots vs eigenvalues
    r = np.sort_complex(np.roots(den)); ev = np.sort_complex(np.linalg.eigvals(J))
    print(f"{name}: one-sided {e1:.2e}  central {e2:.2e}  T_E vs SS {eT:.1e}  roots-eigs {np.max(np.abs(r-ev)):.1e}  "
          f"SP1000-amplitude vs T {e1000:.3f}  explainer stable {eq['stable']}")
