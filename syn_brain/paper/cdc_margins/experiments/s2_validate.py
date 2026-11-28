"""Step S2: numerical core + validation for the CDC margins paper.

    cd <repo root> && PYTHONPATH=. .venv/bin/python -m syn_brain.paper.cdc_margins.experiments.s2_validate [part ...]

Parts (each saves results/s2_<part>.json and can be run separately; `figures` reads the JSONs):
  impulse     pass criterion (a): small-pulse response of an independent fine integrator
              (scipy solve_ivp DOP853, rtol 1e-8, continuous RHS, started at the exact equilibrium,
              central difference +-eps to cancel the quadratic term) vs the exact response of T(s);
              10 ms boxcar (TMS pulse shape) AND a 0.1 ms near-impulse vs the impulse response h(t).
              Also: node.py (forward Euler, dt 0.1 ms) reported separately, with its sample/time
              convention made explicit, and the to_i = 0.5 (EI1000) two-channel prediction.
  grid        pass criterion (b): (m, p) grid, every equilibrium; margin-based stability
              (m_F > 0 and Nyquist winding Z = 0; signed m_M) vs eigenvalues of the finite-difference
              Jacobian of the literal RHS.
  boundaries  pass criterion (c): every fold / Hopf boundary of the explainer's stability map
              (scripts/jr_parameters_explainer.py fig_stability_map rule and grid) is located by
              bisection along the grid edge; m_M of the stable equilibrium that loses stability is
              evaluated as the boundary is approached.
  theory      addenda carried forward from S1: T_I(s) for the I-channel input vs state space;
              null-space vectors of d log eta / d log theta_7.
  figures     s2_impulse.png, s2_margin_maps.png, s2_boundaries.png, s2_nyquist.png (+ captions).
Default: all parts in order.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from syn_brain.paper.cdc_margins.code import margins as M

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

# ---- fixed settings (set before results)
T_END = 0.300           # s, comparison window after pulse onset (criterion (a))
DT_CMP = 1e-4           # s, comparison grid for the solve_ivp teacher
EPS = 0.5               # u units (SP1000 has amplitude 1000); central difference +-EPS
EPS_LIN = 2.0           # second amplitude for the linearity check
RTOL, ATOL = 1e-8, 1e-12
TOL_A = 0.05            # criterion (a): relative L2 error < 5%
TOL_B = 0.99            # criterion (b): >= 99% agreement
MM_ZERO = 1e-3          # criterion (c) operationalisation, fixed before results: m_M at the
                        # bisected boundary (segment tolerance 1e-10 of a cell) below 1e-3
GRID_M = np.exp(np.linspace(np.log(1 / 3), np.log(3), 49))      # explainer grid (25) is every 2nd
GRID_P = np.arange(0, 285, 3.75)                                 # explainer grid (7.5) is every 2nd


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def save(name, obj):
    obj = dict(obj, _meta=dict(git=git_hash(), time=time.strftime("%Y-%m-%d %H:%M:%S"), script=__file__))
    (RES / f"s2_{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"wrote results/s2_{name}.json")


def rel_l2(y, yref):
    return float(np.linalg.norm(y - yref) / np.linalg.norm(yref))


# ============================================================================ (a) impulse
def ivp_pulse(t, p, x0, amp, width, to_i=0.0):
    """y(t) = 5e-4 (E - I) on the DT_CMP grid over [0, T_END]; boxcar of height amp (u units) on [0, width)."""
    k = t["k"]
    ts1 = np.arange(0, int(round(width / DT_CMP)) + 1) * DT_CMP
    ts2 = np.arange(int(round(width / DT_CMP)), int(round(T_END / DT_CMP)) + 1) * DT_CMP
    f_on = lambda _, x: M.rhs(x, t, p, uE=k * amp, uI=to_i * k * amp)    # noqa: E731
    f_off = lambda _, x: M.rhs(x, t, p)                                  # noqa: E731
    s1 = solve_ivp(f_on, (0, width), x0, method="DOP853", rtol=RTOL, atol=ATOL, t_eval=ts1)
    s2 = solve_ivp(f_off, (width, T_END), s1.y[:, -1], method="DOP853", rtol=RTOL, atol=ATOL, t_eval=ts2)
    Y = np.concatenate([s1.y, s2.y[:, 1:]], axis=1)
    return np.concatenate([ts1, ts2[1:]]), M.S2O * (Y[1] - Y[2])


def ivp_linear(t, p, x0, eps, width, to_i=0.0):
    _, yp = ivp_pulse(t, p, x0, +eps, width, to_i)
    ts, ym = ivp_pulse(t, p, x0, -eps, width, to_i)
    return ts, (yp - ym) / (2 * eps)                     # per unit u


def node_euler(m, p, eps, T=420):
    """node.py (torch, forward Euler 0.1 ms) central-difference response; sample j = state at END of ms j."""
    import torch
    from syn_brain.core import node
    th = {n: torch.tensor([v], dtype=torch.float64) for n, v in M.theta_for(m).items()}
    rows = [node.Stim("p", ((node.ONSET, 10, +eps),), tonic=p), node.Stim("m", ((node.ONSET, 10, -eps),), tonic=p),
            node.Stim("0", ((node.ONSET, 10, 0.0),), tonic=p)]
    y = node.simulate_rows(th, [0, 0, 0], rows, T=T).numpy()
    resp = (y[0] - y[1]) / (2 * eps)
    return resp, y[2]


def euler_linear_prediction(t, x, p, n_ms):
    """Discrete-time linearisation of node.py's Euler map, x+ = (I + dt J) x + dt B u, 10 sub-steps per ms."""
    J = M.jacobian_analytic(t, x)
    BE, _ = M.input_columns(t)
    Ad = np.eye(6) + 1e-4 * J
    C = M.output_row()
    z = np.zeros(6); out = []
    for ms in range(n_ms):
        u = 1.0 if ms < 10 else 0.0
        for _ in range(10):
            z = Ad @ z + 1e-4 * BE * u
        out.append(C @ z)
    return np.array(out)                 # sample i = end of ms i after onset


def part_impulse():
    from syn_brain.core import node
    out = {}
    for name, (m, p) in M.STUDY_POINTS.items():
        t = M.theta_for(m)
        x0 = M.active_equilibrium(t, p)
        q = M.loop(t, x0)
        num, den = M.T_E(q)
        # --- 10 ms boxcar
        tt, yT = M.pulse_response(num, den, T_END, DT_CMP, 0.010)
        ts, ysim = ivp_linear(t, p, x0, EPS, 0.010)
        _, ysim2 = ivp_linear(t, p, x0, EPS_LIN, 0.010)
        assert np.allclose(ts, tt)
        e_box = rel_l2(ysim, yT)
        e_lin = rel_l2(ysim2, ysim)
        # --- 0.1 ms near-impulse vs h(t)
        _, h = M.impulse_response(num, den, T_END, DT_CMP)
        _, yimp = ivp_linear(t, p, x0, EPS * 100, DT_CMP)       # same charge as the boxcar
        e_imp = rel_l2(yimp / DT_CMP, h)
        # exact LTI response to the same 0.1 ms pulse (separates width effect from model error)
        _, yT01 = M.pulse_response(num, den, T_END, DT_CMP, DT_CMP)
        e_imp_exact = rel_l2(yimp, yT01)
        # --- to_i = 0.5 (EI1000 routing): prediction T_E + 0.5 T_I
        numI, _ = M.T_I(q)
        _, yTI = M.pulse_response(numI, den, T_END, DT_CMP, 0.010)
        _, yei = ivp_linear(t, p, x0, EPS, 0.010, to_i=0.5)
        e_ei = rel_l2(yei, yT + 0.5 * yTI)
        # --- node.py Euler (reported separately; not the criterion)
        resp, base = node_euler(m, p, EPS)
        n_ms = 300
        seg = resp[node.ONSET:node.ONSET + n_ms]                 # samples ONSET..ONSET+299
        yT_ms = yT[::10]                                         # T pulse response at 0, 1, ..., 300 ms
        e_node = rel_l2(seg, yT_ms[1:n_ms + 1])                  # sample ONSET+i = end of ms i -> t = i+1 ms
        e_node_mis = rel_l2(seg, yT_ms[0:n_ms])                  # off-by-one alignment (wrong)
        ye = euler_linear_prediction(t, x0, p, n_ms)
        e_node_vs_euler_lin = rel_l2(seg, ye)
        e_euler_lin_vs_T = rel_l2(ye, yT_ms[1:n_ms + 1])
        # settled state check (node.py settles from zero for 1500 ms; must land on the active state)
        x_settle = node_settle_v(m, p)
        out[name] = dict(m=m, p=p, v_star=float(x0[1] - x0[2]), **{k_: q[k_] for k_ in ("lamE", "lamI", "kappa")},
                         relL2_box10ms=e_box, relL2_impulse_vs_h=e_imp, relL2_impulse_vs_exact01ms=e_imp_exact,
                         linearity_eps_vs_4eps=e_lin, relL2_toi05=e_ei,
                         node_euler=dict(relL2_vs_T_aligned=e_node, relL2_vs_T_offbyone=e_node_mis,
                                         relL2_vs_euler_linearisation=e_node_vs_euler_lin,
                                         relL2_euler_linearisation_vs_T=e_euler_lin_vs_T,
                                         settled_v=x_settle, settled_v_minus_vstar=x_settle - float(x0[1] - x0[2])),
                         pass_a=bool(e_box < TOL_A and e_imp < TOL_A),
                         traces=dict(t_ms=(tt * 1e3)[::5].tolist(), T_box=yT[::5].tolist(), ivp_box=ysim[::5].tolist(),
                                     h=h[::5].tolist(), ivp_imp=(yimp / DT_CMP)[::5].tolist(),
                                     node_t_ms=list(range(1, n_ms + 1)), node_box=seg.tolist()))
        print(f"[{name}] box {e_box:.2e}  impulse {e_imp:.2e}  lin {e_lin:.1e}  toi {e_ei:.1e}  "
              f"node aligned {e_node:.3f} offby1 {e_node_mis:.3f} node-vs-eulerlin {e_node_vs_euler_lin:.1e}")
    save("impulse", dict(settings=dict(T_END=T_END, DT_CMP=DT_CMP, EPS=EPS, EPS_LIN=EPS_LIN, RTOL=RTOL, ATOL=ATOL,
                                       method="DOP853, piecewise across the pulse edge, x0 = exact equilibrium",
                                       metric="||y_sim - y_T||_2 / ||y_T||_2 on the 0.1 ms grid over [0, 300] ms after onset",
                                       node_convention="node.py sample j = state at the end of ms j (time j+1 ms); "
                                                       "pulse on samples ONSET..ONSET+9 = [0, 10) ms"),
                         points=out, pass_a=all(v["pass_a"] for v in out.values())))


def node_settle_v(m, p):
    from syn_brain.core import node
    import torch
    th = {n: torch.tensor([v], dtype=torch.float64) for n, v in M.theta_for(m).items()}
    # E - I right before the pulse: simulate a no-pulse window and read the raw (non-baseline-corrected) level
    # via the Euler fixed point: run the same settle in numpy (identical update) to get the state
    t = M.theta_for(m)
    x = np.zeros(6)
    for _ in range(node.SETTLE_MS_DEFAULT * node.HIDDEN):
        x = x + node.DT * M.rhs(x, t, p)
    return float(x[1] - x[2])


# ============================================================================ (b) grid
def _grid_worker(args):
    i, j, m, p = args
    return i, j, M.analyse_point(m, p)


def part_grid():
    jobs = [(i, j, m, p) for i, m in enumerate(GRID_M) for j, p in enumerate(GRID_P)]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(_grid_worker, jobs, chunksize=32)
    print(f"grid: {len(jobs)} points in {time.time() - t0:.1f} s")
    nm, npp = len(GRID_M), len(GRID_P)
    eqs = [[None] * npp for _ in range(nm)]
    for i, j, r in res:
        eqs[i][j] = r
    # active branch (largest v) labels
    act_eig = np.array([[eqs[i][j][-1]["stable_eig"] for j in range(npp)] for i in range(nm)])
    act_mar = np.array([[eqs[i][j][-1]["m_F"] > 0 and eqs[i][j][-1]["Z_nyq"] == 0 for j in range(npp)] for i in range(nm)])
    act_lit = np.array([[eqs[i][j][-1]["m_F"] > 0 and eqs[i][j][-1]["m_M"] > 0 for j in range(npp)] for i in range(nm)])
    # all-equilibria labels: tuple of stabilities (sorted by v)
    all_eig = [[tuple(e["stable_eig"] for e in eqs[i][j]) for j in range(npp)] for i in range(nm)]
    all_mar = [[tuple(e["m_F"] > 0 and e["Z_nyq"] == 0 for e in eqs[i][j]) for j in range(npp)] for i in range(nm)]

    def near_boundary(lab, i, j):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                if 0 <= ii < nm and 0 <= jj < npp and lab[ii][jj] != lab[i][j]:
                    return True
        return False

    dis_act = [(i, j) for i in range(nm) for j in range(npp) if act_eig[i, j] != act_mar[i, j]]
    dis_all = [(i, j) for i in range(nm) for j in range(npp) if all_eig[i][j] != all_mar[i][j]]
    dis_lit = int((act_eig != act_lit).sum())
    n_eq_tot = sum(len(eqs[i][j]) for i in range(nm) for j in range(npp))
    n_eq_dis = sum(sum(a != b for a, b in zip(all_eig[i][j], all_mar[i][j])) for i in range(nm) for j in range(npp))
    nec_viol = sum(1 for i in range(nm) for j in range(npp) for e in eqs[i][j] if e["stable_eig"] and e["m_F"] <= 0)
    bound_viol = sum(1 for i in range(nm) for j in range(npp) for e in eqs[i][j]
                     if e["m_M"] > min(1.0, abs(e["m_F"])) + 1e-9)
    zres = max(e["Z_nyq_residual"] for i in range(nm) for j in range(npp) for e in eqs[i][j])
    N = nm * npp
    summary = dict(
        n_points=N, n_equilibria=n_eq_tot,
        active_branch=dict(agree_frac=1 - len(dis_act) / N, n_disagree=len(dis_act),
                           disagree_all_near_boundary=all(near_boundary(act_eig.tolist(), i, j) for i, j in dis_act),
                           disagreements=[dict(m=float(GRID_M[i]), p=float(GRID_P[j]), **eqs[i][j][-1]) for i, j in dis_act]),
        all_equilibria=dict(agree_frac_points=1 - len(dis_all) / N, agree_frac_equilibria=1 - n_eq_dis / n_eq_tot,
                            n_points_disagree=len(dis_all),
                            disagree_all_near_boundary=all(near_boundary(all_eig, i, j) for i, j in dis_all)),
        literal_mF_and_mM_positive=dict(agree_frac=1 - dis_lit / N, n_disagree=dis_lit,
                                        note="'m_F > 0 and m_M > 0' without the winding number; m_M > 0 holds almost "
                                             "everywhere (also at unstable equilibria), see theory.txt F3"),
        necessity_mF_violations=nec_viol, mM_le_min1_absmF_violations=bound_viol, max_Z_residual=zres,
        n_active_stable=int(act_eig.sum()), n_active_unstable=int((~act_eig).sum()),
    )
    summary["pass_b"] = bool(summary["active_branch"]["agree_frac"] >= TOL_B and summary["active_branch"]["disagree_all_near_boundary"]
                             and summary["all_equilibria"]["agree_frac_points"] >= TOL_B
                             and summary["all_equilibria"]["disagree_all_near_boundary"])
    print(json.dumps({k: v for k, v in summary.items() if k != "active_branch"}, indent=1, default=str))
    print("active:", {k: v for k, v in summary["active_branch"].items() if k != "disagreements"})
    save("grid", dict(grid_m=GRID_M.tolist(), grid_p=GRID_P.tolist(), equilibria=eqs, summary=summary,
                      settings=dict(stability_by_margins="m_F > 0 and Z_nyq == 0 (Nyquist winding of 1 - L(jw), "
                                                         "30k-point log grid 0.01 rad/s - 2 pi kHz)",
                                    stability_by_eigs="max Re eig of the central-FD Jacobian of the literal RHS < 0",
                                    near_boundary="Chebyshev distance 1 to a grid point with a different eigen label")))


# ============================================================================ (c) boundaries
def explainer_map():
    """The explainer's stability map, recomputed with its own `equilibria` and classification rule."""
    from syn_brain.scripts import jr_parameters_explainer as X
    ms = np.exp(np.linspace(np.log(1 / 3), np.log(3), 25))
    ps = np.arange(0, 285, 7.5)
    cls = np.zeros((len(ms), len(ps)), int)
    for i, m in enumerate(ms):
        for j, p_ in enumerate(ps):
            eq = X.equilibria(p_, m)
            st = [e for e in eq if e["stable"]]
            if not st:
                c = 4
            elif len(st) >= 2:
                c = 1
            elif st[0]["v"] >= 2.5:
                c = 3 if st[0]["re_euler"] > 0 else 2
            else:
                c = 0
            cls[i, j] = c
    return ms, ps, cls


def signature(m, p):
    eqs = M.analyse_point(m, p)
    return (len(eqs), sum(e["stable_eig"] for e in eqs)), eqs


def min_stable_mM(eqs):
    st = [e["m_M"] for e in eqs if e["stable_eig"]]
    return min(st) if st else np.nan


def part_boundaries():
    ms, ps, cls = explainer_map()
    CLASS = ["quiet", "bistable", "active", "active_euler_osc", "oscillation"]
    edges = []
    for i in range(len(ms)):
        for j in range(len(ps)):
            for di, dj in ((0, 1), (1, 0)):
                ii, jj = i + di, j + dj
                if ii < len(ms) and jj < len(ps) and cls[i, j] != cls[ii, jj]:
                    edges.append((i, j, ii, jj))
    print(f"explainer map: {len(edges)} class edges")
    out = []
    for (i, j, ii, jj) in edges:
        lm0, lm1, p0, p1 = np.log(ms[i]), np.log(ms[ii]), ps[j], ps[jj]
        pt = lambda s: (float(np.exp(lm0 + s * (lm1 - lm0))), float(p0 + s * (p1 - p0)))   # noqa: E731
        ss = np.linspace(0, 1, 41)
        sigs = [signature(*pt(s))[0] for s in ss]
        changes = [k for k in range(40) if sigs[k] != sigs[k + 1]]
        rec = dict(cell_a=dict(m=float(ms[i]), p=float(ps[j]), cls=CLASS[cls[i, j]]),
                   cell_b=dict(m=float(ms[ii]), p=float(ps[jj]), cls=CLASS[cls[ii, jj]]),
                   direction="p" if di_dj(i, ii) else "m", bifurcations=[])
        for k in changes:
            lo, hi = ss[k], ss[k + 1]
            slo = sigs[k]
            while hi - lo > 1e-10:
                mid = 0.5 * (lo + hi)
                if signature(*pt(mid))[0] == slo:
                    lo = mid
                else:
                    hi = mid
            sig_lo, eq_lo = signature(*pt(lo))
            sig_hi, eq_hi = signature(*pt(hi))
            kind = "fold" if sig_lo[0] != sig_hi[0] else "hopf_or_real_crossing"
            # critical equilibrium: at a fold, the colliding pair (side with more equilibria; whatever their
            # stability: a fold can create a saddle + unstable pair without any stable state losing stability);
            # at a Hopf / real crossing, the equilibrium that is stable on one side.
            if kind == "fold":
                side = lo if sig_lo[0] > sig_hi[0] else hi
                crit_fn = lambda eqs_: min(e["m_M"] for e in eqs_)                        # noqa: E731
                crit_pool = eq_lo if side == lo else eq_hi
            else:
                side = lo if sig_lo[1] > sig_hi[1] else hi
                crit_fn = min_stable_mM
                crit_pool = [e for e in (eq_lo if side == lo else eq_hi) if e["stable_eig"]]
            mm = float(crit_fn(eq_lo if side == lo else eq_hi))
            mm_stable = float(np.nanmin([min_stable_mM(eq_lo), min_stable_mM(eq_hi)]))
            sgn = -1 if side == lo else 1
            ds = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
            appr = []
            for d in ds:
                s_ = side + sgn * d
                if 0 <= s_ <= 1:
                    _, e_ = signature(*pt(s_))
                    appr.append([d, float(crit_fn(e_))])
            ce = min(crit_pool, key=lambda e: e["m_M"]) if crit_pool else {}
            stable_lost = bool(sig_lo[1] != sig_hi[1])
            rec["bifurcations"].append(dict(s=float(0.5 * (lo + hi)), m=pt(0.5 * (lo + hi))[0], p=pt(0.5 * (lo + hi))[1],
                                            sig_lo=list(sig_lo), sig_hi=list(sig_hi), kind=kind,
                                            mM_at_boundary=float(mm), mM_min_stable_eq=mm_stable,
                                            stable_count_changes=stable_lost,
                                            mF_crit=ce.get("m_F"), f_star_crit=ce.get("f_star_Hz"),
                                            approach=appr, mM_zero=bool(mm < MM_ZERO)))
        # grid-level: min m_M over stable equilibria at the two cells
        rec["mM_cells"] = [float(min_stable_mM(signature(ms[i], ps[j])[1])), float(min_stable_mM(signature(ms[ii], ps[jj])[1]))]
        rec["is_bifurcation_edge"] = bool(changes)
        out.append(rec)
    bif_edges = [r for r in out if r["is_bifurcation_edge"]]
    non_bif = [r for r in out if not r["is_bifurcation_edge"]]
    pass_c = all(all(b["mM_zero"] for b in r["bifurcations"]) for r in bif_edges)
    types = {}
    for r in out:
        key = "|".join(sorted([r["cell_a"]["cls"], r["cell_b"]["cls"]])) + (" (bif)" if r["is_bifurcation_edge"] else " (no bif)")
        types[key] = types.get(key, 0) + 1
    mx = max((b["mM_at_boundary"] for r in bif_edges for b in r["bifurcations"]), default=np.nan)
    allb = [b for r in bif_edges for b in r["bifurcations"]]
    kinds = dict(n_located=len(allb), n_fold=sum(b["kind"] == "fold" for b in allb),
                 n_hopf=sum(b["kind"] != "fold" for b in allb),
                 n_fold_no_stable_state_lost=sum(b["kind"] == "fold" and not b["stable_count_changes"] for b in allb),
                 max_mM_fold=float(max((b["mM_at_boundary"] for b in allb if b["kind"] == "fold"), default=np.nan)),
                 max_mM_hopf=float(max((b["mM_at_boundary"] for b in allb if b["kind"] != "fold"), default=np.nan)),
                 range_mF_at_hopf=[float(min(b["mF_crit"] for b in allb if b["kind"] != "fold")),
                                   float(max(b["mF_crit"] for b in allb if b["kind"] != "fold"))],
                 range_fstar_at_hopf_Hz=[float(min(b["f_star_crit"] for b in allb if b["kind"] != "fold")),
                                         float(max(b["f_star_crit"] for b in allb if b["kind"] != "fold"))])
    summary = dict(n_edges=len(out), n_bifurcation_edges=len(bif_edges), n_non_bifurcation_edges=len(non_bif), **kinds,
                   edge_types=types, max_mM_at_located_boundary=float(mx), MM_ZERO=MM_ZERO, pass_c=bool(pass_c),
                   non_bifurcation_edge_mM_cells=[r["mM_cells"] + [r["cell_a"]["cls"], r["cell_b"]["cls"]] for r in non_bif])
    print(json.dumps(summary, indent=1, default=str))
    save("boundaries", dict(explainer_map=dict(m=ms.tolist(), p=ps.tolist(), cls=cls.tolist(), classes=CLASS),
                            edges=out, summary=summary,
                            settings=dict(bisection_tol=1e-10, scan_points_per_edge=41,
                                          signature="(number of equilibria, number of eigen-stable equilibria)",
                                          MM_ZERO=MM_ZERO)))


def di_dj(i, ii):
    return i == ii


# ============================================================================ theory addenda
def part_theory():
    out = {}
    for name, (m, p) in M.STUDY_POINTS.items():
        t = M.theta_for(m)
        x = M.active_equilibrium(t, p)
        q = M.loop(t, x)
        J = M.jacobian_fd(t, x, p)
        BE, BI = M.input_columns(t)
        C = M.output_row()
        ws = 2 * np.pi * np.array([0.0, 1, 5, 10, 20, 50, 200])
        errs = {}
        for lab, Bv, (num, den) in (("E", BE, M.T_E(q)), ("I", BI, M.T_I(q))):
            G = np.array([C @ np.linalg.solve(1j * w * np.eye(6) - J, Bv) for w in ws])
            Tt = np.polyval(num, 1j * ws) / np.polyval(den, 1j * ws)
            errs[lab] = float(np.max(np.abs(G - Tt) / np.abs(Tt)))
        names = ["a", "b", "c1", "c2", "c3", "c4", "k"]
        h = 1e-5

        def phi(tt):
            xx = M.active_equilibrium(tt, p)
            qq = M.loop(tt, xx)
            return np.log([qq["kappa"], qq["a"], qq["b"], qq["lamE"], qq["lamI"]])
        Jt = []
        for n in names:
            tp, tm = dict(t), dict(t)
            tp[n] *= np.exp(h); tm[n] *= np.exp(-h)
            Jt.append((phi(tp) - phi(tm)) / (2 * h))
        Jt = np.array(Jt).T
        U_, sv, Vt = np.linalg.svd(Jt)
        null = Vt[5:]
        out[name] = dict(relerr_TE_statespace=errs["E"], relerr_TI_statespace=errs["I"], sv=sv.tolist(),
                         null_vectors={f"n{k + 1}": dict(zip(names, map(float, v))) for k, v in enumerate(null)})
        print(name, errs, np.round(null, 3))
    save("theory", dict(points=out, note="null vectors span ker d log eta / d log theta_7 (order a,b,c1,c2,c3,c4,k), "
                                         "sign/rotation within the 2-D null space is arbitrary"))


# ============================================================================ figures
CAPTIONS = {}


def part_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    imp = json.loads((RES / "s2_impulse.json").read_text())
    grd = json.loads((RES / "s2_grid.json").read_text())
    bnd = json.loads((RES / "s2_boundaries.json").read_text())

    # ---- impulse
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for c, (name, r) in enumerate(imp["points"].items()):
        tr = r["traces"]
        tt = np.array(tr["t_ms"]); yT = np.array(tr["T_box"]) * 1e3; ys = np.array(tr["ivp_box"]) * 1e3
        ax = axes[0, c]
        ax.plot(tt, yT, color="k", lw=1.6, label="T(s), exact pulse response")
        ax.plot(tt[::8], ys[::8], "o", ms=2.3, color="#e76f51", label="solve_ivp (rtol 1e-8), small pulse")
        ax.plot(tr["node_t_ms"], np.array(tr["node_box"]) * 1e3, color="#2a9d8f", lw=0.9, ls="--",
                label="node.py (Euler 0.1 ms)")
        ax.set_title(f"{name}  (m={r['m']}, p={r['p']:.0f})\nrel. L2 error {100 * r['relL2_box10ms']:.3f}% (box), "
                     f"{100 * r['relL2_impulse_vs_h']:.2f}% (impulse)", fontsize=8)
        axes[1, c].plot(tt, (ys - yT) * 10, color="#e76f51", lw=0.8, label="(solve_ivp - T) x 10")
        node_T = np.interp(tr["node_t_ms"], tt, yT)
        axes[1, c].plot(tr["node_t_ms"], np.array(tr["node_box"]) * 1e3 - node_T, color="#2a9d8f", lw=0.8, ls="--",
                        label="node.py - T")
        axes[1, c].set_xlabel("time after pulse onset (ms)")
        axes[1, c].axhline(0, color="0.5", lw=0.5)
    axes[0, 0].set_ylabel("response per unit u (1e-3 node units)")
    axes[1, 0].set_ylabel("difference (1e-3 node units)")
    axes[0, 0].legend(fontsize=6.5, frameon=False); axes[1, 0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "s2_impulse.png"); plt.close(fig)
    CAPTIONS["s2_impulse.png"] = ("The small-signal transfer function T(s) reproduces the response of an independent fine "
                                  "integrator to a small 10 ms pulse at all three study points (relative L2 error well below "
                                  "the 5% threshold), while neurofe's forward-Euler simulator differs by a few percent "
                                  "because of its known under-damping.")

    # ---- margin maps (active branch)
    gm, gp = np.array(grd["grid_m"]), np.array(grd["grid_p"])
    eq = grd["equilibria"]
    act = lambda key: np.array([[eq[i][j][-1][key] for j in range(len(gp))] for i in range(len(gm))], float)   # noqa: E731
    mF, mM, stab, f = act("m_F"), act("m_M"), act("stable_eig"), act("f_star_Hz")
    neq = np.array([[len(eq[i][j]) for j in range(len(gp))] for i in range(len(gm))])
    nst = np.array([[sum(e["stable_eig"] for e in eq[i][j]) for j in range(len(gp))] for i in range(len(gm))])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    from matplotlib.colors import LogNorm
    for ax, Z, lab, norm in ((axes[0], mF, "fold margin  m_F = 1 - lamE + lamI", None),
                             (axes[1], np.maximum(mM, 1e-3), "modulus margin  m_M = min |1 - L(jw)|", LogNorm(1e-2, 1))):
        Zs = np.where(stab > 0, Z, np.nan)
        pc = ax.pcolormesh(gp, gm, Zs, shading="nearest", cmap="viridis", norm=norm)
        ax.pcolormesh(gp, gm, np.where(stab > 0, np.nan, 1.0), shading="nearest", cmap="Greys", vmin=0, vmax=3)
        ax.contour(gp, gm, stab, levels=[0.5], colors="#d62828", linewidths=1.3)
        ax.contour(gp, gm, (neq >= 3).astype(float), levels=[0.5], colors="w", linewidths=0.9, linestyles="--")
        fig.colorbar(pc, ax=ax, fraction=0.045)
        ax.set_yscale("log"); ax.set_yticks([1 / 3, 0.5, 1, 2, 3]); ax.set_yticklabels(["1/3", "0.5", "1", "2", "3"])
        ax.set_xlabel("background drive p"); ax.set_title(lab + "  (active state)", fontsize=8.5)
        for name, (mm, pp) in M.STUDY_POINTS.items():
            ax.plot(pp, mm, "*", color="#ff9f1c", ms=10, mec="k", mew=0.4)
            ax.text(pp + 4, mm * 1.06, name, fontsize=6.5, color="w")
    axes[0].set_ylabel("E/I balance m")
    axes[1].plot([], [], color="#d62828", label="eigenvalue stability boundary of the active state")
    axes[1].plot([], [], color="0.4", ls="--", label="edge of bistable region (>= 3 equilibria)")
    axes[1].fill_between([], [], color="0.75", label="active state unstable")
    axes[1].legend(fontsize=6.3, loc="lower left", framealpha=0.85)
    fig.tight_layout(); fig.savefig(FIG / "s2_margin_maps.png"); plt.close(fig)
    CAPTIONS["s2_margin_maps.png"] = ("Fold and modulus margins of the active state over the (p, m) plane: m_M shrinks to "
                                      "zero exactly at the eigenvalue stability boundary (red), whereas m_F stays large on "
                                      "most of the active branch, so m_M is the informative margin there.")

    # ---- boundaries
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    em = bnd["explainer_map"]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d8f3dc", "#e9c46a", "#f4a261", "#b5838d", "#d62828"])
    ax = axes[0]
    ax.pcolormesh(em["p"], em["m"], np.array(em["cls"]), cmap=cmap, vmin=-0.5, vmax=4.5, shading="nearest")
    ax.set_yscale("log"); ax.set_yticks([1 / 3, 0.5, 1, 2, 3]); ax.set_yticklabels(["1/3", "0.5", "1", "2", "3"])
    mk = {"fold": ("o", "k"), "hopf_or_real_crossing": ("^", "#1d3557")}
    for r in bnd["edges"]:
        for b in r["bifurcations"]:
            s_, c_ = mk[b["kind"]]
            ax.plot(b["p"], b["m"], s_, ms=3, color=c_, mfc="w" if not b["mM_zero"] else c_)
    for c_, l_ in zip(cmap.colors, em["classes"]):
        ax.plot([], [], "s", color=c_, label=l_)
    ax.plot([], [], "o", color="k", ms=3, label="located fold"); ax.plot([], [], "^", color="#1d3557", ms=3, label="located Hopf")
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.set_xlabel("background drive p"); ax.set_ylabel("E/I balance m")
    ax.set_title("explainer stability map with bisected bifurcation points", fontsize=8.5)
    ax = axes[1]
    for r in bnd["edges"]:
        for b in r["bifurcations"]:
            a = np.array(b["approach"])
            if len(a):
                ax.loglog(a[:, 0], a[:, 1], "-", lw=0.6, color=mk[b["kind"]][1], alpha=0.6)
    ax.loglog([1e-8, 1e-1], [1e-4 * 1e-0, 1e-4 * np.sqrt(1e7)], ":", color="0.5", lw=0.8)
    ax.text(2e-8, 3e-5, "dotted: slope 1/2", fontsize=7, color="0.4")
    ax.set_xlabel("distance to located boundary (fraction of one grid cell)")
    ax.set_ylabel("m_M of the critical equilibrium")
    ax.set_title("m_M -> 0 at every fold (black) and Hopf (blue) boundary", fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG / "s2_boundaries.png"); plt.close(fig)
    CAPTIONS["s2_boundaries.png"] = ("Every fold and Hopf boundary of the explainer's stability map is located by bisection "
                                     "inside one grid cell, and the modulus margin of the state that loses stability goes to "
                                     "zero there (like the square root of the distance at folds, linearly at Hopf points).")

    # ---- nyquist
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    w = np.concatenate([np.linspace(0, 400, 4000), np.logspace(np.log10(400), 4, 400)])
    for ax, (name, (m, p)) in zip(axes, M.STUDY_POINTS.items()):
        r = imp["points"][name]
        F = 1 - M.L_jw(w, 101.0, 51.0, r["lamE"], r["lamI"])
        mg = M.margins(101.0, 51.0, r["lamE"], r["lamI"])
        ax.plot(F.real, F.imag, color="k", lw=1); ax.plot(F.real, -F.imag, color="0.6", lw=0.7)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(mg["m_M"] * np.cos(th), mg["m_M"] * np.sin(th), color="#d62828", lw=0.9)
        ax.plot(0, 0, "+", color="#d62828")
        Fs = 1 - M.L_jw(mg["w_star"], 101.0, 51.0, r["lamE"], r["lamI"])
        ax.plot(Fs.real, Fs.imag, "o", color="#d62828", ms=3)
        ax.plot(mg["m_F"], 0, "s", color="#1f6fb4", ms=4)
        ax.set_aspect("equal"); ax.set_title(f"{name}: m_F={mg['m_F']:.2f}, m_M={mg['m_M']:.3f} at {mg['f_star_Hz']:.1f} Hz",
                                             fontsize=7.5)
        ax.set_xlabel("Re (1 - L(jw))")
    axes[0].set_ylabel("Im (1 - L(jw))")
    fig.tight_layout(); fig.savefig(FIG / "s2_nyquist.png"); plt.close(fig)
    CAPTIONS["s2_nyquist.png"] = ("Nyquist curves of the return difference 1 - L(jw) at the three study points: the fold "
                                  "margin is the curve's value at w = 0 (blue square) and the modulus margin is its distance "
                                  "to the origin (red circle), which is smallest at the balanced point (alpha ringing).")
    (FIG / "s2_captions.txt").write_text("".join(f"{k}: {v}\n" for k, v in CAPTIONS.items()))
    save("figures", dict(captions=CAPTIONS))


PARTS = dict(impulse=part_impulse, grid=part_grid, boundaries=part_boundaries, theory=part_theory, figures=part_figures)

if __name__ == "__main__":
    for part in (sys.argv[1:] or list(PARTS)):
        t0 = time.time()
        PARTS[part]()
        print(f"== {part} done in {time.time() - t0:.1f} s")
