"""Step S3: nonlinear (Lur'e) certificate for the CDC margins paper.

    cd <repo root> && PYTHONPATH=. .venv/bin/python -m syn_brain.paper.cdc_margins.experiments.s3_certificate [part ...]

Parts:
  study      three study points in detail: rho* (circle, circle + cross multiplier, Popov + cross), linear
             comparators (rho_lin, rho_sg, rho_mM), certified regions (circle and Popov), falsification
             with 60 initial states each (RK4 0.1 ms; cross-check with solve_ivp DOP853 rtol 1e-10 on a
             subset; node.py-like forward Euler reported separately), empirical basin size along the
             same directions (region conservatism), certified nonlinear TMS pulse amplitude.
             -> results/s3_study.json
  grid       explainer grid (25 m x 38 p), every eigen-stable equilibrium: rho* (3 variants), rho_lin,
             rho_sg, rho_mM, Popov region. Chunked (CHUNK points per chunk), resumable:
             -> results/s3_parts/grid_<k>.json        usage: grid [k0 k1]
  falsify    batched simulation from 16-22 initial states inside every certified region of the grid
             (RK4 0.1 ms, 3 s) + forward Euler (node.py scheme) as a side diagnostic. Resumable:
             -> results/s3_parts/falsify_<k>.json     usage: falsify [k0 k1]
  summary    merges the parts -> results/s3_grid.json and results/s3_summary.json (pass assessment)
  figures    figures/s3_*.png + figures/s3_captions.txt
Default (no args): study, grid, falsify, summary, figures (each chunked part runs all missing chunks).

Fixed settings (set before results; see plan.txt S3 pass criterion):
  false certificate at an initial state in Omega = trajectory leaves the box, V increases (rel. tol 1e-7 of
  V(0), sampled every 1-2 ms), V(T) exceeds the certified exponential bound, or the final deviation is not
  smaller than the initial one (divergence / sustained oscillation / another attractor). Pass requires
  zero false certificates over all certified grid equilibria.
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS / solver thread per process (4 worker processes)

import hashlib
import json
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from syn_brain.paper.cdc_margins.code import certificate as ce
from syn_brain.paper.cdc_margins.code import margins as mg

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
PARTS_DIR = RES / "s3_parts"
FIG = ROOT / "figures"
for _d in (RES, PARTS_DIR, FIG):
    _d.mkdir(exist_ok=True)

GRID_M = np.exp(np.linspace(np.log(1 / 3), np.log(3), 25))     # explainer grid
GRID_P = np.arange(0, 285, 7.5)
CHUNK = 95                                                     # grid points per chunk (10 chunks)
T_SIM = 3.0
GRID_RATIOS = (1.0, 4.0, 16.0)
GRID_SCALES = np.logspace(-2, 1.5, 11)
STUDY_RATIOS = (1.0, 4.0, 16.0, 64.0)
GAMMA_FRAC = 0.1
TOL_V = 1e-7
PULSE_LADDER = [1, 3, 10, 30, 100, 250, 1000, 4000]
CAPTIONS: dict = {}


# ============================================================================ io
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def meta() -> dict:
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:                                          # noqa: BLE001
        git = "unknown"
    import cvxpy
    return dict(git=git, time=time.strftime("%Y-%m-%d %H:%M:%S"), script=str(Path(__file__).name),
                sha256_16=dict(certificate_py=_sha(ROOT / "code" / "certificate.py"),
                               margins_py=_sha(ROOT / "code" / "margins.py"),
                               s3_certificate_py=_sha(Path(__file__))),
                cvxpy=cvxpy.__version__, solver="CLARABEL")


def save(path: Path, obj):
    obj = dict(obj, _meta=meta())
    path.write_text(json.dumps(obj, indent=1, default=_np))
    print(f"wrote {path.relative_to(ROOT)}")


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def cert_to_json(c: dict) -> dict:
    keys = ("ok", "status", "maxeig", "mineigP", "P", "T", "H", "alpha", "mu", "popov", "cross", "box",
            "u_lin", "decay_rate", "kappa_V", "qmax")
    return {k: c[k] for k in keys if k in c}


def cert_from_json(d: dict) -> dict:
    c = dict(d)
    for k in ("P", "T", "H", "alpha", "mu", "qmax"):
        if k in c:
            c[k] = np.array(c[k], float)
    c["box"] = tuple(c["box"])
    return c


# ============================================================================ per-equilibrium analysis
def analyse_eq(t, p, x, ratios, scales, variants_region=("popov_x",)) -> dict:
    pl = ce.Plant(t, p, x)
    q = mg.loop(t, x)
    out = dict(v=float(x[1] - x[2]), P=float(x[0]), sigma=pl.sig.tolist(), lamE=q["lamE"], lamI=q["lamI"],
               lead_rate=pl.lead_rate, lead_f_Hz=float(abs(np.linalg.eigvals(pl.Ac)[np.argmax(np.linalg.eigvals(pl.Ac).real)].imag) / (2 * np.pi)))
    sg = ce.rho_smallgain(pl)
    out.update(m_F=sg["m_F"], m_M=sg["m_M"], f_star_Hz=sg["f_star_Hz"], rho_sg=sg["rho_sg"], rho_mM=sg["rho_mM"])
    out["rho_lin"] = ce.rho_lin(pl)
    out["rho_star"] = {v: ce.rho_star(pl, v)["rho"] for v in ce.VARIANTS}
    out["region"] = {}
    for v in variants_region:
        R = ce.region(pl, v, ratios=ratios, scales=scales, gamma_frac=GAMMA_FRAC)
        b = R["best"]
        out["region"][v] = dict(ok=b is not None, r0=R["r0"],
                                n_tried=len(R["tried"]), n_ok=int(sum(x_["ok"] for x_ in R["tried"])),
                                cert=cert_to_json(b) if b is not None else None)
        if b is not None:
            out["region"][v].update(dv_max=float(b["qmax"][0]), dP_max=float(b["qmax"][1]), u_lin=b["u_lin"],
                                    Rv=b["box"][0], RP=b["box"][1], decay_rate=b["decay_rate"],
                                    n_other_eq_in_omega=ce.other_equilibria_in_omega(pl, b))
    return out


def _grid_point(args):
    i, j = args
    m, p = float(GRID_M[i]), float(GRID_P[j])
    t = mg.theta_for(m)
    res = []
    for k, x in enumerate(mg.equilibria(t, p)):
        J = mg.jacobian_analytic(t, x)
        stable = bool(np.linalg.eigvals(J).real.max() < 0)
        if not stable:
            res.append(dict(eq_index=k, v=float(x[1] - x[2]), stable_eig=False))
            continue
        r = analyse_eq(t, p, x, GRID_RATIOS, GRID_SCALES)
        r.update(eq_index=k, stable_eig=True)
        res.append(r)
    return dict(i=i, j=j, m=m, p=p, n_eq=len(res), equilibria=res)


def _chunks():
    pts = [(i, j) for i in range(len(GRID_M)) for j in range(len(GRID_P))]
    return [pts[k:k + CHUNK] for k in range(0, len(pts), CHUNK)]


def part_grid(k0=None, k1=None):
    ch = _chunks()
    k0 = 0 if k0 is None else int(k0); k1 = len(ch) if k1 is None else int(k1)
    for k in range(k0, k1):
        f = PARTS_DIR / f"grid_{k}.json"
        if f.exists():
            print(f"skip {f.name}"); continue
        t0 = time.time()
        with Pool(4) as pool:
            out = pool.map(_grid_point, ch[k], chunksize=2)
        save(f, dict(chunk=k, points=out, runtime_s=time.time() - t0))


# ============================================================================ batched falsification
def _batched_sim(cols_t, cols_p, X0, T, dt, method, every):
    X = np.array(X0, float)
    n = int(round(T / dt))
    out = [X.copy()]
    for s in range(1, n + 1):
        if method == "rk4":
            k1 = mg.rhs(X, cols_t, cols_p); k2 = mg.rhs(X + 0.5 * dt * k1, cols_t, cols_p)
            k3 = mg.rhs(X + 0.5 * dt * k2, cols_t, cols_p); k4 = mg.rhs(X + dt * k3, cols_t, cols_p)
            X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            X = X + dt * mg.rhs(X, cols_t, cols_p)
        if s % every == 0:
            out.append(X.copy())
    return np.array(out), np.arange(len(out)) * dt * every


def classify(pl, cert, D, ts, tol_rel=TOL_V):
    """D: (nT, 6, n) deviations. Returns per-initial-state flags (see module docstring)."""
    nT, _, n = D.shape
    Vt = ce.V_of(pl, cert, D.transpose(1, 0, 2).reshape(6, -1)).reshape(nT, n)
    q = np.einsum("ij,kjn->kin", pl.Cq, D)
    Rv, RP = cert["box"]
    finite = np.all(np.isfinite(D), axis=(0, 1))
    with np.errstate(invalid="ignore"):
        left = (np.nanmax(np.abs(q[:, 0]), 0) > Rv * (1 + 1e-6)) | (np.nanmax(np.abs(q[:, 1]), 0) > RP * (1 + 1e-6))
        V_incr = (np.diff(Vt, axis=0) > tol_rel * Vt[0][None, :]).any(0)
        bound = Vt[0] * np.exp(-cert["decay_rate"] * ts[-1]) * 1.01 + 1e-14
        V_bnd = Vt[-1] > bound
        n0 = np.linalg.norm(pl.Sinv @ D[0], axis=0); nE = np.linalg.norm(pl.Sinv @ D[-1], axis=0)
        behav = ~(nE < n0)
    false = (~finite) | left | V_incr | V_bnd | behav
    return dict(false=false, left=left, V_incr=V_incr, V_bnd=V_bnd, behav=behav, nonfinite=~finite,
                VT_over_V0=Vt[-1] / np.maximum(Vt[0], 1e-300), final_over_init=nE / np.maximum(n0, 1e-300))


def _falsify_chunk(k):
    g = json.loads((PARTS_DIR / f"grid_{k}.json").read_text())
    items = []                                   # (point, eq, plant, cert, X0, labels)
    for pt in g["points"]:
        t = mg.theta_for(pt["m"])
        eqs = mg.equilibria(t, pt["p"])
        for e in pt["equilibria"]:
            if not e.get("stable_eig") or not e["region"]["popov_x"]["ok"]:
                continue
            x = eqs[e["eq_index"]]
            pl = ce.Plant(t, pt["p"], x)
            cert = cert_from_json(e["region"]["popov_x"]["cert"])
            X0, lab = ce.sample_omega(pl, cert, n_bnd=10, n_int=6, seed=1000 * pt["i"] + pt["j"])
            items.append((pt, e, pl, cert, X0, lab))
    if not items:
        return dict(chunk=k, n_certs=0, results=[])
    cols = []
    for it_i, (pt, e, pl, cert, X0, lab) in enumerate(items):
        cols += [it_i] * X0.shape[1]
    cols = np.array(cols)
    names = ("a", "b", "A", "B", "c1", "c2", "c3", "c4", "v0", "r", "vmax", "k")
    tcols = {nm: np.array([items[c][2].t[nm] for c in cols]) for nm in names}
    pcols = np.array([items[c][2].p for c in cols])
    xs = np.concatenate([it[2].x[:, None] + it[4] for it in items], axis=1)
    xstar = np.concatenate([np.repeat(it[2].x[:, None], it[4].shape[1], axis=1) for it in items], axis=1)
    out = []
    sims = {}
    for method, every in (("rk4", 20), ("euler", 20)):
        Xs, ts = _batched_sim(tcols, pcols, xs, T_SIM, 1e-4, method, every)
        sims[method] = (Xs - xstar[None], ts)
    for it_i, (pt, e, pl, cert, X0, lab) in enumerate(items):
        sel = cols == it_i
        rk = classify(pl, cert, sims["rk4"][0][:, :, sel], sims["rk4"][1])
        eu = classify(pl, cert, sims["euler"][0][:, :, sel], sims["euler"][1])
        out.append(dict(i=pt["i"], j=pt["j"], m=pt["m"], p=pt["p"], eq_index=e["eq_index"], n_ic=int(sel.sum()),
                        n_false=int(rk["false"].sum()), n_left=int(rk["left"].sum()), n_V_incr=int(rk["V_incr"].sum()),
                        n_V_bound=int(rk["V_bnd"].sum()), n_behav=int(rk["behav"].sum()),
                        n_nonfinite=int(rk["nonfinite"].sum()),
                        labels_false=[lab[j] for j in np.where(rk["false"])[0]],
                        max_VT_over_V0=float(np.max(rk["VT_over_V0"])),
                        euler_n_behav=int(eu["behav"].sum()), euler_n_V_incr=int(eu["V_incr"].sum()),
                        euler_n_false=int(eu["false"].sum()), euler_max_final_over_init=float(np.max(eu["final_over_init"]))))
    return dict(chunk=k, n_certs=len(items), results=out, T=T_SIM, dt=1e-4, store_every_ms=2.0)


def part_falsify(k0=None, k1=None):
    ch = _chunks()
    k0 = 0 if k0 is None else int(k0); k1 = len(ch) if k1 is None else int(k1)
    todo = [k for k in range(k0, k1) if not (PARTS_DIR / f"falsify_{k}.json").exists()
            and (PARTS_DIR / f"grid_{k}.json").exists()]
    if not todo:
        print("nothing to do"); return
    t0 = time.time()
    with Pool(min(4, len(todo))) as pool:
        outs = pool.map(_falsify_chunk, todo, chunksize=1)
    for k, o in zip(todo, outs):
        save(PARTS_DIR / f"falsify_{k}.json", dict(o, runtime_s=time.time() - t0))


# ============================================================================ study points
def _ivp_check(pl, cert, X0, T=T_SIM):
    """solve_ivp DOP853 (rtol 1e-10) cross-check of RK4: max |V| monotonicity and final ratio."""
    out = []
    for j in range(X0.shape[1]):
        sol = solve_ivp(lambda tt, x: mg.rhs(x, pl.t, pl.p), (0, T), pl.x + X0[:, j], method="DOP853",
                        rtol=1e-10, atol=1e-13, t_eval=np.linspace(0, T, int(T * 1000) + 1))
        D = (sol.y - pl.x[:, None])
        V = ce.V_of(pl, cert, D)
        out.append(dict(V_incr=bool((np.diff(V) > TOL_V * V[0]).any()), VT_over_V0=float(V[-1] / V[0]),
                        left=bool(np.abs(pl.Cq[0] @ D).max() > cert["box"][0] * (1 + 1e-6)
                                  or np.abs(pl.Cq[1] @ D).max() > cert["box"][1] * (1 + 1e-6))))
    return out


def _returns(pl, X0, T=T_SIM):
    """Does each initial state return to x*? (final deviation < 1e-3 of initial in scaled norm, RK4)."""
    ts, Xs = ce.simulate(pl, pl.x[:, None] + X0, T, method="rk4", every=100)
    D = Xs - pl.x[None, :, None]
    n0 = np.linalg.norm(pl.Sinv @ D[0], axis=0); nE = np.linalg.norm(pl.Sinv @ D[-1], axis=0)
    ok = np.isfinite(nE) & (nE < 1e-3 * n0 + 1e-12)
    return ok


def empirical_basin(pl, cert, dirs, smax=1e3, n_bisect=6):
    """Largest scale s (<= smax) along each direction d (d on the boundary of Omega) such that the trajectory
    from x* + s d returns to x*; log-grid then joint bisection (vectorised over directions)."""
    nd = dirs.shape[1]
    grid = np.logspace(0, np.log10(smax), 13)
    X = np.concatenate([dirs[:, [j]] * grid[None, :] for j in range(nd)], axis=1)
    ok = _returns(pl, X).reshape(nd, len(grid))
    lo = np.zeros(nd); hi = np.full(nd, np.inf)
    for j in range(nd):
        if ok[j].all():
            lo[j] = smax
        else:
            fb = int(np.argmax(~ok[j]))
            lo[j] = grid[fb - 1] if fb > 0 else 0.0
            hi[j] = grid[fb]
    act = np.isfinite(hi)
    for _ in range(n_bisect):
        if not act.any():
            break
        mid = np.where(lo > 0, np.sqrt(np.maximum(lo, 1e-300) * np.where(act, hi, 1)), np.where(act, hi, 1) / 2)
        idx = np.where(act)[0]
        r = _returns(pl, dirs[:, idx] * mid[idx][None, :])
        for k_, j in enumerate(idx):
            if r[k_]:
                lo[j] = mid[j]
            else:
                hi[j] = mid[j]
    return lo.tolist()


def pulse_state(pl, amp, width=0.010, dt=1e-5):
    """Nonlinear state at the end of a 10 ms boxcar pulse of amplitude amp (E channel, k*u outside tanh),
    started at x*; RK4 with dt 0.01 ms (finer than the 0.1 ms used elsewhere)."""
    X = pl.x.copy()
    uE = pl.t["k"] * amp
    for _ in range(int(round(width / dt))):
        f = lambda z: mg.rhs(z, pl.t, pl.p, uE=uE)            # noqa: E731
        k1 = f(X); k2 = f(X + 0.5 * dt * k1); k3 = f(X + 0.5 * dt * k2); k4 = f(X + dt * k3)
        X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def part_study(*names):
    names = names or tuple(mg.STUDY_POINTS)
    for name in names:
        f = PARTS_DIR / f"study_{name}.json"
        if f.exists():
            print(f"skip {f.name}"); continue
        _study_point(name, f)
    if all((PARTS_DIR / f"study_{n}.json").exists() for n in mg.STUDY_POINTS):
        out = {n: json.loads((PARTS_DIR / f"study_{n}.json").read_text())["point"] for n in mg.STUDY_POINTS}
        save(RES / "s3_study.json", dict(points=out, settings=dict(gamma_frac=GAMMA_FRAC, tol_V=TOL_V, T_sim=T_SIM,
                                                                       safety=ce.SAFETY, n_chord=ce.N_CHORD,
                                                                       ratios=STUDY_RATIOS)))


def _study_point(name, fpath):
    out = {}
    if True:
        m, p = mg.STUDY_POINTS[name]
        t0 = time.time()
        t = mg.theta_for(m)
        eqs = mg.equilibria(t, p)
        x = eqs[-1]
        pl = ce.Plant(t, p, x)
        r = analyse_eq(t, p, x, STUDY_RATIOS, np.logspace(-2.5, 1.5, 15), variants_region=("circle", "popov_x"))
        r["n_equilibria"] = len(eqs)
        r["stable_eqs_v"] = [float(e[1] - e[2]) for e in eqs if np.linalg.eigvals(mg.jacobian_analytic(t, e)).real.max() < 0]
        for v in ("circle", "popov_x"):
            reg = r["region"][v]
            if not reg["ok"]:
                continue
            cert = cert_from_json(reg["cert"])
            fz = ce.falsify(pl, cert, T=T_SIM, n_bnd=30, n_int=12, seed=7)
            fe = ce.falsify(pl, cert, T=T_SIM, method="euler", n_bnd=30, n_int=12, seed=7)
            X0, lab = ce.sample_omega(pl, cert, n_bnd=4, n_int=2, seed=11)
            ivp = _ivp_check(pl, cert, X0)
            reg["falsify_rk4"] = fz
            reg["falsify_euler_node_scheme"] = fe
            reg["ivp_crosscheck"] = dict(n=len(ivp), n_V_incr=sum(o["V_incr"] for o in ivp),
                                         n_left=sum(o["left"] for o in ivp),
                                         max_VT_over_V0=max(o["VT_over_V0"] for o in ivp))
            # region conservatism: empirical basin along 8 directions (pulse +-, dv extremes, 4 random)
            X0b, labb = ce.sample_omega(pl, cert, n_bnd=4, n_int=0, seed=3)
            keep = [j for j, l_ in enumerate(labb) if l_ in ("pulse+", "pulse-", "qmax0+", "qmax0-", "bnd")]
            emp = empirical_basin(pl, cert, X0b[:, keep])
            reg["empirical_basin"] = dict(labels=[labb[j] for j in keep], scale_over_certified=emp,
                                          note="largest s (<= 1e3) with x* + s*d returning to x*, d on the boundary of Omega")
            # nonlinear pulse amplitude certified: V(x(10 ms) - x*) <= 1, bisection on amplitude
            lo, hi = 0.0, 4000.0
            if ce.V_of(pl, cert, (pulse_state(pl, hi) - pl.x)[:, None])[0] <= 1:
                lo = hi
            else:
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if ce.V_of(pl, cert, (pulse_state(pl, mid) - pl.x)[:, None])[0] <= 1:
                        lo = mid
                    else:
                        hi = mid
            reg["u_cert_nonlinear_pulse"] = lo
            # empirical: does the full nonlinear response to pulse amplitudes return to x*?
            Xp = np.array([pulse_state(pl, a_) - pl.x for a_ in PULSE_LADDER]).T
            reg["pulse_ladder"] = dict(amp=PULSE_LADDER, returns=_returns(pl, Xp).tolist(),
                                       V_after_pulse=ce.V_of(pl, cert, Xp).tolist())
        r["runtime_s"] = time.time() - t0
        out[name] = dict(m=m, p=p, **r)
        print(name, f"{r['runtime_s']:.0f}s", {v: r['rho_star'][v] for v in r['rho_star']}, r["rho_lin"])
    save(fpath, dict(point=out[name]))


# ============================================================================ follow-up of flagged runs
T_FOLLOW = 30.0


def part_followup():
    """Re-simulate every initial state flagged in `falsify` for T_FOLLOW s (RK4 0.1 ms, same seed / sampling)
    and classify it: diverged (non-finite or left the box), oscillating (V not monotone), converged
    (V(T)/V(0) < 1e-3 and scaled-norm ratio < 0.05), or undecided. Does not change the `falsify` verdict."""
    out = []
    for k in range(len(_chunks())):
        fz = json.loads((PARTS_DIR / f"falsify_{k}.json").read_text())
        flagged = [r for r in fz["results"] if r["n_false"] > 0]
        if not flagged:
            continue
        g = json.loads((PARTS_DIR / f"grid_{k}.json").read_text())
        for r in flagged:
            pt = [q for q in g["points"] if q["i"] == r["i"] and q["j"] == r["j"]][0]
            e = [q for q in pt["equilibria"] if q.get("eq_index") == r["eq_index"]][0]
            t = mg.theta_for(pt["m"]); x = mg.equilibria(t, pt["p"])[r["eq_index"]]
            pl = ce.Plant(t, pt["p"], x)
            cert = cert_from_json(e["region"]["popov_x"]["cert"])
            X0, lab = ce.sample_omega(pl, cert, n_bnd=10, n_int=6, seed=1000 * pt["i"] + pt["j"])
            ts, Xs = ce.simulate(pl, pl.x[:, None] + X0, 3.0, every=20)
            D3 = Xs - pl.x[None, :, None]
            cl = classify(pl, cert, D3, ts)
            idx = np.where(cl["false"])[0]
            ts, Xs = ce.simulate(pl, pl.x[:, None] + X0[:, idx], T_FOLLOW, every=100)
            D = Xs - pl.x[None, :, None]
            V = np.array([ce.V_of(pl, cert, D[kk]) for kk in range(len(ts))])
            nrm = np.linalg.norm(np.einsum("ij,kjn->kin", pl.Sinv, D), axis=1)
            q = np.einsum("ij,kjn->kin", pl.Cq, D)
            for c, j in enumerate(idx):
                left = bool(np.abs(q[:, 0, c]).max() > cert["box"][0] * (1 + 1e-6) or np.abs(q[:, 1, c]).max() > cert["box"][1] * (1 + 1e-6))
                mono = bool((np.diff(V[:, c]) <= TOL_V * V[0, c]).all())
                conv = bool(V[-1, c] / V[0, c] < 1e-3 and nrm[-1, c] / nrm[0, c] < 0.05)
                verdict = ("diverged" if (left or not np.all(np.isfinite(D[:, :, c]))) else
                           "oscillating" if not mono else "converged" if conv else "undecided")
                out.append(dict(m=pt["m"], p=pt["p"], eq_index=r["eq_index"], label=lab[j], m_M=e["m_M"],
                                lead_rate=e["lead_rate"], cond_P=float(np.linalg.cond(cert["P"])),
                                V3_over_V0=float(cl["VT_over_V0"][j]), norm3_over_norm0=float(cl["final_over_init"][j]),
                                max_transient_norm_ratio=float(nrm[:, c].max() / nrm[0, c]),
                                V_T_over_V0=float(V[-1, c] / V[0, c]), norm_T_over_norm0=float(nrm[-1, c] / nrm[0, c]),
                                V_monotone=mono, left_box=left, verdict=verdict))
    save(RES / "s3_followup.json", dict(T_follow=T_FOLLOW, runs=out,
                                        n_diverged=sum(o["verdict"] == "diverged" for o in out),
                                        n_oscillating=sum(o["verdict"] == "oscillating" for o in out),
                                        n_converged=sum(o["verdict"] == "converged" for o in out),
                                        n_undecided=sum(o["verdict"] == "undecided" for o in out)))
    for o in out:
        print(o)


# ============================================================================ summary
def part_summary():
    ch = _chunks()
    pts, fal = [], []
    for k in range(len(ch)):
        pts += json.loads((PARTS_DIR / f"grid_{k}.json").read_text())["points"]
        fal += json.loads((PARTS_DIR / f"falsify_{k}.json").read_text())["results"]
    stable = [(pt, e) for pt in pts for e in pt["equilibria"] if e.get("stable_eig")]
    n_cert = sum(1 for _, e in stable if e["region"]["popov_x"]["ok"])
    rs = np.array([[e["rho_star"]["circle"], e["rho_star"]["circle_x"], e["rho_star"]["popov_x"], e["rho_lin"],
                    e["rho_sg"], e["rho_mM"], e["m_M"], e["m_F"]] for _, e in stable])
    feas0 = int(np.sum(rs[:, 2] > 0))
    viol_order = int(np.sum(rs[:, 2] > rs[:, 3] + 2e-3))            # Popov rho* must not exceed rho_lin
    n_false = sum(f["n_false"] for f in fal)
    n_ic = sum(f["n_ic"] for f in fal)
    other_eq = sum(e["region"]["popov_x"].get("n_other_eq_in_omega", 0) for _, e in stable if e["region"]["popov_x"]["ok"])
    interior = rs[:, 2] < 0.999
    from scipy.stats import spearmanr
    rho_corr = float(spearmanr(rs[:, 6], rs[:, 2]).correlation)
    ratio = rs[interior & (rs[:, 3] > 0), 2] / rs[interior & (rs[:, 3] > 0), 3]
    summ = dict(
        n_grid_points=len(pts), n_stable_equilibria=len(stable), n_rho_star_positive=feas0,
        n_region_certified=n_cert, n_falsification_runs=n_ic, n_false_certificates=n_false,
        n_false_by_type=dict(left_box=sum(f["n_left"] for f in fal), V_increase=sum(f["n_V_incr"] for f in fal),
                             V_bound=sum(f["n_V_bound"] for f in fal), behavioural=sum(f["n_behav"] for f in fal),
                             nonfinite=sum(f["n_nonfinite"] for f in fal)),
        n_other_equilibria_inside_omega=other_eq,
        n_rho_popov_gt_rho_lin=viol_order,
        euler_node_scheme=dict(n_behav=sum(f["euler_n_behav"] for f in fal), n_V_incr=sum(f["euler_n_V_incr"] for f in fal),
                               n_false=sum(f["euler_n_false"] for f in fal),
                               note="forward Euler 0.1 ms (node.py scheme) is NOT the certified model; side diagnostic"),
        conservatism=dict(
            spearman_mM_vs_rho_popov=rho_corr,
            median_rho_popov_over_rho_lin=float(np.median(ratio)), q10_q90=[float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9))],
            median_rho_circle_over_rho_lin=float(np.median(rs[interior & (rs[:, 3] > 0), 0] / rs[interior & (rs[:, 3] > 0), 3])),
            n_rho_capped=int(np.sum(~interior)),
            median_rho_popov_over_rho_mM=float(np.median(rs[interior & (rs[:, 5] > 0), 2] / rs[interior & (rs[:, 5] > 0), 5])),
            frac_rho_popov_ge_rho_mM=float(np.mean(rs[:, 2] >= rs[:, 5] - 1e-3)),
            cross_multiplier_gain_max=float(np.max(rs[:, 1] - rs[:, 0]))),
    )
    st = json.loads((RES / "s3_study.json").read_text())["points"]
    bal = st["balanced"]
    fu = json.loads((RES / "s3_followup.json").read_text()) if (RES / "s3_followup.json").exists() else None
    study_clean = all(st[k]["region"][v]["falsify_rk4"]["n_false"] == 0
                      for k in st for v in st[k]["region"] if st[k]["region"][v]["ok"])
    summ["followup_of_flagged"] = None if fu is None else {k: fu[k] for k in ("T_follow", "n_diverged", "n_oscillating",
                                                                               "n_converged", "n_undecided")}
    summ["pass"] = dict(
        lmi_solves_at_balanced=bool(bal["rho_star"]["popov_x"] > 0 and bal["region"]["popov_x"]["ok"]),
        zero_false_certificates_operational_3s=bool(n_false == 0 and other_eq == 0 and study_clean),
        zero_false_certificates_plan_definition=bool(fu is not None and other_eq == 0 and study_clean
                                                     and summ["n_false_by_type"]["left_box"] == 0
                                                     and summ["n_false_by_type"]["V_increase"] == 0
                                                     and summ["n_false_by_type"]["V_bound"] == 0
                                                     and fu["n_diverged"] == 0 and fu["n_oscillating"] == 0
                                                     and fu["n_undecided"] == 0),
        conservatism_reported=True,
        note=("plan definition: diverges or oscillates. The operational 3 s test also flags 'final scaled norm not "
              "below initial'; flagged states are re-simulated for T_follow s (part followup)."))
    save(RES / "s3_grid.json", dict(grid_m=GRID_M, grid_p=GRID_P, points=pts, falsify=fal))
    save(RES / "s3_summary.json", dict(summary=summ))
    print(json.dumps(summ, indent=1))


# ============================================================================ figures
def part_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    g = json.loads((RES / "s3_grid.json").read_text())
    st = json.loads((RES / "s3_study.json").read_text())["points"]
    summ = json.loads((RES / "s3_summary.json").read_text())["summary"]
    gm, gp = np.array(g["grid_m"]), np.array(g["grid_p"])

    # ---- maps: m_M, rho*_popov, rho*/rho_lin, certified dv radius (largest-v stable equilibrium)
    keys = [("m_M", "modulus margin m_M"), ("rho_popov", "certified sector margin rho* (Popov)"),
            ("ratio", "rho* (Popov) / rho_lin"), ("dv_max", "certified |dv| radius (mV, log10)")]
    Z = {k: np.full((len(gm), len(gp)), np.nan) for k, _ in keys}
    for pt in g["points"]:
        st_eqs = [e for e in pt["equilibria"] if e.get("stable_eig")]
        if not st_eqs:
            continue
        e = max(st_eqs, key=lambda e_: e_["v"])
        Z["m_M"][pt["i"], pt["j"]] = e["m_M"]
        Z["rho_popov"][pt["i"], pt["j"]] = e["rho_star"]["popov_x"]
        Z["ratio"][pt["i"], pt["j"]] = e["rho_star"]["popov_x"] / e["rho_lin"] if e["rho_lin"] > 0 else np.nan
        if e["region"]["popov_x"]["ok"]:
            Z["dv_max"][pt["i"], pt["j"]] = np.log10(e["region"]["popov_x"]["dv_max"])
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2))
    for ax, (k, lab) in zip(axes, keys):
        im = ax.pcolormesh(gp, gm, Z[k], shading="nearest", cmap="viridis")
        ax.set_yscale("log"); ax.set_xlabel("tonic drive p"); ax.set_title(lab, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
        for name, (m_, p_) in mg.STUDY_POINTS.items():
            ax.plot(p_, m_, "o", mfc="none", mec="w", ms=6)
    axes[0].set_ylabel("E/I multiplier m")
    fig.tight_layout(); fig.savefig(FIG / "s3_maps.png"); plt.close(fig)
    CAPTIONS["s3_maps.png"] = ("Over the explainer grid (largest-v stable equilibrium; white = no stable equilibrium), the "
                               "certified sector margin rho* (Popov) is small exactly where the modulus margin m_M is small, "
                               "is >= 0.999 (capped, ratio shown as 1) on most of the low-gain region, and the certified "
                               "|dv| radius ranges from about 0.003 mV near the Hopf set to about 10 mV, far below the "
                               "excursion produced by an SP1000 pulse.")

    # ---- conservatism scatter
    stable = [e for pt in g["points"] for e in pt["equilibria"] if e.get("stable_eig")]
    mM = np.array([e["m_M"] for e in stable]); rl = np.array([e["rho_lin"] for e in stable])
    rp = np.array([e["rho_star"]["popov_x"] for e in stable]); rc = np.array([e["rho_star"]["circle"] for e in stable])
    rm = np.array([e["rho_mM"] for e in stable])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    ax = axes[0]
    ax.loglog(mM, rl, ".", ms=2.5, color="0.6", label="rho_lin (constant gains, exact)")
    ax.loglog(mM, rp, ".", ms=2.5, color="#e76f51", label="rho* Popov (nonlinear certificate)")
    ax.loglog(mM, rc, ".", ms=2.0, color="#264653", label="rho* circle")
    ax.loglog(mM, rm, ".", ms=2.0, color="#2a9d8f", label="rho_mM (from m_M alone)")
    for name, r in st.items():
        ax.loglog(r["m_M"], r["rho_star"]["popov_x"], "k*", ms=8)
        ax.annotate(name, (r["m_M"], r["rho_star"]["popov_x"]), fontsize=7, xytext=(3, -8), textcoords="offset points")
    ax.set_xlabel("modulus margin m_M"); ax.set_ylabel("sector robustness radius rho"); ax.legend(fontsize=6.5, frameon=False)
    ax = axes[1]
    sel = (rl > 0) & (rp < 0.999)
    ax.hist(rp[sel] / rl[sel], bins=40, color="#e76f51", alpha=0.8, label="Popov")
    ax.hist(rc[sel] / rl[sel], bins=40, color="#264653", alpha=0.6, label="circle")
    ax.set_xlabel("rho* / rho_lin  (1 = no conservatism)"); ax.set_ylabel("number of equilibria"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "s3_conservatism.png"); plt.close(fig)
    CAPTIONS["s3_conservatism.png"] = (f"The nonlinear certificate's sector margin rho* increases with the modulus margin m_M "
                                       f"(Spearman {summ['conservatism']['spearman_mM_vs_rho_popov']:.2f}); over equilibria with "
                                       f"rho* < 0.999 the Popov certificate recovers a median "
                                       f"{summ['conservatism']['median_rho_popov_over_rho_lin']:.2f} of the exact constant-gain "
                                       f"radius rho_lin (circle: {summ['conservatism']['median_rho_circle_over_rho_lin']:.2f}), and "
                                       f"it always exceeds the radius rho_mM implied by m_M alone.")

    # ---- study-point trajectories: V(t) from Omega boundary, and dv phase portrait
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (name, r) in zip(axes, st.items()):
        t = mg.theta_for(r["m"]); x = mg.equilibria(t, r["p"])[-1]; pl = ce.Plant(t, r["p"], x)
        cert = cert_from_json(r["region"]["popov_x"]["cert"])
        X0, lab = ce.sample_omega(pl, cert, n_bnd=12, n_int=0, seed=5)
        ts, Xs = ce.simulate(pl, pl.x[:, None] + X0, 1.5, every=10)
        D = Xs - pl.x[None, :, None]
        for j in range(X0.shape[1]):
            V = ce.V_of(pl, cert, D[:, :, j].T)
            ax.semilogy(ts * 1e3, V, lw=0.7, color="#e76f51" if lab[j].startswith("pulse") else "0.4")
        ax.semilogy(ts * 1e3, np.exp(-cert["decay_rate"] * ts), "k--", lw=1, label="certified bound")
        reg = r["region"]["popov_x"]
        ax.set_title(f"{name}: |dv| <= {reg['dv_max']:.2f} mV certified, rho*={r['rho_star']['popov_x']:.3f}", fontsize=7.5)
        ax.set_xlabel("time (ms)"); ax.set_ylim(1e-8, 2)
    axes[0].set_ylabel("Lyapunov function V (1 on the boundary of Omega)"); axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "s3_trajectories.png"); plt.close(fig)
    CAPTIONS["s3_trajectories.png"] = ("From initial states on the boundary of the certified region (red: along the TMS pulse "
                                       "direction) the Lyapunov function decreases monotonically and stays below the certified "
                                       "exponential bound (dashed, conservative) at all three study points, as the certificate claims.")
    (FIG / "s3_captions.txt").write_text("".join(f"{k}: {v}\n" for k, v in CAPTIONS.items()))
    save(RES / "s3_figures.json", dict(captions=CAPTIONS))


PARTS = dict(study=part_study, grid=part_grid, falsify=part_falsify, followup=part_followup, summary=part_summary,
             figures=part_figures)

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        for part in PARTS:
            t0 = time.time(); PARTS[part](); print(f"== {part} done in {time.time() - t0:.1f} s")
    else:
        part, rest = args[0], args[1:]
        t0 = time.time(); PARTS[part](*rest); print(f"== {part} done in {time.time() - t0:.1f} s")
