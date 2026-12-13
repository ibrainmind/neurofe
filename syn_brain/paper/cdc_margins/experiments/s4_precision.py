"""Step S4: precision of the margins m_F, m_M vs the raw parameters.

    cd <repo root> && PYTHONPATH=. .venv/bin/python -m syn_brain.paper.cdc_margins.experiments.s4_precision <part> [args]

Parts:
  check      code/sim.py (hidden=10, euler) reproduces node.simulate_rows; RK4 teacher step-size convergence.
  crb        (i) Cramer-Rao bounds (Fisher of the 7 fitted log-parameters a, b, c1..c4, k from node.py's
             forward-Euler simulator, sigma = 0.42 uV, central differences h = 1e-4) at the three study
             points; delta-method SE of m_F, m_M (and lamE, lamI, f*) vs SE of c1, c4, c1*c2, c3*c4;
             protocols SP1000 and RICH (+ SP250, DOSE as information).  -> results/s4_crb.json
  teachers   (ii) draw +-30% teachers (all 7 fitted parameters, log-uniform, as laplace_calibration.py),
             screen for a stable non-oscillating active state at p = 150 (laplace_calibration.screen_stability
             + Nyquist/eigen-stable equilibrium), keep N_TEACHERS; simulate them with RK4 at dt = 0.01 ms
             (10x finer step and a different integrator than the student), RICH protocol at p = 150; add
             0.42 uV Gaussian noise; true margins at the teacher's settled equilibrium.
             -> results/s4_parts/teachers.npz, results/s4_teachers.json
  pilot      timing pilot: 1 teacher, PILOT_ITERS Adam iterations (all restarts).  -> results/s4_pilot.json
  fit G      Adam fits (N_STARTS nominal-centred restarts, ITERS iterations, as laplace_calibration.py) for
             teacher group G (N_GROUPS groups); chunked by wall time, checkpoint in results/s4_parts/.
  polish G   best restart (full re-evaluation) -> Levenberg-Marquardt polish to the MAP -> Laplace
             (Gauss-Newton Fisher at the MAP, h = 1e-3) -> delta-method 90% intervals for m_F, m_M,
             log(c1*c2), log(c3*c4).  -> results/s4_parts/post_G.json
  summary    merge, H1 / H2 assessment.  -> results/s4_posterior.json, results/s4_summary.json
  figures    figures/s4_*.png + figures/s4_captions.txt

Fixed before results (plan.txt S4): H1 relative CRB(m_F) <= 10% at balanced and I-dominant with RICH;
H2 90% coverage of m_F across teachers in [80%, 98%]. N_TEACHERS = 32 (chosen from the timing pilot only).
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import dataclasses
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from syn_brain.core import node
from syn_brain.paper.cdc_margins.code import margins as mg
from syn_brain.paper.cdc_margins.code import sim as sm

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
torch.set_flush_denormal(True)   # harmless guard; the mid-run stalls were system sleep (see round1_worker.txt)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
PARTS = RES / "s4_parts"
FIG = ROOT / "figures"
for _d in (RES, PARTS, FIG):
    _d.mkdir(exist_ok=True)

FIT = list(node.FIT_NAMES)
ALL = list(node.ALL_NAMES)
NOM_FIT = np.array([node.NOMINAL[n] for n in FIT])
NOM_ALL = np.array([node.NOMINAL[n] for n in ALL])
SIGMA = 0.42
PROTOCOLS = {"SP250": ["SP250"], "SP1000": ["SP1000"], "DOSE": ["SP250", "SP1000", "SP4000"],
             "RICH": ["SP250", "SP1000", "SP4000", "PP100", "TR10", "EI1000"]}
STUDY = mg.STUDY_POINTS

# (ii) settings, fixed before any result
P_POINT = 150.0
N_TEACHERS = 32
N_GROUPS = 4
N_STARTS = 15
ITERS = 300
LR = 0.04
START_SPREAD = 0.5
DRAW_SPREAD = 0.3
TEACHER_SEED = 4100
NOISE_SEED = 4200
START_SEED = 4300
TEACHER_HIDDEN = 100        # dt = 0.01 ms (student 0.1 ms)
PILOT_ITERS = 6
CHUNK_SECONDS = 420
LM_ITERS = 12
Z90 = 1.6448536269514722


def _gain():
    from syn_brain.scripts.single_node_tms import readout
    return float(readout()[0])


def _hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def meta():
    return dict(date=time.strftime("%Y-%m-%d %H:%M"), sigma_uV=SIGMA,
                hashes={f: _hash(ROOT / f) for f in ("experiments/s4_precision.py", "code/sim.py", "code/margins.py")},
                node_py=_hash(Path(node.__file__)))


def stims_for(prot, p):
    return [dataclasses.replace(node.STIMS[c], tonic=float(p)) for c in PROTOCOLS[prot]]


def th_dict(rows12):
    rows12 = np.atleast_2d(rows12)
    return {n: torch.tensor(rows12[:, i]) for i, n in enumerate(ALL)}


def run_student(rows12, stims, gain):
    """node.simulate_rows (the neurofe student) for every row x every stim -> (N, S, T) numpy."""
    rows12 = np.atleast_2d(rows12)
    N, S = rows12.shape[0], len(stims)
    with torch.no_grad():
        y = node.simulate_rows(th_dict(rows12), np.repeat(np.arange(N), S), stims * N, gain=gain)
    return y.numpy().reshape(N, S, -1)


def settled_v(rows12, p, hidden=10, method="euler"):
    st = [dataclasses.replace(node.STIMS["SP250"], tonic=float(p))]
    rows12 = np.atleast_2d(rows12)
    _, x = sm.simulate_rows_h(th_dict(rows12), np.arange(rows12.shape[0]), st * rows12.shape[0], hidden=hidden,
                              T=node.PRE + 1, method=method)
    return x[1] - x[2]


# ============================================================================ margins as functions of theta
def margins_at(th12, p, v_ref):
    """Margins at the equilibrium of (theta, p) nearest to v_ref (the state the simulator settles in)."""
    t = {n: float(th12[i]) for i, n in enumerate(ALL)}
    eqs = mg.equilibria(t, p)
    x = min(eqs, key=lambda e: abs((e[1] - e[2]) - v_ref))
    q = mg.loop(t, x)
    m = mg.margins(q["a"], q["b"], q["lamE"], q["lamI"])
    return dict(v=float(x[1] - x[2]), lamE=q["lamE"], lamI=q["lamI"], m_F=m["m_F"], m_M=m["m_M"],
                f_star=m["f_star_Hz"], Z=m["Z_nyq"], n_eq=len(eqs))


MARGIN_KEYS = ("m_F", "m_M", "lamE", "lamI", "f_star")


def margin_grad(th12, p, v_ref, h=1e-4):
    """d(margin)/d(log theta_fit) by central differences, (len(MARGIN_KEYS), 7)."""
    base = margins_at(th12, p, v_ref)
    G = np.zeros((len(MARGIN_KEYS), len(FIT)))
    for i in range(len(FIT)):
        tp, tm = th12.copy(), th12.copy()
        tp[i] *= np.exp(h); tm[i] *= np.exp(-h)
        mp, mm = margins_at(tp, p, base["v"]), margins_at(tm, p, base["v"])
        G[:, i] = [(mp[k] - mm[k]) / (2 * h) for k in MARGIN_KEYS]
    return base, G


def jac_y(rows12, stims, gain, h):
    """Central-difference Jacobian of the student output wrt the 7 log fitted params: (N, S*T, 7), plus y."""
    rows12 = np.atleast_2d(rows12)
    N = rows12.shape[0]
    th = [rows12]
    for i in range(len(FIT)):
        for s in (+1, -1):
            t = rows12.copy(); t[:, i] *= np.exp(s * h); th.append(t)
    y = run_student(np.concatenate(th), stims, gain).reshape(1 + 2 * len(FIT), N, -1)
    J = np.stack([(y[1 + 2 * i] - y[2 + 2 * i]) / (2 * h) for i in range(len(FIT))], -1)
    return J, y[0]


def lin_se(cov, coef):
    v = np.zeros(len(FIT))
    for n, c in coef.items():
        v[FIT.index(n)] = c
    return float(np.sqrt(max(v @ cov @ v, 0.0)))


# ============================================================================ check
def part_check():
    gain = _gain()
    th = mg.theta_for(1.0)
    row = np.array([th[n] for n in ALL])
    st = stims_for("RICH", 150.0)
    y_node = run_student(row, st, gain)[0]
    y_h, _ = sm.simulate_rows_h(th_dict(row), np.zeros(len(st), int), st, hidden=10, gain=gain)
    d_copy = float(np.abs(y_node - y_h.numpy()).max())
    out = dict(max_abs_diff_sim_vs_node_uV=d_copy)
    ys = {}
    for hid, meth in ((100, "rk4"), (200, "rk4"), (10, "euler"), (100, "euler")):
        ys[(hid, meth)] = sm.simulate_rows_h(th_dict(row), np.zeros(len(st), int), st, hidden=hid, gain=gain,
                                             method=meth)[0].numpy()
    ref = ys[(200, "rk4")]
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))                                       # noqa: E731
    for key, y in ys.items():
        out[f"rms_vs_rk4_200_{key[1]}_{key[0]}_uV"] = rms(y - ref)
    out["rms_signal_uV"] = rms(ref)
    out["meta"] = meta()
    json.dump(out, open(RES / "s4_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# ============================================================================ (i) CRB
def part_crb():
    gain = _gain()
    out = {"gain": gain, "points": {}}
    for name, (m, p) in STUDY.items():
        th = mg.theta_for(m)
        row = np.array([th[n] for n in ALL])
        v_set = float(settled_v(row, p)[0])
        base, G = margin_grad(row, p, v_set)
        pt = dict(m=m, p=p, v_settled=v_set, margins=base,
                  grad_logtheta={k: G[j].tolist() for j, k in enumerate(MARGIN_KEYS)}, protocols={})
        for prot in PROTOCOLS:
            J, y0 = jac_y(row, stims_for(prot, p), gain, 1e-4)
            Jf = J[0]
            F = Jf.T @ Jf / SIGMA ** 2
            cov = np.linalg.pinv(F, rcond=1e-15)
            ev = np.linalg.eigvalsh(F)
            se = {}
            for j, k in enumerate(MARGIN_KEYS):
                s = float(np.sqrt(max(G[j] @ cov @ G[j], 0.0)))
                se[k] = s
                se[k + "_rel_pct"] = 100 * s / abs(base[k])
            for lab, coef in {"c1": {"c1": 1}, "c4": {"c4": 1}, "c1*c2": {"c1": 1, "c2": 1},
                              "c3*c4": {"c3": 1, "c4": 1}, "a": {"a": 1}, "b": {"b": 1}, "k": {"k": 1},
                              "c2": {"c2": 1}, "c3": {"c3": 1}}.items():
                se[lab + "_rel_pct"] = 100 * lin_se(cov, coef)
            pt["protocols"][prot] = dict(se=se, fisher_eigs=ev.tolist(), cond=float(ev[-1] / max(ev[0], 1e-300)),
                                         peak_uV=float(np.abs(y0).max()))
            print(f"{name:10s} {prot:6s} m_F {base['m_F']:.3f} SE {se['m_F_rel_pct']:.2f}%  m_M {base['m_M']:.4f} "
                  f"SE {se['m_M_rel_pct']:.2f}%  c1 {se['c1_rel_pct']:.1f}% c4 {se['c4_rel_pct']:.1f}% "
                  f"c1c2 {se['c1*c2_rel_pct']:.1f}% c3c4 {se['c3*c4_rel_pct']:.1f}%", flush=True)
        out["points"][name] = pt
    out["H1"] = {n: dict(CRB_mF_rel_pct=out["points"][n]["protocols"]["RICH"]["se"]["m_F_rel_pct"],
                         pass_=bool(out["points"][n]["protocols"]["RICH"]["se"]["m_F_rel_pct"] <= 10.0))
                 for n in ("balanced", "I-dominant")}
    out["H1_pass"] = all(v["pass_"] for v in out["H1"].values())
    out["meta"] = meta()
    json.dump(out, open(RES / "s4_crb.json", "w"), indent=1)
    print("H1", out["H1"], out["H1_pass"])


# ============================================================================ (ii) teachers
def part_teachers():
    from syn_brain.scripts.laplace_calibration import draw_candidate_teachers, screen_stability
    gain = _gain()
    cand = draw_candidate_teachers(N_TEACHERS * 6, seed=TEACHER_SEED)   # x6 as laplace_calibration.py
    ok = screen_stability(cand, p=P_POINT)
    print(f"screen_stability: {ok.sum()}/{len(ok)}", flush=True)
    cand = cand[ok]
    v_set = settled_v(cand, P_POINT, hidden=TEACHER_HIDDEN, method="rk4")
    keep, truth, rejected = [], [], []
    for i in range(len(cand)):
        mt = margins_at(cand[i], P_POINT, v_set[i])
        if mt["Z"] == 0 and mt["m_F"] > 0 and abs(mt["v"] - v_set[i]) < 1.0:   # 1 mV: settle residual (slow ringing near Hopf) is not a rejection reason
            keep.append(i); truth.append(mt)
        else:
            rejected.append(dict(i=i, Z=mt["Z"], m_F=mt["m_F"], m_M=mt["m_M"], dv=float(mt["v"] - v_set[i])))
        if len(keep) == N_TEACHERS:
            break
    print("rejected after screen:", rejected, flush=True)
    assert len(keep) == N_TEACHERS, len(keep)
    teachers = cand[keep]
    st = stims_for("RICH", P_POINT)
    t0 = time.time()
    y, _ = sm.simulate_rows_h(th_dict(teachers), np.repeat(np.arange(N_TEACHERS), len(st)), st * N_TEACHERS,
                              hidden=TEACHER_HIDDEN, method="rk4", gain=gain)
    y = y.numpy().reshape(N_TEACHERS, len(st), -1)
    rng = np.random.default_rng(NOISE_SEED)
    noise = rng.normal(0.0, SIGMA, y.shape)
    noise -= noise[..., :node.PRE].mean(-1, keepdims=True)          # same baseline correction as the data
    target = y + noise
    np.savez(PARTS / "teachers.npz", teachers=teachers, y_clean=y, target=target)
    json.dump(dict(teachers=teachers.tolist(), truth=truth, v_settled=v_set[keep].tolist(), gain=gain,
                   n_screened=int(len(ok)), n_stable=int(ok.sum()), rejected=rejected, teacher_sim_s=time.time() - t0,
                   settings=dict(N_TEACHERS=N_TEACHERS, DRAW_SPREAD=DRAW_SPREAD, P_POINT=P_POINT,
                                 TEACHER_HIDDEN=TEACHER_HIDDEN, method="rk4", seeds=[TEACHER_SEED, NOISE_SEED]),
                   meta=meta()), open(RES / "s4_teachers.json", "w"), indent=1)
    print(f"kept {N_TEACHERS} teachers; m_F range {min(t['m_F'] for t in truth):.2f}-{max(t['m_F'] for t in truth):.2f}"
          f"; teacher sim {time.time() - t0:.0f}s")


# ============================================================================ (ii) fitting
def _group(G):
    idx = np.array_split(np.arange(N_TEACHERS), N_GROUPS)[G]
    return idx


class Fitter:
    def __init__(self, tidx, gain):
        d = np.load(PARTS / "teachers.npz")
        self.teachers = d["teachers"][tidx]
        self.target = torch.tensor(d["target"][tidx])                     # (T, S, Tn)
        self.gain = gain
        self.stims = stims_for("RICH", P_POINT)
        T, S = len(tidx), len(self.stims)
        self.T, self.S, self.M = T, S, T * N_STARTS
        self.extra = torch.tensor(np.repeat(self.teachers[:, len(FIT):], N_STARTS, 0))
        self.rows_job = np.repeat(np.arange(self.M), S)
        self.rows_stim = self.stims * self.M
        tgt = self.target.repeat_interleave(N_STARTS, 0).reshape(self.M * S, -1)
        self.tgt = tgt
        rj = torch.tensor(self.rows_job)
        self.rj = rj
        self.power = torch.zeros(self.M, dtype=torch.float64).index_add_(0, rj, tgt.pow(2).mean(-1)) / S

    def loss(self, z):
        theta_fit = torch.tensor(NOM_FIT).unsqueeze(0) * torch.exp(z)
        full = torch.cat([theta_fit, self.extra], 1)
        y = node.simulate_rows({n: full[:, i] for i, n in enumerate(ALL)}, self.rows_job, self.rows_stim,
                               gain=self.gain)
        sse = (y - self.tgt).pow(2).mean(-1)
        return torch.zeros(self.M, dtype=torch.float64).index_add(0, self.rj, sse) / self.S / self.power


def part_fit(G, max_seconds=CHUNK_SECONDS, iters=ITERS, ckpt_name=None, tidx=None):
    gain = _gain()
    tidx = _group(G) if tidx is None else tidx
    ck = PARTS / (ckpt_name or f"fit_{G}.pt")
    f = Fitter(tidx, gain)
    if ck.exists():
        state = torch.load(ck, weights_only=False)
        if state["it"] >= iters:
            print(f"group {G}: done ({state['it']} iterations)"); return
        z = state["z"].clone().requires_grad_(True)
    else:
        rng = np.random.default_rng(START_SEED + 1000 * G + (0 if ckpt_name is None else 99))
        z0 = rng.uniform(np.log(1 - START_SPREAD), np.log(1 + START_SPREAD), (f.M, len(FIT)))
        z = torch.tensor(z0).requires_grad_(True)
        state = dict(it=0, times=[], hist=[])
    opt = torch.optim.Adam([z], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.03 * LR)
    if "opt" in state:
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
    t_start = time.time()
    while state["it"] < iters and time.time() - t_start < max_seconds:
        t0 = time.time()
        loss = f.loss(z)
        opt.zero_grad(); loss.sum().backward(); opt.step(); sched.step()
        with torch.no_grad():
            z.clamp_(-3, 3)
        state["it"] += 1
        state["times"].append(time.time() - t0)
        if state["it"] % 25 == 0 or state["it"] == 1:
            state["hist"].append((state["it"], float(loss.detach().median())))
            print(f"G{G} it={state['it']} median_loss={loss.detach().median():.3e} {state['times'][-1]:.1f}s/it",
                  flush=True)
    state.update(z=z.detach().clone(), opt=opt.state_dict(), sched=sched.state_dict(), tidx=np.asarray(tidx))
    torch.save(state, ck)
    print(f"group {G}: {state['it']}/{iters} iterations, mean {np.mean(state['times']):.2f}s/it", flush=True)


def lm_polish(rows12, target, gain, stims, n_iter=LM_ITERS):
    """Levenberg-Marquardt in log fitted params, per teacher (batched). rows12 (T,12), target (T,S,Tn)."""
    T = rows12.shape[0]
    rows = rows12.copy()
    tf = target.reshape(T, -1)
    lam = np.full(T, 1e-2)
    cost = lambda yy: ((yy.reshape(yy.shape[0], -1) - tf) ** 2).sum(-1) / SIGMA ** 2     # noqa: E731
    hist = []
    for it in range(n_iter):
        J, y0 = jac_y(rows, stims, gain, 1e-4)
        c0 = cost(y0)
        r = (y0 - tf) / SIGMA
        Js = J / SIGMA
        cands = []
        facs = (0.1, 1.0, 10.0, 100.0)
        for fac in facs:
            new = rows.copy()
            for t in range(T):
                A = Js[t].T @ Js[t]
                g = Js[t].T @ r[t]
                dz = -np.linalg.solve(A + lam[t] * fac * np.diag(np.diag(A)) + 1e-12 * np.eye(len(FIT)), g)
                dz = np.clip(dz, -0.3, 0.3)
                new[t, :len(FIT)] = rows[t, :len(FIT)] * np.exp(dz)
            cands.append(new)
        yc = run_student(np.concatenate(cands), stims, gain).reshape(len(facs), T, -1)
        cc = np.stack([cost(yc[j]) for j in range(len(facs))])
        best = cc.argmin(0)
        for t in range(T):
            if cc[best[t], t] < c0[t]:
                rows[t] = cands[best[t]][t]
                lam[t] = max(lam[t] * facs[best[t]] / 3.0, 1e-6)
            else:
                lam[t] = min(lam[t] * 30.0, 1e6)
        hist.append(dict(it=it, cost=np.minimum(cc.min(0), c0).tolist()))
        print(f"  LM it {it}: median chi2/N {np.median(np.minimum(cc.min(0), c0)) / tf.shape[1]:.4f}", flush=True)
    yf = run_student(rows, stims, gain).reshape(T, -1)
    return rows, cost(yf), hist


def laplace_intervals(rows12, gain, stims, v_ref):
    J, _ = jac_y(rows12, stims, gain, 1e-3)
    out = []
    for t in range(rows12.shape[0]):
        F = J[t].T @ J[t] / SIGMA ** 2
        cov = np.linalg.pinv(F, rcond=1e-15)
        base, Gm = margin_grad(rows12[t], P_POINT, v_ref[t])
        d = dict(est={k: base[k] for k in MARGIN_KEYS}, v=base["v"], Z=base["Z"], se={})
        for j, k in enumerate(MARGIN_KEYS):
            d["se"][k] = float(np.sqrt(max(Gm[j] @ cov @ Gm[j], 0.0)))
        d["est"]["log_c1c2"] = float(np.log(rows12[t, 2] * rows12[t, 3]))
        d["est"]["log_c3c4"] = float(np.log(rows12[t, 4] * rows12[t, 5]))
        d["se"]["log_c1c2"] = lin_se(cov, {"c1": 1, "c2": 1})
        d["se"]["log_c3c4"] = lin_se(cov, {"c3": 1, "c4": 1})
        out.append(d)
    return out


def part_polish(G, ckpt_name=None, out_name=None, tidx=None):
    gain = _gain()
    ck = PARTS / (ckpt_name or f"fit_{G}.pt")
    state = torch.load(ck, weights_only=False)
    tidx = np.asarray(state["tidx"]) if tidx is None else tidx
    f = Fitter(tidx, gain)
    with torch.no_grad():
        final = f.loss(state["z"]).numpy().reshape(f.T, N_STARTS)          # full re-evaluation of every restart
    zfit = state["z"].numpy().reshape(f.T, N_STARTS, len(FIT))
    best = final.argmin(1)
    map_fit = NOM_FIT * np.exp(zfit[np.arange(f.T), best])
    adam_rows = np.concatenate([map_fit, f.teachers[:, len(FIT):]], 1)
    target = f.target.numpy()
    t0 = time.time()
    rows, chi2, hist = lm_polish(adam_rows, target, gain, f.stims)
    v_adam = settled_v(adam_rows, P_POINT)
    v_map = settled_v(rows, P_POINT)
    lap_adam = laplace_intervals(adam_rows, gain, f.stims, v_adam)
    lap = laplace_intervals(rows, gain, f.stims, v_map)
    res = dict(tidx=np.asarray(tidx).tolist(), adam_iters=int(state["it"]), adam_mean_s_per_it=float(np.mean(state["times"])),
               restart_losses=final.tolist(), best_restart=best.tolist(),
               spread_best3=[float(np.sort(r)[2] / np.sort(r)[0]) for r in final],
               adam_map=adam_rows.tolist(), map=rows.tolist(), chi2=chi2.tolist(),
               n_data=int(target[0].size), lm_hist=hist, polish_s=time.time() - t0,
               laplace=lap, laplace_adam=lap_adam, meta=meta())
    json.dump(res, open(PARTS / (out_name or f"post_{G}.json"), "w"), indent=1)
    print(f"group {G} polished in {time.time() - t0:.0f}s; chi2/N {np.round(chi2 / target[0].size, 3)}")


def part_pilot():
    """1 teacher, PILOT_ITERS iterations: time per Adam iteration and per polish; extrapolate."""
    t0 = time.time()
    part_fit(0, max_seconds=1e9, iters=PILOT_ITERS, ckpt_name="pilot.pt", tidx=np.array([0]))
    t_fit = time.time() - t0
    st = torch.load(PARTS / "pilot.pt", weights_only=False)
    t1 = time.time()
    part_polish(0, ckpt_name="pilot.pt", out_name="pilot_post.json", tidx=np.array([0]))
    t_pol = time.time() - t1
    s_it = float(np.mean(st["times"]))
    est = dict(s_per_iter_1teacher=s_it, polish_s_1teacher=t_pol,
               est_fit_min_per_group=s_it * ITERS / 60 * 1.15,   # +15% for batch size 8 vs 1 (timed separately)
               note="Adam cost per iteration is overhead-bound (time almost flat in batch size: 15 vs 180 models "
                    "measured 7.1 vs 7.9 s/it single-threaded before the pilot); 4 groups run in parallel.")
    est["est_total_wall_min"] = est["est_fit_min_per_group"] + 3 * t_pol / 60 + 5
    json.dump(dict(est, meta=meta()), open(RES / "s4_pilot.json", "w"), indent=1)
    print(json.dumps(est, indent=1))


# ============================================================================ summary
def part_summary():
    tj = json.load(open(RES / "s4_teachers.json"))
    truth = tj["truth"]
    posts = [json.load(open(PARTS / f"post_{G}.json")) for G in range(N_GROUPS)]
    rows = []
    for post in posts:
        for j, t in enumerate(post["tidx"]):
            tr = dict(truth[t])
            th = np.array(tj["teachers"][t])
            tr["log_c1c2"] = float(np.log(th[2] * th[3])); tr["log_c3c4"] = float(np.log(th[4] * th[5]))
            r = dict(teacher=t, truth={k: tr[k] for k in ("m_F", "m_M", "lamE", "lamI", "f_star", "log_c1c2", "log_c3c4")},
                     chi2_per_n=post["chi2"][j] / post["n_data"], restart_spread_best3=post["spread_best3"][j])
            for tag, lap in (("map", post["laplace"][j]), ("adam", post["laplace_adam"][j])):
                d = {}
                for k in ("m_F", "m_M", "lamE", "lamI", "log_c1c2", "log_c3c4"):
                    e, s = lap["est"][k], lap["se"][k]
                    d[k] = dict(est=e, se=s, z=(e - tr[k]) / s if s > 0 else float("inf"),
                                covered=bool(abs(e - tr[k]) <= Z90 * s), rel_err_pct=100 * (e - tr[k]) / abs(tr[k]))
                d["same_branch"] = bool(abs(lap["v"] - tr["v"]) < 1.0)
                r[tag] = d
            rows.append(r)
    rows.sort(key=lambda r: r["teacher"])
    n = len(rows)

    def cov(tag, k):
        c = [r[tag][k]["covered"] for r in rows]
        z = np.array([r[tag][k]["z"] for r in rows])
        return dict(coverage_pct=100 * float(np.mean(c)), n_covered=int(np.sum(c)), n=n,
                    z_mean=float(np.mean(z)), z_sd=float(np.std(z, ddof=1)), z_rms=float(np.sqrt(np.mean(z ** 2))),
                    median_rel_se_pct=float(np.median([100 * r[tag][k]["se"] / abs(r["truth"][k]) for r in rows])),
                    median_abs_rel_err_pct=float(np.median([abs(r[tag][k]["rel_err_pct"]) for r in rows])))
    from scipy.stats import binom
    summ = {tag: {k: cov(tag, k) for k in ("m_F", "m_M", "lamE", "lamI", "log_c1c2", "log_c3c4")}
            for tag in ("map", "adam")}
    c = summ["map"]["m_F"]
    lo, hi = int(np.ceil(0.80 * n)), int(np.floor(0.98 * n))
    H2 = dict(coverage_mF_pct=c["coverage_pct"], n_covered=c["n_covered"], n=n, band=[80, 98],
              pass_=bool(80.0 <= c["coverage_pct"] <= 98.0),
              p_pass_if_calibrated=float(binom.cdf(hi, n, 0.9) - binom.cdf(lo - 1, n, 0.9)),
              clopper_pearson_95=[float(binom.ppf(0.025, n, 0.9))])
    from scipy.stats import beta
    k_ = c["n_covered"]
    H2["clopper_pearson_95"] = [float(beta.ppf(0.025, k_, n - k_ + 1)) if k_ > 0 else 0.0,
                                float(beta.ppf(0.975, k_ + 1, n - k_)) if k_ < n else 1.0]
    crb = json.load(open(RES / "s4_crb.json"))
    pil = json.load(open(RES / "s4_pilot.json")) if (RES / "s4_pilot.json").exists() else None
    wall = dict(adam_mean_s_per_it=[p["adam_mean_s_per_it"] for p in posts], polish_s=[p["polish_s"] for p in posts])
    out = dict(H1=crb["H1"], H1_pass=crb["H1_pass"], H2=H2, coverage=summ,
               n_off_branch=int(sum(not r["map"]["same_branch"] for r in rows)),
               chi2_per_n=dict(median=float(np.median([r["chi2_per_n"] for r in rows])),
                               max=float(np.max([r["chi2_per_n"] for r in rows]))),
               settings=dict(N_TEACHERS=N_TEACHERS, N_STARTS=N_STARTS, ITERS=ITERS, LM_ITERS=LM_ITERS,
                             protocol="RICH " + "+".join(PROTOCOLS["RICH"]), p=P_POINT,
                             teacher="RK4 dt=0.01 ms (student forward Euler 0.1 ms) + 0.42 uV iid noise"),
               pilot=pil, wall=wall, meta=meta())
    json.dump(dict(rows=rows, meta=meta()), open(RES / "s4_posterior.json", "w"), indent=1)
    json.dump(out, open(RES / "s4_summary.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("H1", "H1_pass", "H2", "n_off_branch", "chi2_per_n")}, indent=1))
    for tag in ("map", "adam"):
        for k, v in summ[tag].items():
            print(tag, k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})


# ============================================================================ figures
def part_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    caps = {}
    crb = json.load(open(RES / "s4_crb.json"))
    qs = [("m_F", "m_F"), ("m_M", "m_M"), ("c1", "c1"), ("c4", "c4"), ("c1*c2", "c1*c2"), ("c3*c4", "c3*c4")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, (name, pt) in zip(axes, crb["points"].items()):
        xx = np.arange(len(qs))
        for j, (prot, col) in enumerate((("SP1000", "#9aa5b1"), ("RICH", "#264653"))):
            vals = [pt["protocols"][prot]["se"][q + "_rel_pct"] for q, _ in qs]
            ax.bar(xx + (j - 0.5) * 0.38, np.minimum(vals, 1e5), 0.36, color=col, label=prot)
        ax.axhline(10, color="#e76f51", ls="--", lw=0.9)
        ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels([l for _, l in qs], rotation=0)
        ax.set_title(f"{name} (m = {pt['m']}, p = {pt['p']:g}); m_F = {pt['margins']['m_F']:.2f}, "
                     f"m_M = {pt['margins']['m_M']:.3f}", fontsize=8)
    axes[0].set_ylabel("Cramer-Rao relative SE (%)"); axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "s4_crb.png", dpi=200); plt.close(fig)
    caps["s4_crb.png"] = ("Cramer-Rao relative standard errors (0.42 uV noise, 7 fitted parameters free) of the fold "
                          "margin m_F, modulus margin m_M and the raw synaptic parameters at the three study points, "
                          "single pulse vs RICH protocol; the dashed line is the 10% H1 threshold.")
    if (RES / "s4_posterior.json").exists():
        rows = json.load(open(RES / "s4_posterior.json"))["rows"]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1.4, 1.4, 1]})
        for ax, k, lab in ((axes[0], "m_F", "fold margin m_F"), (axes[1], "m_M", "modulus margin m_M")):
            o = np.argsort([r["truth"][k] for r in rows])
            for i, j in enumerate(o):
                r = rows[j]; e, s = r["map"][k]["est"], r["map"][k]["se"]
                col = "#264653" if r["map"][k]["covered"] else "#e76f51"
                ax.errorbar(i, e, yerr=Z90 * s, fmt="o", ms=3, color=col, lw=0.9)
                ax.plot(i, r["truth"][k], "x", color="k", ms=4)
            ax.set_xlabel("teacher (sorted by true value)"); ax.set_ylabel(lab)
            nc = sum(r["map"][k]["covered"] for r in rows)
            ax.set_title(f"{lab}: 90% Laplace intervals cover {nc}/{len(rows)}", fontsize=8)
        ax = axes[2]
        bins = np.linspace(-4, 4, 17)
        for k, col in (("m_F", "#264653"), ("m_M", "#2a9d8f")):
            z = np.clip([r["map"][k]["z"] for r in rows], -3.99, 3.99)
            ax.hist(z, bins, histtype="step", color=col, lw=1.3, label=k)
        g = np.linspace(-4, 4, 200)
        ax.plot(g, len(rows) * 0.5 * np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color="0.5", lw=0.8, label="N(0,1)")
        ax.set_xlabel("(estimate - truth) / Laplace SE"); ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "s4_coverage.png", dpi=200); plt.close(fig)
        caps["s4_coverage.png"] = ("Posterior check over 32 random teachers (RK4 0.01 ms teacher + 0.42 uV noise, RICH "
                                   "protocol, 15 restarts + LM polish + Laplace): estimates with 90% intervals vs truth "
                                   "(crosses; red = missed) for m_F and m_M, and the z-scores, which should look N(0,1) (|z| > 4 drawn in the outer bins) "
                                   "if the Laplace intervals are calibrated.")
    with open(FIG / "s4_captions.txt", "w") as fh:
        for k, v in caps.items():
            fh.write(f"{k}: {v}\n")
    json.dump(dict(captions=caps, meta=meta()), open(RES / "s4_figures.json", "w"), indent=1)
    print("figures:", list(caps))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "check":
        part_check()
    elif part == "crb":
        part_crb()
    elif part == "teachers":
        part_teachers()
    elif part == "pilot":
        part_pilot()
    elif part == "fit":
        part_fit(int(sys.argv[2]))
    elif part == "polish":
        part_polish(int(sys.argv[2]))
    elif part == "summary":
        part_summary()
    elif part == "figures":
        part_figures()
    else:
        raise SystemExit(f"unknown part {part}")
