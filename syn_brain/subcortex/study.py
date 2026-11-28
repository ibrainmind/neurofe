"""Experiments E1-E6 re-developing the observer-controller (LCF / CRRP) models on synthetic subjects.

    PYTHONPATH=. .venv/bin/python -m syn_brain.subcortex.study [E1 E2 ...]
Writes syn_brain/results/subcortex/<exp>.json and figures to syn_brain/results/subcortex/fig/.

Synthetic subjects (we have the 200-parcel cortical SC but not Zheng's HCP fMRI or the
cortex-subcortex blocks; the subcortical blocks are synthetic, see ocf.synthetic_subcortex):
  OBS    ground truth IS an observer-based controller (textbook loop) on SC drift
  NOSUB  no subcortex at all: SC drift with heterogeneous local leak and edge jitter
  RAND   coupling unrelated to SC (random symmetric graph, same weight distribution)
Each subject: 4800 TRs (4 x 1200 at TR 0.72 s, as HCP), split into halves for train / test.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from syn_brain.core.anatomy import load_anatomy
from syn_brain.core.paths import RESULTS_DIR
from . import ocf

OUT = RESULTS_DIR / "subcortex"
FIG = OUT / "fig"
N_SUB = 8
T_TR = 4800
QC_GRID = (0.008, 0.010, 0.012)
RS_GRID = (0.5, 1.0, 2.0)


def _save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(OUT / f"{name}.json", "w"), indent=1, default=float)
    print("wrote", OUT / f"{name}.json")


def anatomy():
    a = load_anatomy()
    W = ocf.normalise_sc(a.sc)
    C, Bs = ocf.synthetic_subcortex(a.dist, ns=31, seed=0)
    return a, W, C, Bs


def sparse_sc(W, keep=0.10):
    iu = np.triu_indices_from(W, 1)
    thr = np.quantile(W[iu], 1 - keep)
    return np.where(W >= thr, W, 0.0)


def linear_drift(Ws, kappa=0.98, leak=None):
    """Near-critical linear SC model: A = -diag(leak) + kappa * Ws / lambda_max(Ws)."""
    n = Ws.shape[0]
    leak = np.ones(n) if leak is None else leak
    return -np.diag(leak) + kappa * Ws / np.linalg.eigvalsh(0.5 * (Ws + Ws.T)).max()


def teacher(kind: str, s: int, W, C, kappa=0.98):
    """Return (A, Q, n_cortex) of synthetic subject s of the given kind (near-critical linear model
    on the top-10% SC edges; FC split-half reliability ~0.9 at 2 x 2400 TRs, HCP-like)."""
    rng = np.random.default_rng(1000 + s)
    Ws = sparse_sc(W)
    n = Ws.shape[0]
    jitter = np.exp(rng.normal(0, 0.3, Ws.shape)); jitter = 0.5 * (jitter + jitter.T)
    leak = np.exp(rng.normal(0, 0.1, n))
    if kind == "RAND":
        perm = rng.permutation(n)
        Wk = Ws[np.ix_(perm, perm)] * jitter
    else:
        Wk = Ws * jitter
    A0 = linear_drift(Wk, kappa, leak)
    if kind in ("NOSUB", "RAND"):
        return A0, np.eye(n), n
    Kc = ocf.lqr_gain(A0, np.eye(n), 1e-3 * np.eye(n), np.eye(n))
    R = 0.1 * np.eye(C.shape[0])
    L, _ = ocf.kalman_gain(A0, C, 0.01 * np.eye(n), R)
    A, Qa = ocf.observer_loop(A0, Kc, L, C, np.eye(n), R)
    return A, Qa, n


def subject_data(kind, s, W, C):
    A, Q, n = teacher(kind, s, W, C)
    fc_all, ts = ocf.sample_fc(A, Q, T_TR, seed=s, n_cortex=n)
    h = T_TR // 2
    return {"fc_true": ocf.fc_model(A, Q, n), "fc_train": np.corrcoef(ts[:h].T), "fc_test": np.corrcoef(ts[h:].T),
            "fc_all": fc_all}


def pipeline_lcf(fc_train, C, Bs, qc=0.012, rs=1.0, q_inv=1.0):
    """LCF as we read it: A* from FC_train (inverse Lyapunov), Kc = LQR(A*, I, qc I, I),
    L = Kalman(A*, C, qc I, rs I), Acl = A* + Kc - L R^-1 Bs'."""
    n = fc_train.shape[0]
    As = ocf.astar_from_fc(fc_train, q=q_inv)
    Kc = ocf.lqr_gain(As, np.eye(n), qc * np.eye(n), np.eye(n))
    R = rs * np.eye(C.shape[0])
    L, P = ocf.kalman_gain(As, C, qc * np.eye(n), R)
    Acl = ocf.lcf_acl(As, Kc, L, Bs, R)
    Kc_only = As + Kc
    Ks = L @ np.linalg.inv(R)
    return {"fc_full": ocf.fc_model(Acl, q_inv * np.eye(n)), "fc_kc_only": ocf.fc_model(Kc_only, q_inv * np.eye(n)),
            "fc_astar": ocf.fc_model(As, q_inv * np.eye(n)), "E_cortex": float(np.linalg.norm(Kc)),
            "E_subctx": float(np.linalg.norm(Ks)), "margin": float(-np.linalg.eigvals(Acl).real.max()),
            "Kc": Kc}


def pipeline_crrp(fc_train, W, C, q=0.012, q_inv=1.0, r=1.0):
    n = fc_train.shape[0]
    As = ocf.astar_from_fc(fc_train, q=q_inv)
    A0 = ocf.drift_from_sc(W, 1.0, 0.1)
    L, _ = ocf.kalman_gain(A0, C, q * np.eye(n), r * np.eye(C.shape[0]))
    out = {}
    for name, Lx in (("full", L), ("L0", 0 * L)):
        A, Qa = ocf.crrp_loop(As, A0, Lx, C, q_inv * np.eye(n), r * np.eye(C.shape[0]))
        try:
            out[name] = ocf.fc_model(A, Qa, n)
        except ValueError:
            out[name] = None
    out["sc_only"] = ocf.fc_model(A0, np.eye(n))
    return out


# ----------------------------------------------------------------------------- E1
def E1(W, C, Bs):
    """Circularity and specificity: does the pipeline fit subjects with NO subcortex just as well?"""
    rows = []
    for kind in ("OBS", "NOSUB", "RAND"):
        for s in range(N_SUB):
            t0 = time.time()
            d = subject_data(kind, s, W, C)
            lcf = pipeline_lcf(d["fc_train"], C, Bs)
            lcf10 = pipeline_lcf(d["fc_train"], C, Bs, q_inv=10.0)
            crrp = pipeline_crrp(d["fc_train"], W, C)
            # an honest SC -> FC test: drift from SC only, nothing estimated from this subject's FC
            A0 = ocf.drift_from_sc(W, 1.0, 0.1)
            n = W.shape[0]
            Kc0 = ocf.lqr_gain(A0, np.eye(n), 0.012 * np.eye(n), np.eye(n))
            L0, _ = ocf.kalman_gain(A0, C, 0.012 * np.eye(n), np.eye(C.shape[0]))
            fc_sc_lcf = ocf.fc_model(ocf.lcf_acl(A0, Kc0, L0, Bs, np.eye(C.shape[0])), np.eye(n))
            r = lambda f: ocf.fit_r(f, d["fc_test"]) if f is not None else None   # noqa: E731
            rows.append({"kind": kind, "subject": s,
                         "reliability_train_test": ocf.fit_r(d["fc_train"], d["fc_test"]),
                         "lcf_full": r(lcf["fc_full"]), "lcf_kc_only": r(lcf["fc_kc_only"]),
                         "lcf_full_qinv10": r(lcf10["fc_full"]), "lcf_kc_only_qinv10": r(lcf10["fc_kc_only"]),
                         "lcf_astar_alone": r(lcf["fc_astar"]),
                         "crrp_full": r(crrp["full"]), "crrp_L0": r(crrp["L0"]), "crrp_sc_only": r(crrp["sc_only"]),
                         "lcf_from_sc_only": r(fc_sc_lcf), "fc_train_store": None})
            print(kind, s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()
                            if k not in ("fc_train_store",)}, f"{time.time() - t0:.1f}s", flush=True)
    # subject swap (OBS): model from subject i scored against subject j's test FC
    swap = []
    data = [subject_data("OBS", s, W, C) for s in range(4)]
    fits = [pipeline_lcf(d["fc_train"], C, Bs)["fc_full"] for d in data]
    for i in range(4):
        swap.append([ocf.fit_r(fits[i], data[j]["fc_test"]) for j in range(4)])
    _save("E1", {"rows": rows, "swap_matrix_obs": swap})


# ----------------------------------------------------------------------------- E2
def E2(W, C, Bs):
    """Kc ~ inverse degree is an algebraic property of LQR with Bc = I, not a finding."""
    n = W.shape[0]
    deg = W.sum(1)
    res = {}
    for name, A in (("SC drift (no data)", ocf.drift_from_sc(W, 1.0, 0.1)),
                    ("random symmetric drift (no anatomy)", None)):
        if A is None:
            rng = np.random.default_rng(5)
            Wr = W[np.ix_(rng.permutation(n), rng.permutation(n))]; Wr = 0.5 * (Wr + Wr.T)
            A = ocf.drift_from_sc(Wr, 1.0, 0.1)
            d_use = Wr.sum(1)
        else:
            d_use = deg
        out = {}
        for qc in QC_GRID:
            Kc = ocf.lqr_gain(A, np.eye(n), qc * np.eye(n), np.eye(n))
            out[str(qc)] = float(np.corrcoef(np.linalg.norm(Kc, axis=1), d_use)[0, 1])
            # spectral identity check for symmetric A: A + Kc = -(A^2 + qc I)^(1/2)
            w, V = np.linalg.eigh(A)
            pred = -(V * np.sqrt(w ** 2 + qc)) @ V.T
            out[str(qc) + "_identity_err"] = float(np.abs(A + Kc - pred).max())
        res[name] = out
        print(name, out)
    _save("E2", res)


# ----------------------------------------------------------------------------- E3
def E3(W, C, Bs):
    """Split non-identifiability (paper's Acl), and a Fisher-rank comparison of data types for the
    textbook observer loop."""
    n = W.shape[0]
    ns = C.shape[0]
    d = subject_data("OBS", 0, W, C)
    base = pipeline_lcf(d["fc_train"], C, Bs)
    As = ocf.astar_from_fc(d["fc_train"])
    Kc = ocf.lqr_gain(As, np.eye(n), 0.012 * np.eye(n), np.eye(n))
    L, _ = ocf.kalman_gain(As, C, 0.012 * np.eye(n), np.eye(ns))
    rng = np.random.default_rng(0)
    splits = []
    for frac in (0.0, 0.5, 1.0, 2.0):
        # move frac x (the subcortical term) into the cortical gain: same Acl, different "energies"
        sub = L @ Bs.T
        Kc2 = Kc - frac * sub
        L2 = (1 - frac) * L
        Acl = As + Kc2 - L2 @ Bs.T
        f = ocf.fc_model(Acl, np.eye(n))
        splits.append({"fraction_moved_to_cortex": frac, "E_cortex": float(np.linalg.norm(Kc2)),
                       "E_subctx": float(np.linalg.norm(L2)), "ratio": float(np.linalg.norm(L2) / np.linalg.norm(Kc2)),
                       "fc_max_abs_diff_vs_original": float(np.abs(f - base["fc_full"]).max())})
        print(splits[-1])

    # Fisher rank: textbook observer loop, low-dimensional physiology-like parameters
    names = ["gamma", "eps", "qc", "qo", "ro", "sigma_w"]
    th0 = {"gamma": 0.98, "eps": 1.0, "qc": 1e-3, "qo": 0.01, "ro": 0.1, "sigma_w": 1.0}
    Ws = sparse_sc(W)
    stim_sites = [10, 80, 150]

    def model(th):
        A0 = linear_drift(Ws, th["gamma"], th["eps"] * np.ones(n))
        Kc = ocf.lqr_gain(A0, np.eye(n), th["qc"] * np.eye(n), np.eye(n))
        R = th["ro"] * np.eye(ns)
        L, _ = ocf.kalman_gain(A0, C, th["qo"] * np.eye(n), R)
        A, Qa = ocf.observer_loop(A0, Kc, L, C, th["sigma_w"] * np.eye(n), R)
        return A, Qa, L

    def features(th):
        A, Qa, L = model(th)
        S = ocf.stationary_cov(A, Qa)
        dg = np.sqrt(np.diag(S)[:n])
        iu = np.triu_indices(n, 1)
        fc = (S[:n, :n] / np.outer(dg, dg))[iu]
        from scipy.linalg import expm
        lag = np.concatenate([((expm(A * tau) @ S)[:n, :n] / np.outer(dg, dg)).ravel() for tau in (0.72, 1.44)])
        Ad = expm(A * 0.01)
        def impulse(Bcol, steps=60):
            x, ys = Bcol.copy(), []
            for _ in range(steps):
                ys.append(x[:n].copy()); x = Ad @ x
            return np.concatenate(ys)
        cort = np.concatenate([impulse(np.r_[np.eye(n)[:, i], np.zeros(n)]) for i in stim_sites])
        sub = np.concatenate([impulse(np.r_[np.zeros(n), L[:, j]]) for j in (0, 10, 20)])
        return {"FC": fc, "lagged": lag, "cortical_stim": cort, "cortical+subcortical_stim": np.r_[cort, sub]}

    def fc_condition(th, ro_factor):
        t2 = dict(th); t2["ro"] = th["ro"] * ro_factor
        A, Qa, _ = model(t2)
        S = ocf.stationary_cov(A, Qa); dg = np.sqrt(np.diag(S)[:n]); iu = np.triu_indices(n, 1)
        return (S[:n, :n] / np.outer(dg, dg))[iu]

    h = 1e-3
    f0 = features(th0)
    J = {k: [] for k in f0}
    Jmed = []
    for nm in names:
        tp, tm = dict(th0), dict(th0)
        tp[nm] *= np.exp(h); tm[nm] *= np.exp(-h)
        fp, fm = features(tp), features(tm)
        for k in f0:
            J[k].append((fp[k] - fm[k]) / (2 * h))
        Jmed.append(np.r_[(fp["FC"] - fm["FC"]), (fc_condition(tp, 2.0) - fc_condition(tm, 2.0))] / (2 * h))
        print("E3 fisher column", nm, flush=True)
    J["FC, two subcortical-noise conditions"] = Jmed
    fisher = {}
    for k, cols in J.items():
        M = np.stack(cols, -1)
        M = M / np.sqrt((M ** 2).mean())                       # unit-RMS block, comparable across data types
        sv = np.linalg.svd(M, compute_uv=False)
        cov = np.linalg.pinv(M.T @ M, rcond=1e-12)
        _, _, Vt = np.linalg.svd(M)
        fisher[k] = {"sv": sv.tolist(), "cond": float(sv[0] / sv[-1]),
                     "rel_se_unit_noise": dict(zip(names, np.sqrt(np.clip(np.diag(cov), 0, None)).tolist())),
                     "weakest_direction": dict(zip(names, Vt[-1].tolist()))}
        print(k, "cond %.3g" % fisher[k]["cond"], {a: round(b, 3) for a, b in fisher[k]["rel_se_unit_noise"].items()})
    _save("E3", {"split": splits, "fisher": fisher, "theta0": th0, "names": names})


# ----------------------------------------------------------------------------- E4
def E4(W, C, Bs):
    """Energies are set by the design grid (Qc, Rs), the fit is not."""
    d = subject_data("OBS", 0, W, C)
    rows = []
    for qc in QC_GRID:
        for rs in RS_GRID:
            p = pipeline_lcf(d["fc_train"], C, Bs, qc=qc, rs=rs)
            rows.append({"Qc": qc, "Rs": rs, "fit_test": ocf.fit_r(p["fc_full"], d["fc_test"]),
                         "E_cortex": p["E_cortex"], "E_subctx": p["E_subctx"],
                         "ratio": p["E_subctx"] / p["E_cortex"], "margin": p["margin"]})
            print({k: round(v, 4) for k, v in rows[-1].items()})
    _save("E4", rows)


# ----------------------------------------------------------------------------- E5
def E5(W, C, Bs):
    """The operator in LCF eq. (13) vs the textbook observer-based loop with the SAME gains."""
    n = W.shape[0]
    ns = C.shape[0]
    A0 = ocf.drift_from_sc(W, 1.0, 0.1)
    Kc = ocf.lqr_gain(A0, np.eye(n), 0.012 * np.eye(n), np.eye(n))
    L, _ = ocf.kalman_gain(A0, C, 0.012 * np.eye(n), np.eye(ns))
    Acl = ocf.lcf_acl(A0, Kc, L, Bs, np.eye(ns))
    Aa, Qa = ocf.observer_loop(A0, Kc, L, C, 0.012 * np.eye(n), np.eye(ns))
    ev_lcf = np.sort(np.linalg.eigvals(Acl).real)[::-1][:5]
    ev_sep = np.sort(np.r_[np.linalg.eigvals(A0 + Kc).real, np.linalg.eigvals(A0 - L @ C).real])[::-1][:5]
    ev_aug = np.sort(np.linalg.eigvals(Aa).real)[::-1][:5]
    f_lcf = ocf.fc_model(Acl, 0.012 * np.eye(n))
    f_aug = ocf.fc_model(Aa, Qa, n)
    f_noobs = ocf.fc_model(A0 + Kc, 0.012 * np.eye(n))
    res = {"eig_lcf_top5": ev_lcf.tolist(), "eig_separation_top5": ev_sep.tolist(), "eig_augmented_top5": ev_aug.tolist(),
           "r_fc_lcf_vs_textbook": ocf.fit_r(f_lcf, f_aug), "r_fc_textbook_vs_perfect_state_feedback": ocf.fit_r(f_aug, f_noobs),
           "r_fc_lcf_vs_perfect_state_feedback": ocf.fit_r(f_lcf, f_noobs)}
    print(res)
    _save("E5", res)


# ----------------------------------------------------------------------------- E6
def E6(W, C, Bs):
    """CRRP's nesting implies tr(P_CB) <= tr(P_BG) <= tr(P_THA) for ANY measurement matrices."""
    n = W.shape[0]
    A0 = ocf.drift_from_sc(W, 1.0, 0.1)
    rng = np.random.default_rng(3)
    ok, rows = 0, []
    for k in range(20):
        C1 = np.abs(rng.normal(size=(8, n))); C2 = np.abs(rng.normal(size=(8, n))); C3 = np.abs(rng.normal(size=(8, n)))
        Cs = {"THA": C1, "BG": np.vstack([C1, C2]), "CB": np.vstack([C1, C2, C3])}
        tr = {r: float(np.trace(ocf.kalman_gain(A0, Cr, 0.012 * np.eye(n), np.eye(len(Cr)))[1])) for r, Cr in Cs.items()}
        ok += tr["CB"] <= tr["BG"] <= tr["THA"]
        rows.append(tr)
    print("ordering holds", ok, "/ 20")
    _save("E6", {"ordering_holds": ok, "n": 20, "rows": rows})


def main():
    a, W, C, Bs = anatomy()
    todo = sys.argv[1:] or ["E2", "E5", "E6", "E4", "E3", "E1"]
    for e in todo:
        t0 = time.time()
        globals()[e](W, C, Bs)
        print(e, f"done in {time.time() - t0:.0f}s", flush=True)



# ----------------------------------------------------------------------------- E7 (real fMRI)
def E7(W, C, Bs):
    """Public resting-state fMRI (ABIDE controls, Schaefer-200): reliability ceiling, LCF / CRRP
    pipelines, SC-only model, group-FC baseline and subject swap. Needs real_fmri.py first."""
    from sklearn.covariance import LedoitWolf
    d = np.load(OUT / "real" / "abide_schaefer200.npz", allow_pickle=True)
    ts_all = list(d["ts"])
    n = W.shape[0]
    halves = []
    for x in ts_all:
        h = len(x) // 2
        a_, b_ = x[:h], x[h:]
        lw = LedoitWolf().fit((a_ - a_.mean(0)) / a_.std(0))
        cov = lw.covariance_; dd = np.sqrt(np.diag(cov))
        halves.append({"train": np.corrcoef(a_.T), "test": np.corrcoef(b_.T), "train_shrunk": cov / np.outer(dd, dd),
                       "shrinkage": float(lw.shrinkage_), "T": len(x)})
    # SC-only near-critical model: choose kappa on the TRAIN halves of all subjects (group), score on test
    Ws = sparse_sc(W)
    kap_grid = (0.8, 0.9, 0.95, 0.98, 0.99)
    group_train = np.mean([h["train"] for h in halves], 0)
    best_k = max(kap_grid, key=lambda k: ocf.fit_r(ocf.fc_model(linear_drift(Ws, k), np.eye(n)), group_train))
    fc_sc = ocf.fc_model(linear_drift(Ws, best_k), np.eye(n))
    rows = []
    for i, h in enumerate(halves):
        others = np.mean([hh["test"] for j, hh in enumerate(halves) if j != i], 0)
        row = {"subject": i, "T": h["T"], "shrinkage": h["shrinkage"],
               "reliability_train_test": ocf.fit_r(h["train"], h["test"]),
               "group_fc_others_vs_test": ocf.fit_r(others, h["test"]),
               "sc_only_linear_model": ocf.fit_r(fc_sc, h["test"])}
        for q_inv in (1.0, 10.0):
            try:
                p = pipeline_lcf(h["train_shrunk"], C, Bs, q_inv=q_inv)
                row[f"lcf_astar_q{q_inv:g}"] = ocf.fit_r(p["fc_astar"], h["test"])
                row[f"lcf_kc_only_q{q_inv:g}"] = ocf.fit_r(p["fc_kc_only"], h["test"])
                row[f"lcf_full_q{q_inv:g}"] = ocf.fit_r(p["fc_full"], h["test"])
            except Exception as e:                                  # noqa: BLE001
                row[f"lcf_error_q{q_inv:g}"] = str(e)
        try:
            cr = pipeline_crrp(h["train_shrunk"], W, C)
            row["crrp_full"] = ocf.fit_r(cr["full"], h["test"]) if cr["full"] is not None else None
            row["crrp_L0"] = ocf.fit_r(cr["L0"], h["test"]) if cr["L0"] is not None else None
        except Exception as e:                                      # noqa: BLE001
            row["crrp_error"] = str(e)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    # subject swap with the A* model (q_inv 10): model of subject i vs test FC of subject j
    k = min(10, len(halves))
    fits = [ocf.fc_model(ocf.astar_from_fc(halves[i]["train_shrunk"], q=10.0), 10.0 * np.eye(n)) for i in range(k)]
    swap = [[ocf.fit_r(fits[i], halves[j]["test"]) for j in range(k)] for i in range(k)]
    _save("E7", {"n_subjects": len(halves), "sc_kappa": best_k, "rows": rows, "swap_astar": swap,
                 "sites": d["site"].tolist(), "tr": d["tr"].tolist()})


if __name__ == "__main__":
    main()
