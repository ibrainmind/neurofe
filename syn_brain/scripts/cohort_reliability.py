"""Cohort reliability study: are fitted local parameters (a, k) reliable measurements?

Pre-registration: syn_brain/docs/cohort_reliability_prereg.txt (2026-12-15, thresholds fixed
before any cohort fitting). Pipeline frozen = k-scaling attempt 2 (scripts/k_scaling.py),
applied one session per row: bounded z = B*tanh(u) parameters, per-row data-driven init with
free polarity, per-row relative loss, convergence gate 0.5.

Fit rows per depth session: full, half1/half2 (own init), half1/half2 (shared full-session
init, the O2b circularity control). Per scalp session: full. ~1938 rows total, fitted in
chunked batched Adam passes (the Euler loop is dispatch-bound, so a chunk costs about one
simulation per iteration regardless of rows), cached per chunk, resumable.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.cohort_reliability --root <epochs_dir>
    ... --analyse            # outcomes O0-O5 from cached chunks
    ... --limit 6 --iters 30 # smoke test (plumbing only, never reported)

RECORDED LOADER FACTS (prereg permits loader adaptation only): the release's _epochs.tsv has
no per-trial status column (duration/zero_time/trial_type only), so trial exclusion is by the
channel-level status flags alone; all epochs files are 1 kHz, -300..+700 ms. Sessions whose
sampling rate is not 1000 Hz would be excluded and counted (none expected).
"""
from __future__ import annotations
import argparse, glob, json, os, re, time
import numpy as np
import torch
from scipy.stats import wilcoxon, spearmanr, rankdata
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
from syn_brain.scripts.ccep_replicate import NpyEpochs
from syn_brain.scripts.k_scaling import (one_node_net, RESP, BASE, STIM, B_SHARED, B_K,
                                         GATE, PULSE_MS, T_MS, WARM_MS, FIT_NAMES)

ITERS, LR = 400, 0.05
CHUNK = 450
MIN_TRIALS = 16          # prereg section 1: >= 8 good trials per half
OUT = RESULTS_DIR / "cohort_reliability"
PARAMS = list(FIT_NAMES) + ["k"]          # a, b, c1..c4, k -- all free per row


# ---------------------------------------------------------------- data -> fit rows
def all_sessions(root):
    out = []
    for mod in ("ieeg", "eeg"):
        for f in sorted(glob.glob(os.path.join(root, f"sub-*/{mod}/*_epochs.npy"))):
            sub = os.path.basename(f).split("_")[0]
            site, cur = "", np.nan
            j = f.replace("_epochs.npy", "_epochs.json")
            if os.path.exists(j):
                m = re.match(r"Stimulation of\s+(\S+)\s+([\d.]+)\s*ma",
                             json.load(open(j)).get("Description", ""), re.I)
                if m:
                    site, cur = m.group(1), float(m.group(2))
            out.append(dict(sub=sub, mod=mod, npy=f, site=site, cur=cur,
                            ses=os.path.basename(f)[:-len("_epochs.npy")]))
    return out


def traces_for(sess):
    """(full, half1, half2) baselined responder traces for one session, or None.

    Responder channel chosen ONCE from all trials (declared shared information). Depth
    sessions exclude the stimulated contact (largest early response); scalp has no such
    contact. Halves are interleaved even/odd trial index -- deterministic, no RNG.
    """
    ep = NpyEpochs(sess["npy"], drop_bad=True)
    sf = float(ep.info["sfreq"])
    if abs(sf - 1000.0) > 1e-6:
        return None, "sfreq"
    if len(ep) < MIN_TRIALS:
        return None, "trials"
    t, d = ep.times, ep.get_data()
    w = lambda a, b: (t >= a) & (t < b)
    dd = d - d[:, :, w(*BASE)].mean(2, keepdims=True)
    amp = np.abs(dd[:, :, w(*RESP)]).mean((0, 2))
    if sess["mod"] == "ieeg":
        stim = int(np.argmax(np.abs(d[:, :, w(*STIM)]).mean((0, 2))))
        amp = amp.copy(); amp[stim] = -1
    ch = int(np.argmax(amp))
    x = dd[:, ch, :][:, w(*RESP)]                      # (trials, 230)
    full, h1, h2 = x.mean(0), x[0::2].mean(0), x[1::2].mean(0)
    rms = float(np.sqrt((full ** 2).mean()))
    if not np.isfinite(rms) or rms < 1e-30:
        return None, "flat"
    return dict(full=full, h1=h1, h2=h2, chan=ep.ch_names[ch],
                n_trials=len(ep), rms=rms), None


# ---------------------------------------------------------------- batched init grid
def grid_sims():
    """Simulate the 84-point (a, b) init grid ONCE -- it is data-independent."""
    grid = [(la, lb) for la in np.linspace(-1.8, 0.4, 12) for lb in np.linspace(-1.2, 1.2, 7)]
    K = len(grid)
    th = {q: torch.full((K,), float(ds.NOMINAL_EFF[q]), dtype=torch.float64)
          for q in ds.PARAM_NAMES}
    th["a"] = torch.tensor([ds.NOMINAL_EFF["a"] * np.exp(la) for la, _ in grid])
    th["b"] = torch.tensor([ds.NOMINAL_EFF["b"] * np.exp(lb) for _, lb in grid])
    pr = ds.Protocol(ki=np.ones((K, 1)), amp=np.ones(K), pulse=PULSE_MS, T=T_MS,
                     warmup_ms=WARM_MS)
    with torch.no_grad():
        e = ds.run(th, one_node_net(), pr, noise_scale=0.0)
    sl = slice(PULSE_MS[0] + int(RESP[0] * 1000) - 10, None)
    sims = ds.baseline_correct(e.mean(1))[:, 0, sl].numpy()
    return np.array(grid), sims


def init_from_grid(trace, grid, sims):
    """Best |corr| grid point for one trace: (corr, la, lb, sign). Vectorised, no sim."""
    L = len(trace)
    sm = sims[:, :L]
    yn = trace / max(np.sqrt((trace ** 2).mean()), 1e-30)
    r = np.sqrt((sm ** 2).mean(1))
    ok = np.isfinite(r) & (r > 1e-20)
    c = np.zeros(len(sm))
    c[ok] = (sm[ok] / r[ok, None]) @ yn / L / 1.0
    # proper normalised correlation: subtract means
    smz = sm[ok] - sm[ok].mean(1, keepdims=True)
    yz = yn - yn.mean()
    c = np.zeros(len(sm))
    c[ok] = (smz @ yz) / np.maximum(np.sqrt((smz ** 2).sum(1) * (yz ** 2).sum()), 1e-30)
    i = int(np.argmax(np.abs(c)))
    return float(abs(c[i])), float(grid[i][0]), float(grid[i][1]), float(np.sign(c[i]) or 1.0)


# ---------------------------------------------------------------- batched fitting
def fit_chunk(rows, log, tag):
    """rows: list of dicts with trace (already polarity-corrected, unit rms) and init
    (la, lb). All 7 parameters free per row. Returns fitted params + final losses."""
    torch.manual_seed(0)
    B = len(rows)
    L = max(len(r["trace"]) for r in rows)
    y = torch.tensor(np.stack([np.pad(r["trace"], (0, L - len(r["trace"]))) for r in rows]),
                     dtype=torch.float64)
    z0 = np.zeros((B, 6))
    z0[:, 0] = [r["la"] for r in rows]
    z0[:, 1] = [r["lb"] for r in rows]
    u_sh = torch.tensor(np.arctanh(np.clip(z0 / B_SHARED, -0.99, 0.99)),
                        dtype=torch.float64, requires_grad=True)
    u_k = torch.zeros(B, dtype=torch.float64, requires_grad=True)
    net = one_node_net()
    proto = ds.Protocol(ki=np.ones((B, 1)), amp=np.ones(B), pulse=PULSE_MS, T=T_MS,
                        warmup_ms=WARM_MS)
    sl = slice(PULSE_MS[0] + int(RESP[0] * 1000) - 10, None)
    opt = torch.optim.Adam([u_sh, u_k], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR * .05)
    t0 = time.time()
    for it in range(ITERS):
        th = {p_: torch.tensor(float(ds.NOMINAL_EFF[p_]), dtype=torch.float64)
              for p_ in ds.PARAM_NAMES}
        z_sh = B_SHARED * torch.tanh(u_sh)
        for j, p_ in enumerate(FIT_NAMES):
            th[p_] = ds.NOMINAL_EFF[p_] * torch.exp(z_sh[:, j])
        th["k"] = ds.NOMINAL_EFF["k"] * torch.exp(B_K * torch.tanh(u_k))
        e = ds.run(th, net, proto, noise_scale=0.0, grad_warmup_ms=100)
        sim = ds.baseline_correct(e.mean(1))[:, 0, sl]
        sim = sim[:, :L] if sim.shape[1] >= L else torch.nn.functional.pad(
            sim, (0, L - sim.shape[1]))
        sim = sim / sim.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-12)
        loss_row = (sim - y).pow(2).mean(1) / y.pow(2).mean(1).clamp(min=1e-30)
        loss = loss_row.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0 or it == ITERS - 1:
            log.info("  [%s] it %3d (%5.0fs) mean row loss %.4f", tag, it,
                     time.time() - t0, float(loss_row.mean()))
    with torch.no_grad():
        z_sh = (B_SHARED * torch.tanh(u_sh)).numpy()
        zk = (B_K * torch.tanh(u_k)).numpy()
    fitted = {p_: ds.NOMINAL_EFF[p_] * np.exp(z_sh[:, j]) for j, p_ in enumerate(FIT_NAMES)}
    fitted["k"] = ds.NOMINAL_EFF["k"] * np.exp(zk)
    atb = np.c_[np.abs(np.tanh(u_sh.detach().numpy())) > 0.99,
                np.abs(np.tanh(u_k.detach().numpy()))[:, None] > 0.99]
    return fitted, loss_row.detach().numpy(), atb


def build_rows(root, log, limit=0):
    sessions = all_sessions(root)
    if limit:
        # smoke: a few depth + scalp sessions
        ie = [s for s in sessions if s["mod"] == "ieeg"][:limit]
        ee = [s for s in sessions if s["mod"] == "eeg"][:max(1, limit // 3)]
        sessions = ie + ee
    grid, sims = grid_sims()
    rows, excluded = [], []
    for s in sessions:
        tr, why = traces_for(s)
        if tr is None:
            excluded.append((s["ses"], s["mod"], why)); continue
        arms = ([("full", "full", None), ("h1_own", "h1", None), ("h2_own", "h2", None),
                 ("h1_shared", "h1", "full"), ("h2_shared", "h2", "full")]
                if s["mod"] == "ieeg" else [("full", "full", None)])
        inits = {key: init_from_grid(tr[key], grid, sims) for key in ("full", "h1", "h2")
                 if key in tr and (s["mod"] == "ieeg" or key == "full")}
        for arm, key, init_key in arms:
            corr, la, lb, sg = inits[init_key or key]
            y = tr[key] * sg
            y = y / max(np.sqrt((y ** 2).mean()), 1e-30)
            rows.append(dict(sub=s["sub"], ses=s["ses"], mod=s["mod"], site=s["site"],
                             cur=s["cur"], arm=arm, chan=tr["chan"],
                             n_trials=tr["n_trials"], rms=tr["rms"],
                             init_corr=corr, la=la, lb=lb, sign=sg, trace=y))
    log.info("sessions used: %d   excluded: %d %s", len({r['ses'] for r in rows}),
             len(excluded), [e for e in excluded[:5]])
    log.info("fit rows: %d  (depth full %d, halves own %d, halves shared %d, scalp %d)",
             len(rows),
             sum(r["arm"] == "full" and r["mod"] == "ieeg" for r in rows),
             sum(r["arm"] in ("h1_own", "h2_own") for r in rows),
             sum(r["arm"] in ("h1_shared", "h2_shared") for r in rows),
             sum(r["mod"] == "eeg" for r in rows))
    ic = np.array([r["init_corr"] for r in rows if r["arm"] == "full"])
    log.info("init |corr| (full rows): median %.2f  min %.2f", np.median(ic), ic.min())
    return rows


def run_fits(root, log, limit=0, iters=None):
    global ITERS
    if iters:
        ITERS = iters
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows(root, log, limit)
    tag0 = "smoke_" if limit else ""
    meta_keys = ("sub", "ses", "mod", "site", "cur", "arm", "chan",
                 "n_trials", "rms", "init_corr", "la", "lb", "sign")
    for c0 in range(0, len(rows), CHUNK):
        ci = c0 // CHUNK
        f = OUT / f"{tag0}chunk{ci:03d}.npz"
        chunk = rows[c0:c0 + CHUNK]
        if f.exists():
            log.info("chunk %d exists, skipping", ci); continue
        log.info("chunk %d: %d rows", ci, len(chunk))
        fitted, losses, atb = fit_chunk(chunk, log, f"c{ci}")
        np.savez_compressed(
            f, loss=losses, at_bound=atb,
            **{p_: fitted[p_] for p_ in PARAMS},
            **{m: np.array([r[m] for r in chunk]) for m in meta_keys})
        log.info("chunk %d saved: gate pass %d/%d", ci,
                 int((losses <= GATE).sum()), len(chunk))
    log.info("ALL FITS DONE")


# ---------------------------------------------------------------- outcomes O0-O5
def load_all(smoke=False):
    pat = "smoke_chunk*.npz" if smoke else "chunk*.npz"
    fs = sorted(glob.glob(str(OUT / pat)))
    if not fs:
        raise SystemExit("no chunks found")
    cols = {}
    for f in fs:
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            cols.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in cols.items()}


def per_subject_rho(d, subs, x, y, mask, min_n=5, partial=None):
    """Per-subject Spearman(x, y) over mask rows; returns {sub: rho}."""
    out = {}
    for s in np.unique(subs[mask]):
        m = mask & (subs == s)
        if m.sum() < min_n:
            continue
        if np.std(x[m]) == 0 or np.std(y[m]) == 0:
            continue
        if partial is None:
            out[str(s)] = float(spearmanr(x[m], y[m]).statistic)
        else:
            X, Y, Z = rankdata(x[m]), rankdata(y[m]), rankdata(partial[m])
            Zm = np.c_[np.ones(m.sum()), Z]
            rx = X - Zm @ np.linalg.lstsq(Zm, X, rcond=None)[0]
            ry = Y - Zm @ np.linalg.lstsq(Zm, Y, rcond=None)[0]
            den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
            if den < 1e-30:
                continue
            out[str(s)] = float((rx * ry).sum() / den)
    return out


def summarise(rhos, name, log, thr):
    v = np.array(list(rhos.values()))
    if len(v) < 10:
        log.info("  %-22s NO USABLE COHORT (%d subjects < 10)", name, len(v))
        return dict(n=len(v), verdict="NO_USABLE_COHORT")
    p = wilcoxon(v).pvalue
    med = float(np.median(v))
    ok = med >= thr and p < 0.05
    log.info("  %-22s median rho %+.3f  subjects %d  p %.2e  -> %s",
             name, med, len(v), p, "PASS" if ok else "no")
    return dict(n=len(v), median=med, p=float(p), passes=bool(ok))


def analyse(log, smoke=False):
    d = load_all(smoke)
    subs, arm, mod, ses = d["sub"], d["arm"], d["mod"], d["ses"]
    gated = d["loss"] <= GATE
    res = {"GATE": GATE}
    idx = {(str(s), str(a), str(m)): i for i, (s, a, m) in enumerate(zip(ses, arm, mod))}

    log.info("=" * 72)
    full_i = (arm == "full") & (mod == "ieeg")
    full_e = (arm == "full") & (mod == "eeg")
    log.info("O0 GATE CENSUS  depth %d/%d (%.0f%%)  scalp %d/%d (%.0f%%)",
             gated[full_i].sum(), full_i.sum(), 100 * gated[full_i].mean(),
             gated[full_e].sum(), full_e.sum(), 100 * gated[full_e].mean())
    for m_, name in ((full_i, "depth"), (full_e, "scalp")):
        q = np.percentile(d["loss"][m_], [10, 50, 90])
        log.info("   %s loss p10/p50/p90: %.3f %.3f %.3f", name, *q)
    res["O0"] = dict(depth=[int(gated[full_i].sum()), int(full_i.sum())],
                     scalp=[int(gated[full_e].sum()), int(full_e.sum())])

    def pair_arrays(a1, a2):
        """Align two arms by session; returns (sess_idx1, sess_idx2) row indices."""
        i1 = {str(s): i for i, s in enumerate(ses) if arm[i] == a1 and mod[i] == "ieeg"}
        i2 = {str(s): i for i, s in enumerate(ses) if arm[i] == a2 and mod[i] == "ieeg"}
        common = sorted(set(i1) & set(i2))
        return np.array([i1[s] for s in common]), np.array([i2[s] for s in common])

    # ---- O1 split-half (own init), both halves gated
    log.info("O1 SPLIT-HALF RELIABILITY (own init; RELIABLE: median rho>=0.6 & p<.05)")
    res["O1"] = {}
    j1, j2 = pair_arrays("h1_own", "h2_own")
    ok12 = gated[j1] & gated[j2]
    log.info("   sessions with both halves gated: %d/%d", ok12.sum(), len(j1))
    for p_ in PARAMS:
        rhos = per_subject_rho(d, subs[j1], d[p_][j1], d[p_][j2], ok12)
        res["O1"][p_] = summarise(rhos, p_, log, 0.6)
        rhos_p = per_subject_rho(d, subs[j1], d[p_][j1], d[p_][j2], ok12,
                                 partial=d["rms"][j1])
        if len(rhos_p) >= 10:
            res["O1"][p_]["median_partial_rms"] = float(np.median(list(rhos_p.values())))
    P1 = res["O1"].get("a", {}).get("passes") and res["O1"].get("k", {}).get("passes")
    P2 = not any(res["O1"].get(x, {}).get("passes") for x in ("b", "c1", "c2", "c3", "c4"))
    usable = all("passes" in res["O1"].get(x, {}) for x in ("a", "k"))
    res["O1"]["verdict"] = ("NO_USABLE_COHORT" if not usable else
                            "CONFIRMED" if (P1 and P2) else
                            "REFUTED" if not P1 else "MIXED")
    log.info("   O1 VERDICT: %s (P1=%s P2=%s)", res["O1"]["verdict"], P1, P2)

    # ---- O2 circularity controls
    log.info("O2 CIRCULARITY CONTROLS")
    res["O2"] = {}
    for nm, (xk, yk) in (("init_only_la", ("la", "la")), ("init_only_lb", ("lb", "lb"))):
        rhos = per_subject_rho(d, subs[j1], d[xk][j1], d[yk][j2], ok12)
        v = np.array(list(rhos.values()))
        res["O2"][nm] = float(np.median(v)) if len(v) else None
        log.info("  %-22s median rho %s", nm,
                 f"{np.median(v):+.3f}" if len(v) else "n/a")
    s1, s2 = pair_arrays("h1_shared", "h2_shared")
    oks = gated[s1] & gated[s2]
    for p_ in ("a", "k", "b"):
        rhos = per_subject_rho(d, subs[s1], d[p_][s1], d[p_][s2], oks)
        v = np.array(list(rhos.values()))
        res["O2"][f"shared_init_{p_}"] = float(np.median(v)) if len(v) else None
        log.info("  shared-init %-10s median rho %s", p_,
                 f"{np.median(v):+.3f}" if len(v) else "n/a")

    # ---- O3 cross-run stability (full fits, repeat-run sites)
    log.info("O3 CROSS-RUN STABILITY (independent per-run full fits, gated only)")
    bysite = {}
    for i in np.where(full_i & gated)[0]:
        if d["site"][i]:
            bysite.setdefault((str(subs[i]), str(d["site"][i])), []).append(i)
    diffp, samep = [], []
    for key, ii in bysite.items():
        if len(ii) < 2:
            continue
        ii = sorted(ii, key=lambda i: d["cur"][i])
        lo, hi = ii[0], ii[-1]
        rec = {p_: abs(float(np.log(d[p_][hi] / d[p_][lo]))) for p_ in PARAMS}
        rec["k_signed"] = float(np.log(d["k"][hi] / d["k"][lo]))
        (diffp if d["cur"][hi] > d["cur"][lo] else samep).append(rec)
    log.info("   gated repeat pairs: %d different-current, %d same-current",
             len(diffp), len(samep))
    res["O3"] = {"n_diff": len(diffp), "n_same": len(samep)}
    if len(diffp) >= 6:
        kv = np.array([r["k"] for r in diffp])
        for p_ in FIT_NAMES:
            pv = np.array([r[p_] for r in diffp])
            w = wilcoxon(pv - kv).pvalue
            res["O3"][p_] = dict(med_logratio=float(np.median(pv)),
                                 vs_k_p=float(w), more_stable=bool(np.median(pv - kv) < 0))
            log.info("  %-4s med |log ratio| %.3f  vs k %.3f  p %.3f", p_,
                     np.median(pv), np.median(kv), w)
        pos = np.array([r["k_signed"] for r in diffp]) > 0
        res["O3"]["k_pos_frac"] = float(pos.mean())
        log.info("  k moves with current in %.0f%% of pairs (descriptive)", 100 * pos.mean())
    else:
        log.info("   too few gated pairs for P3; descriptive only")

    # ---- O4 cross-modality
    log.info("O4 CROSS-MODALITY depth vs scalp (TRACKS: median rho>=0.5 & p<.05)")
    res["O4"] = {}
    iD = {str(s): i for i, s in enumerate(ses) if arm[i] == "full" and mod[i] == "ieeg"}
    # scalp sessions share the run name apart from modality folder; ses string is identical
    iS = {str(s): i for i, s in enumerate(ses) if arm[i] == "full" and mod[i] == "eeg"}
    common = sorted(set(iD) & set(iS))
    if common:
        jD = np.array([iD[s] for s in common]); jS = np.array([iS[s] for s in common])
        okm = gated[jD] & gated[jS]
        log.info("   sessions dual-gated: %d/%d", okm.sum(), len(common))
        for p_ in PARAMS:
            rhos = per_subject_rho(d, subs[jD], d[p_][jD], d[p_][jS], okm)
            res["O4"][p_] = summarise(rhos, p_, log, 0.5)
    else:
        log.info("   no matched scalp sessions found (ses naming mismatch?)")

    # ---- O5 gate validity: full loss vs split-half discrepancy (all, ungated too)
    log.info("O5 GATE VALIDITY (loss predicts split-half discrepancy; expect rho>0)")
    res["O5"] = {}
    iF = {str(s): i for i, s in enumerate(ses) if arm[i] == "full" and mod[i] == "ieeg"}
    commonF = sorted(set(iF) & {str(ses[i]) for i in j1})
    sesj1 = {str(ses[i]): n for n, i in enumerate(j1)}
    jF = np.array([iF[s] for s in commonF])
    n1 = np.array([j1[sesj1[s]] for s in commonF]); n2 = np.array([j2[sesj1[s]] for s in commonF])
    allm = np.ones(len(jF), bool)
    for p_ in ("a", "k"):
        disc = np.abs(np.log(d[p_][n1] / d[p_][n2]))
        rhos = per_subject_rho(d, subs[jF], d["loss"][jF], disc, allm)
        v = np.array(list(rhos.values()))
        if len(v) >= 10:
            p = wilcoxon(v).pvalue
            ok = np.median(v) > 0 and p < 0.05
            res["O5"][p_] = dict(median=float(np.median(v)), p=float(p), passes=bool(ok))
            log.info("  %-4s median rho %+.3f  p %.2e  -> %s", p_, np.median(v), p,
                     "PASS" if ok else "no")
        else:
            res["O5"][p_] = dict(n=len(v), verdict="NO_USABLE_COHORT")

    # ---- at-bound fractions (interpretability guard)
    atb = d["at_bound"]
    res["at_bound"] = {}
    gi = gated & (mod == "ieeg")
    for j, p_ in enumerate(PARAMS):
        fr = float(atb[gi, j].mean()) if gi.sum() else float("nan")
        res["at_bound"][p_] = fr
        if fr > 0.5:
            log.info("  WARNING %s at bound in %.0f%% of gated fits -> NOT INTERPRETABLE",
                     p_, 100 * fr)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    log.info("summary written: %s", OUT / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iters", type=int, default=0)
    a = ap.parse_args()
    log = get_logger("cohort_reliability")
    if a.analyse:
        analyse(log, smoke=bool(a.limit))
    else:
        if not a.root:
            raise SystemExit("--root required for fitting")
        run_fits(a.root, log, a.limit, a.iters)


if __name__ == "__main__":
    main()
