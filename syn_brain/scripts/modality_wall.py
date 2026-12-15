"""Modality-wall study: does modelling volume conduction let scalp recover the depth fit?

Pre-registration: docs/modality_wall_prereg.txt (2026-12-15, frozen before any multichannel
fitting). Baseline to beat: study A's O4 -- single-channel scalp fits share NOTHING with depth
fits of the same events (median per-subject rho +0.000).

Per session: a 10-node subnetwork (stimulated parcel + 9 strongest SC neighbours), driven at
the stimulated parcel, projected through a per-subject sphere-model leadfield to ALL good
scalp channels (common average reference on data and leadfield alike), fitted to the
trial-averaged multichannel response. Ground truth for validation = study A's gated depth
fits. Every session is one row of a batched pass -- diffsim now accepts per-row (B, N, N)
connectivity (equivalence vs individual runs verified bit-identical).

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.modality_wall --stage leadfields
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.modality_wall --stage full
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.modality_wall --stage halves
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.modality_wall --stage analyse
"""
from __future__ import annotations
import argparse, glob, json, os, re, time
import numpy as np
import torch
from scipy.stats import wilcoxon, spearmanr, rankdata
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_raw, normalise_sc
from syn_brain.scripts.ccep_replicate import NpyEpochs
from syn_brain.scripts.cohort_reliability import grid_sims, init_from_grid
from syn_brain.scripts.k_scaling import RESP, BASE, PULSE_MS

ROOT = "syn_brain/data/osf_ccep/ccepcoreg/derivatives/epochs"
OUT = RESULTS_DIR / "modality_wall"
COHORT = RESULTS_DIR / "cohort_reliability"
NAMES9 = ("a", "b", "g", "c1", "c2", "c3", "c4", "mu", "k")
N_SUB = 10                      # stimulated parcel + 9 neighbours
GSTAR, GATE = 30.0, 0.5
ITERS, LR = 400, 0.03
T_MS, WARM_MS, GRADW = 400, 300, 150     # laplacian coupling is 0 at uniform rest -> short warmup
CHUNK = 320                     # memory: hE autograd graph ~7 GB at 320 rows, fits in RAM
MIN_TRIALS = 16
SL = slice(PULSE_MS[0] + int(RESP[0] * 1000) - 10, None)   # identical to study A
L_WIN = 230


# ------------------------------------------------------------------ stage: leadfields
def build_leadfields(log):
    import pandas as pd, mne
    mne.set_log_level("ERROR")
    OUT.mkdir(parents=True, exist_ok=True)
    cen = pd.read_csv("syn_brain/external/Schaefer2018_200_7N_centroids.csv")[
        ["R", "A", "S"]].to_numpy(float)
    for subdir in sorted(glob.glob(f"{ROOT}/sub-*")):
        sub = os.path.basename(subdir)
        f_out = OUT / f"leadfield_{sub}.npz"
        if f_out.exists():
            continue
        try:
            t1 = pd.read_csv(glob.glob(f"{subdir}/ieeg/*space-T1w_electrodes.tsv")[0], sep="\t")
            mn = pd.read_csv(glob.glob(f"{subdir}/ieeg/*space-MNI*_electrodes.tsv")[0], sep="\t")
            el = pd.read_csv(glob.glob(f"{subdir}/eeg/*electrodes.tsv")[0], sep="\t")
            cs = json.load(open(glob.glob(f"{subdir}/eeg/*coordsystem.json")[0]))
        except (IndexError, FileNotFoundError):
            log.info("%s: missing electrode metadata, skipped", sub); continue
        common = [n for n in t1["name"] if n in set(mn["name"])]
        P_m = mn.set_index("name").loc[common, ["x", "y", "z"]].to_numpy(float)
        P_t = t1.set_index("name").loc[common, ["x", "y", "z"]].to_numpy(float)
        okp = np.isfinite(P_m).all(1) & np.isfinite(P_t).all(1)
        A, *_ = np.linalg.lstsq(np.c_[P_m[okp], np.ones(okp.sum())], P_t[okp], rcond=None)
        res = np.sqrt(((np.c_[P_m[okp], np.ones(okp.sum())] @ A - P_t[okp]) ** 2).sum(1)).mean()
        cen_t1 = np.c_[cen, np.ones(200)] @ A
        lm = cs["AnatomicalLandmarkCoordinates"]
        nas, lpa, rpa = [np.array(lm[k], float) / 1000 for k in ("NAS", "LPA", "RPA")]
        pos = {str(r["name"]): np.array([r["x"], r["y"], r["z"]], float) / 1000
               for _, r in el.iterrows() if np.isfinite([r["x"], r["y"], r["z"]]).all()}
        mont = mne.channels.make_dig_montage(ch_pos=pos, nasion=nas, lpa=lpa, rpa=rpa,
                                             coord_frame="mri")
        info = mne.create_info(list(pos), 1000., "eeg")
        info.set_montage(mont)
        trans = mne.transforms.get_ras_to_neuromag_trans(nas, lpa, rpa)
        rr = mne.transforms.apply_trans(trans, cen_t1 / 1000)
        sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info)
        r0 = np.array(sphere["r0"])
        v = rr - r0
        rad = np.linalg.norm(v, axis=1, keepdims=True)
        nn = v / rad
        Rin = sphere["layers"][0]["rad"] if sphere["layers"] else 0.08
        rr = r0 + v * np.minimum(1, 0.95 * Rin / rad)
        src = mne.setup_volume_source_space(pos={"rr": rr, "nn": nn}, sphere_units="m")
        fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sphere,
                                        eeg=True, meg=False)
        L3 = fwd["sol"]["data"].copy()                     # (C, 3*200) free orientation
        fwd = mne.convert_forward_solution(fwd, force_fixed=True)
        L = fwd["sol"]["data"]                             # (C, 200)
        np.savez_compressed(f_out, L=L, L3=L3, ch=np.array(info["ch_names"]),
                            affine_residual_mm=res, stim_names=np.array(common))
        log.info("%s: leadfield %s, affine residual %.3f mm", sub, L.shape, res)


# ------------------------------------------------------------------ session assembly
def stim_mni(subdir, site):
    import pandas as pd
    try:
        mn = pd.read_csv(glob.glob(f"{subdir}/ieeg/*space-MNI*_electrodes.tsv")[0], sep="\t")
    except IndexError:
        return None
    r = mn[mn["name"] == site]
    if len(r) != 1:
        return None
    xyz = r[["x", "y", "z"]].to_numpy(float)[0]
    return xyz if np.isfinite(xyz).all() else None


def build_rows(log, which, gated_full=None, attempt2=False):
    """Assemble fit rows. which='full' -> one row per usable session;
    'halves' -> h1+h2 rows for sessions in gated_full."""
    import pandas as pd
    cen = pd.read_csv("syn_brain/external/Schaefer2018_200_7N_centroids.csv")[
        ["R", "A", "S"]].to_numpy(float)
    counts, dist_full, _ = load_raw()
    sc_full = normalise_sc(counts)
    grid, sims = grid_sims()
    rows, skipped = [], {}
    for f in sorted(glob.glob(f"{ROOT}/sub-*/eeg/*_epochs.npy")):
        sub = os.path.basename(f).split("_")[0]
        ses = os.path.basename(f)[:-len("_epochs.npy")]
        if which == "halves" and ses not in gated_full:
            continue
        lf_file = OUT / f"leadfield_{sub}.npz"
        if not lf_file.exists():
            skipped[ses] = "no_leadfield"; continue
        j = f.replace("_epochs.npy", "_epochs.json").replace("/eeg/", "/ieeg/")
        jj = glob.glob(j) or glob.glob(f.replace("_epochs.npy", "_epochs.json"))
        site = None
        for cand in ([j] if os.path.exists(j) else []) + jj:
            m = re.match(r"Stimulation of\s+(\S+)", json.load(open(cand)).get("Description", ""), re.I)
            if m:
                site = m.group(1); break
        if site is None:
            skipped[ses] = "no_site"; continue
        xyz = stim_mni(os.path.dirname(os.path.dirname(f)), site)
        if xyz is None:
            skipped[ses] = "no_stim_coord"; continue
        p_star = int(np.argmin(((cen - xyz) ** 2).sum(1)))
        nbr = np.argsort(sc_full[p_star])[::-1]
        nbr = [n for n in nbr if n != p_star][:N_SUB - 1]
        nodes = np.array([p_star] + nbr)
        w_sub = normalise_sc(counts[np.ix_(nodes, nodes)])
        d_sub = dist_full[np.ix_(nodes, nodes)]
        ep = NpyEpochs(f, drop_bad=True)
        if len(ep) < MIN_TRIALS or abs(ep.info["sfreq"] - 1000.0) > 1e-6:
            skipped[ses] = "trials_or_sfreq"; continue
        t, dd = ep.times, ep.get_data()
        w = lambda a, b: (t >= a) & (t < b)
        dd = dd - dd[:, :, w(*BASE)].mean(2, keepdims=True)
        lf = np.load(lf_file, allow_pickle=False)
        name_to_row = {n: i for i, n in enumerate(lf["ch"])}
        keep = [i for i, n in enumerate(ep.ch_names) if n in name_to_row]
        if len(keep) < 32:
            skipped[ses] = "few_channels"; continue
        rows_keep = [name_to_row[ep.ch_names[i]] for i in keep]
        if attempt2:
            if "L3" not in lf.files:
                skipped[ses] = "no_L3"; continue
            cols = np.stack([lf["L3"][:, 3 * n:3 * n + 3] for n in nodes], 1)  # (C,10,3)
            L = cols[rows_keep]
            L = L - L.mean(0, keepdims=True)               # common average reference
        else:
            L = lf["L"][rows_keep][:, nodes]               # (C_s, 10)
            L = L - L.mean(0, keepdims=True)
        X = dd[:, keep, :][:, :, w(*RESP)]                 # (trials, C_s, 230)
        X = X - X.mean(1, keepdims=True)                   # average reference the data too
        arms = [("full", X)] if which == "full" else [("h1", X[0::2]), ("h2", X[1::2])]
        for arm, Xa in arms:
            Y = Xa.mean(0)                                 # (C_s, 230)
            fro = float(np.sqrt((Y ** 2).mean()))
            if not np.isfinite(fro) or fro < 1e-30:
                skipped[ses] = "flat"; continue
            # init + global sign on the strongest channel
            ch_star = int(np.argmax(np.abs(Y).mean(1)))
            tr = Y[ch_star]
            c_p, la_p, lb_p, _ = init_from_grid(tr, grid, sims)
            c_m, la_m, lb_m, _ = init_from_grid(-tr, grid, sims)
            sign = 1.0 if c_p >= c_m else -1.0
            corr, la, lb = (c_p, la_p, lb_p) if sign > 0 else (c_m, la_m, lb_m)
            y_sign = 1.0 if attempt2 else sign     # attempt 2: orientations absorb signs
            rows.append(dict(sub=sub, ses=ses, arm=arm, site=site, p_star=p_star,
                             nodes=nodes, w=w_sub, dist=d_sub, L=L,
                             y=(y_sign * Y) / fro, n_trials=len(Xa), rms=fro,
                             init_corr=corr, la=la, lb=lb, sign=sign))
    log.info("%s rows: %d   skipped: %d %s", which, len(rows), len(skipped),
             list(skipped.items())[:5])
    return rows


# ------------------------------------------------------------------ batched fit
def fit_chunk(rows, log, tag, attempt2=False):
    torch.manual_seed(0)
    B = len(rows)
    N = N_SUB
    Cmax = max(r["L"].shape[0] for r in rows)
    ki = np.zeros((B, N)); ki[:, 0] = 1.0                 # node 0 of each subnet is p*
    if attempt2:
        # variable projection: per-node orientation gains o (N*3) solved in closed form.
        # Precompute per row: GG[(nd),(me)] = sum_c G[c,n,d] G[c,m,e]  (30, 30)
        #                     Gy[(nd), t]  = sum_c G[c,n,d] y[c, t]    (30, T)
        GG = np.zeros((B, 3 * N, 3 * N)); Gy = np.zeros((B, 3 * N, L_WIN)); yy = np.zeros(B)
        for i, r in enumerate(rows):
            G = r["L"].reshape(r["L"].shape[0], 3 * N)     # (C, 30), node-major triples
            y = r["y"][:, :L_WIN]
            GG[i] = G.T @ G; Gy[i] = G.T @ y; yy[i] = (y ** 2).sum()
        GGT = torch.tensor(GG); GyT = torch.tensor(Gy); yyT = torch.tensor(yy)
        LpT = maskT = yT = None
    else:
        Lp = np.zeros((B, Cmax, N)); mask = np.zeros((B, Cmax))
        Y = np.zeros((B, Cmax, L_WIN))
        for i, r in enumerate(rows):
            c = r["L"].shape[0]
            Lp[i, :c] = r["L"]; mask[i, :c] = 1.0; Y[i, :c] = r["y"][:, :L_WIN]
        LpT = torch.tensor(Lp); maskT = torch.tensor(mask)[:, :, None]
        yT = torch.tensor(Y)
    wB = torch.stack([torch.tensor(r["w"], dtype=torch.float64) for r in rows])
    dB = torch.stack([torch.tensor(r["dist"], dtype=torch.float64) for r in rows])
    # NOTE: each row's subnet is ordered [p*, neighbours...], so a shared identity leadfield
    # in the Net exposes node signals; the true per-row leadfield is applied below.
    net = ds.Net(w_n=wB, dist=dB, lm_dm=torch.eye(N, dtype=torch.float64), n=N, c=N)
    proto = ds.Protocol(ki=ki, amp=np.ones(B), pulse=PULSE_MS, T=T_MS, warmup_ms=WARM_MS)
    # bounds and per-row recentring: z_eff = z_off + Bb * tanh(u)
    Bb = torch.tensor([np.log(5.0)] * 8 + [np.log(50.0)], dtype=torch.float64)
    z_off = np.zeros((B, 9))
    z_off[:, 0] = [r["la"] for r in rows]                 # a centred on its init (study-A lesson)
    z_off[:, 1] = [r["lb"] for r in rows]
    z_off[:, 2] = np.log(GSTAR / ds.NOMINAL_EFF["g"])     # g centred on g*
    z_offT = torch.tensor(z_off)
    u = torch.zeros((B, 9), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([u], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR * .05)
    t0 = time.time()
    for it in range(ITERS):
        z = z_offT + Bb * torch.tanh(u)
        th = {p_: torch.tensor(float(ds.NOMINAL_EFF[p_]), dtype=torch.float64)
              for p_ in ds.PARAM_NAMES}
        for jn, p_ in enumerate(NAMES9):
            th[p_] = ds.NOMINAL_EFF[p_] * torch.exp(z[:, jn])
        e = ds.run(th, net, proto, noise_scale=0.0, grad_warmup_ms=GRADW)
        nodes_sig = ds.baseline_correct(e.mean(1))[:, :, SL][:, :, :L_WIN]   # (B, N, T)
        if nodes_sig.shape[-1] < L_WIN:
            nodes_sig = torch.nn.functional.pad(nodes_sig, (0, L_WIN - nodes_sig.shape[-1]))
        if attempt2:
            s_ = nodes_sig                                  # (B, N, T)
            SS = torch.bmm(s_, s_.transpose(1, 2))          # (B, N, N)
            SSe = SS.repeat_interleave(3, 1).repeat_interleave(3, 2)
            AtA = GGT * SSe                                 # (B, 30, 30)
            s_e = s_.repeat_interleave(3, 1)                # (B, 30, T)
            Aty = (GyT * s_e).sum(-1)                       # (B, 30)
            lam = 1e-6 * torch.diagonal(AtA, dim1=1, dim2=2).sum(-1) / (3 * N)
            AtA = AtA + lam[:, None, None] * torch.eye(3 * N, dtype=torch.float64)
            o = torch.linalg.solve(AtA, Aty.unsqueeze(-1)).squeeze(-1)          # (B, 30)
            quad = (o * torch.bmm(AtA, o.unsqueeze(-1)).squeeze(-1)).sum(-1)
            loss_row = ((yyT - 2 * (o * Aty).sum(-1) + quad) / yyT).clamp(min=0)
        else:
            sim = torch.bmm(LpT, nodes_sig)                # (B, Cmax, T)
            sim = sim - sim.mean(-1, keepdim=True)         # per-channel baseline (offsets)
            sim = sim * maskT
            nrm = (sim ** 2).sum((1, 2)) / maskT.sum((1, 2)).squeeze(-1).clamp(min=1) / L_WIN
            sim = sim / nrm.sqrt().clamp(min=1e-12)[:, None, None]
            loss_row = ((sim - yT) ** 2 * maskT).sum((1, 2)) / ((yT ** 2) * maskT).sum((1, 2)).clamp(min=1e-30)
        loss = loss_row.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 50 == 0 or it == ITERS - 1:
            log.info("  [%s] it %3d (%5.0fs) mean row loss %.4f", tag, it,
                     time.time() - t0, float(loss_row.detach().mean()))
    with torch.no_grad():
        z = (z_offT + Bb * torch.tanh(u)).numpy()
    fitted = {p_: ds.NOMINAL_EFF[p_] * np.exp(z[:, jn]) for jn, p_ in enumerate(NAMES9)}
    atb = np.abs(np.tanh(u.detach().numpy())) > 0.99
    return fitted, loss_row.detach().numpy(), atb


def run_stage(which, log, limit=0, attempt2=False):
    OUT.mkdir(parents=True, exist_ok=True)
    pre = "2" if attempt2 else ""
    gated_full = None
    if which == "halves":
        gated_full = set()
        for f in sorted(glob.glob(str(OUT / f"full{pre}_chunk*.npz"))):
            z = np.load(f, allow_pickle=False)
            gated_full.update(z["ses"][z["loss"] <= GATE])
        log.info("halves stage: %d gated full sessions", len(gated_full))
    rows = build_rows(log, which, gated_full, attempt2=attempt2)
    if limit:
        rows = rows[:limit]
        log.info("SMOKE: truncated to %d rows", len(rows))
    meta = ("sub", "ses", "arm", "site", "p_star", "n_trials", "rms",
            "init_corr", "la", "lb", "sign")
    for c0 in range(0, len(rows), CHUNK):
        ci = c0 // CHUNK
        fo = OUT / f"{which}{pre}_chunk{ci:03d}.npz"
        if fo.exists():
            log.info("%s chunk %d exists, skipping", which, ci); continue
        chunk = rows[c0:c0 + CHUNK]
        log.info("%s%s chunk %d: %d rows", which, pre, ci, len(chunk))
        fitted, losses, atb = fit_chunk(chunk, log, f"{which[:1]}{pre}{ci}", attempt2=attempt2)
        np.savez_compressed(fo, loss=losses, at_bound=atb,
                            **{p_: fitted[p_] for p_ in NAMES9},
                            **{m: np.array([r[m] for r in chunk]) for m in meta})
        log.info("%s chunk %d saved: gate pass %d/%d", which, ci,
                 int((losses <= GATE).sum()), len(chunk))
    log.info("%s STAGE DONE", which.upper())


# ------------------------------------------------------------------ analysis M0-M4
def load_npz(pattern, base):
    cols = {}
    for f in sorted(glob.glob(str(base / pattern))):
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            cols.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in cols.items()} if cols else None


def per_subject_rho(subs, x, y, mask, min_n=5, partial=None):
    out = {}
    for s in np.unique(subs[mask]):
        m = mask & (subs == s)
        if m.sum() < min_n or np.std(x[m]) == 0 or np.std(y[m]) == 0:
            continue
        if partial is None:
            out[str(s)] = float(spearmanr(x[m], y[m]).statistic)
        else:
            X, Yr, Z = rankdata(x[m]), rankdata(y[m]), rankdata(partial[m])
            Zm = np.c_[np.ones(m.sum()), Z]
            rx = X - Zm @ np.linalg.lstsq(Zm, X, rcond=None)[0]
            ry = Yr - Zm @ np.linalg.lstsq(Zm, Yr, rcond=None)[0]
            den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
            if den > 1e-30:
                out[str(s)] = float((rx * ry).sum() / den)
    return out


def summar(rhos, name, log, thr):
    v = np.array(list(rhos.values()))
    if len(v) < 8:
        log.info("  %-28s NO USABLE COHORT (%d subjects < 8)", name, len(v))
        return dict(n=len(v))
    p = wilcoxon(v).pvalue
    log.info("  %-28s median rho %+.3f  subjects %d  p %.2e  (bar %.2f)",
             name, np.median(v), len(v), p, thr)
    return dict(n=len(v), median=float(np.median(v)), p=float(p),
                passes=bool(np.median(v) >= thr and p < 0.05))


def analyse(log, attempt2=False):
    pre = "2" if attempt2 else ""
    mw = load_npz(f"full{pre}_chunk*.npz", OUT)
    hv = load_npz(f"halves{pre}_chunk*.npz", OUT)
    dp = load_npz("chunk*.npz", COHORT)
    res = {}
    g_mw = mw["loss"] <= GATE
    log.info("=" * 72)
    log.info("M0 GATE CENSUS: multichannel scalp %d/%d (%.0f%%)  loss p10/50/90: %s",
             g_mw.sum(), len(g_mw), 100 * g_mw.mean(),
             np.round(np.percentile(mw["loss"], [10, 50, 90]), 3).tolist())
    res["M0"] = [int(g_mw.sum()), int(len(g_mw))]
    if g_mw.mean() < 0.30:
        log.info("M0 < 30%%: NO USABLE FITS (per prereg). Exploratory gate<=1.0: %d/%d",
                 (mw["loss"] <= 1.0).sum(), len(g_mw))
    # join with depth fits
    dmask = (dp["arm"] == "full") & (dp["mod"] == "ieeg") & (dp["loss"] <= GATE)
    d_idx = {str(s): i for i, s in enumerate(dp["ses"]) if dmask[i]}
    m_idx = {str(s): i for i, s in enumerate(mw["ses"]) if g_mw[i]}
    common = sorted(set(d_idx) & set(m_idx))
    log.info("sessions dual-gated (depth full + scalp multi): %d", len(common))
    jD = np.array([d_idx[s] for s in common], dtype=int)
    jM = np.array([m_idx[s] for s in common], dtype=int)
    allm = np.ones(len(common), bool)
    subs = mw["sub"][jM]
    for p_, thr, name in (("a", 0.5, "M1 a depth-vs-scalpMulti"),
                          ("k", 0.5, "M2 k depth-vs-scalpMulti")):
        rhos = per_subject_rho(subs, dp[p_][jD], mw[p_][jM], allm)
        res[name] = summar(rhos, name, log, thr)
        rp = per_subject_rho(subs, dp[p_][jD], mw[p_][jM], allm, partial=mw["rms"][jM])
        if len(rp) >= 8:
            log.info("    %-26s partial|rms median %+.3f", name, np.median(list(rp.values())))
    # sensitivity: exclude depth-at-bound a
    ab_depth = dp["at_bound"][:, 0]
    sens = ~ab_depth[jD]
    rhos = per_subject_rho(subs, dp["a"][jD], mw["a"][jM], sens)
    if rhos:
        v = np.array(list(rhos.values()))
        log.info("  M1 sensitivity (depth a not at bound): median %+.3f  subjects %d",
                 np.median(v), len(v))
    m1 = res.get("M1 a depth-vs-scalpMulti", {})
    verdict = ("WALL BROKEN" if m1.get("passes") else
               "WALL WEAKENED" if (m1.get("median", 0) >= 0.3 and m1.get("p", 1) < 0.05)
               else "pending M3")
    # M3 split-half of the multichannel scalp fit
    if hv is not None:
        i1 = {str(s): i for i, s in enumerate(hv["ses"]) if hv["arm"][i] == "h1"}
        i2 = {str(s): i for i, s in enumerate(hv["ses"]) if hv["arm"][i] == "h2"}
        ch = sorted(set(i1) & set(i2))
        j1 = np.array([i1[s] for s in ch]); j2 = np.array([i2[s] for s in ch])
        okh = (hv["loss"][j1] <= GATE) & (hv["loss"][j2] <= GATE)
        log.info("M3 sessions both halves gated: %d/%d", okh.sum(), len(ch))
        for p_ in ("a", "k"):
            rhos = per_subject_rho(hv["sub"][j1], hv[p_][j1], hv[p_][j2], okh)
            res[f"M3 {p_}"] = summar(rhos, f"M3 split-half {p_} (scalp multi)", log, 0.5)
        if verdict == "pending M3":
            m3 = res.get("M3 a", {})
            verdict = ("WALL STANDS (scalp reliable but different)" if m3.get("passes")
                       else "SEARCH/MODEL FAILURE (scalp multi not yet a measurement)")
    log.info("VERDICT (rules fixed in prereg): %s", verdict)
    res["verdict"] = verdict
    # M4 mechanism: does the fit use the network? report fitted g distribution
    gq = (np.percentile(mw["g"][g_mw], [10, 50, 90]) if g_mw.any() else [np.nan] * 3)
    log.info("M4 fitted g p10/50/90: %.1f %.1f %.1f (g*=30, bounds 6..150)", *gq)
    atb = mw["at_bound"][g_mw]
    for jn, p_ in enumerate(NAMES9):
        fr = float(atb[:, jn].mean())
        if fr > 0.5:
            log.info("  WARNING %s at bound in %.0f%% of gated fits", p_, 100 * fr)
    f_sum = OUT / ("summary_attempt2.json" if attempt2 else "summary.json")
    f_sum.write_text(json.dumps(res, indent=1, default=str))
    log.info("summary written: %s", f_sum)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["leadfields", "full", "halves", "analyse"])
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--attempt2", action="store_true")
    a = ap.parse_args()
    global ITERS
    if a.iters:
        ITERS = a.iters
    log = get_logger("modality_wall")
    if a.stage == "leadfields":
        build_leadfields(log)
    elif a.stage == "analyse":
        analyse(log, attempt2=a.attempt2)
    else:
        run_stage(a.stage, log, limit=a.limit, attempt2=a.attempt2)


if __name__ == "__main__":
    main()
