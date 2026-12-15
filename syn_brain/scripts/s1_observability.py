"""S1: is a hidden hippocampal node's excitability observable, and from which sensors?

Pre-registration: docs/s1_observability_prereg.txt (2026-12-15, frozen before any run).
12-node synthetic system (10 real cortical parcels + 2 hippocampal nodes), cortical
stimulation only, three sensor regimes:
    (i) direct: cortical delta rows + one hippocampal contact
   (ii) cortical-only: the observer question
  (iii) scalp: sub-01's sphere leadfield for the 12 sources
For each regime: CRB(a_hip) at 20 dB SNR (finite differences over the 10 log-parameters) AND
fitted recovery with the fix stack. Verdict labels: OBSERVABLE / INFORMATION-LIMITED /
SEARCH-LIMITED, rules in the prereg.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.s1_observability
"""
from __future__ import annotations
import glob, json, time
import numpy as np
import torch
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_raw, normalise_sc
from syn_brain.core.params import draw_teacher
from syn_brain.scripts.node1v2_study import AMPS, PULSE, T, WARM, WINDOW

OUT = RESULTS_DIR / "subcortex"
SEEDS = range(300, 308)
HIP_MNI = np.array([[-28.0, -22.0, -16.0], [28.0, -22.0, -16.0]])
N_CTX, N = 10, 12
GSTAR = 30.0
ITERS, LR, R_STARTS = 300, 0.03, 2
BOUND, B_K = np.log(5.0), np.log(50.0)
MU_GRID = 13
SNR = 10.0
PNAMES = ("a_ctx", "a_hip", "b", "g", "c1", "c2", "c3", "c4", "mu", "k")
GLOBALS = ("b", "g", "c1", "c2", "c3", "c4", "mu", "k")
L_WIN = WINDOW[1] - WINDOW[0]


def anatomy12():
    import pandas as pd
    counts, dist, _ = load_raw()
    idx = np.linspace(0, 199, N_CTX).round().astype(int)
    cen = pd.read_csv("syn_brain/external/Schaefer2018_200_7N_centroids.csv")[
        ["R", "A", "S"]].to_numpy(float)[idx]
    c12 = np.zeros((N, N)); c12[:N_CTX, :N_CTX] = counts[np.ix_(idx, idx)]
    d12 = np.zeros((N, N)); d12[:N_CTX, :N_CTX] = dist[np.ix_(idx, idx)]
    scale = np.median(counts[np.ix_(idx, idx)][counts[np.ix_(idx, idx)] > 0])
    for h, hx in enumerate(HIP_MNI):
        de = np.sqrt(((cen - hx) ** 2).sum(1))
        w = scale * np.exp(-de / 60.0)
        c12[N_CTX + h, :N_CTX] = c12[:N_CTX, N_CTX + h] = w
        d12[N_CTX + h, :N_CTX] = d12[:N_CTX, N_CTX + h] = 1.2 * de
    dhh = 1.2 * np.sqrt(((HIP_MNI[0] - HIP_MNI[1]) ** 2).sum())
    c12[10, 11] = c12[11, 10] = scale
    d12[10, 11] = d12[11, 10] = dhh
    return normalise_sc(c12), d12, cen, idx


def scalp_leadfield(cen_ctx):
    """185-channel sphere leadfield for the 12 sources, using sub-01's montage."""
    import pandas as pd, mne
    mne.set_log_level("ERROR")
    sub = "syn_brain/data/osf_ccep/ccepcoreg/derivatives/epochs/sub-01"
    t1 = pd.read_csv(glob.glob(f"{sub}/ieeg/*space-T1w_electrodes.tsv")[0], sep="\t")
    mn = pd.read_csv(glob.glob(f"{sub}/ieeg/*space-MNI*_electrodes.tsv")[0], sep="\t")
    common = [n for n in t1["name"] if n in set(mn["name"])]
    P_m = mn.set_index("name").loc[common, ["x", "y", "z"]].to_numpy(float)
    P_t = t1.set_index("name").loc[common, ["x", "y", "z"]].to_numpy(float)
    ok = np.isfinite(P_m).all(1) & np.isfinite(P_t).all(1)
    A, *_ = np.linalg.lstsq(np.c_[P_m[ok], np.ones(ok.sum())], P_t[ok], rcond=None)
    src_mni = np.r_[cen_ctx, HIP_MNI]
    src_t1 = np.c_[src_mni, np.ones(N)] @ A
    el = pd.read_csv(glob.glob(f"{sub}/eeg/*electrodes.tsv")[0], sep="\t")
    cs = json.load(open(glob.glob(f"{sub}/eeg/*coordsystem.json")[0]))
    lmk = cs["AnatomicalLandmarkCoordinates"]
    nas, lpa, rpa = [np.array(lmk[k], float) / 1000 for k in ("NAS", "LPA", "RPA")]
    pos = {str(r["name"]): np.array([r["x"], r["y"], r["z"]], float) / 1000
           for _, r in el.iterrows()}
    mont = mne.channels.make_dig_montage(ch_pos=pos, nasion=nas, lpa=lpa, rpa=rpa,
                                         coord_frame="mri")
    info = mne.create_info(list(pos), 1000., "eeg"); info.set_montage(mont)
    trans = mne.transforms.get_ras_to_neuromag_trans(nas, lpa, rpa)
    rr = mne.transforms.apply_trans(trans, src_t1 / 1000)
    sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info)
    r0 = np.array(sphere["r0"]); v = rr - r0
    rad = np.linalg.norm(v, axis=1, keepdims=True)
    Rin = sphere["layers"][0]["rad"]
    rr = r0 + v * np.minimum(1, 0.95 * Rin / rad)
    src = mne.setup_volume_source_space(pos={"rr": rr, "nn": v / rad}, sphere_units="m")
    fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sphere, eeg=True, meg=False)
    L = mne.convert_forward_solution(fwd, force_fixed=True)["sol"]["data"]
    return L - L.mean(0, keepdims=True)


def regimes(cen_ctx):
    r1 = np.zeros((N_CTX + 1, N)); r1[:N_CTX, :N_CTX] = np.eye(N_CTX); r1[N_CTX, N_CTX] = 1.0
    r2 = np.zeros((N_CTX, N)); r2[:, :N_CTX] = np.eye(N_CTX)
    r3 = scalp_leadfield(cen_ctx)
    return {"direct": r1, "cortical": r2, "scalp": r3}


def theta_rows(z, base):
    """z: (B, 10) log-params -> theta dict with per-row-per-node a."""
    B = z.shape[0]
    th = {k: torch.full((B,), float(ds.NOMINAL_EFF[k]), dtype=torch.float64)
          for k in ds.PARAM_NAMES}
    a_ctx = ds.NOMINAL_EFF["a"] * torch.exp(z[:, 0])
    a_hip = ds.NOMINAL_EFF["a"] * torch.exp(z[:, 1])
    mask_c = torch.zeros((1, N, 1), dtype=torch.float64); mask_c[0, :N_CTX, 0] = 1
    th["a"] = a_ctx[:, None, None] * mask_c + a_hip[:, None, None] * (1 - mask_c)
    for j, p_ in enumerate(GLOBALS):
        th[p_] = base[p_] * torch.exp(z[:, 2 + j])
    return th


def node_sims(z, net, n_sets, grad=False, gw=None):
    th = theta_rows(z, dict(ds.NOMINAL_EFF, g=GSTAR))
    thr = {}
    for k, v in th.items():
        if torch.is_tensor(v) and v.dim() == 1:
            thr[k] = v.repeat_interleave(len(AMPS))
        elif torch.is_tensor(v) and v.dim() == 3 and v.shape[0] > 1:
            thr[k] = v.repeat_interleave(len(AMPS), dim=0)
        else:
            thr[k] = v
    ki = np.zeros((n_sets * len(AMPS), N)); ki[:, 0] = 1.0
    pr = ds.Protocol(ki=ki, amp=np.tile(np.asarray(AMPS), n_sets), pulse=PULSE, T=T,
                     warmup_ms=WARM)
    if grad:
        e = ds.run(thr, net, pr, noise_scale=0.0, grad_warmup_ms=gw)
    else:
        with torch.no_grad():
            e = ds.run(thr, net, pr, noise_scale=0.0)
    return e.mean(1).reshape(n_sets, len(AMPS), N, -1)     # (sets, A, N, T)


def project(nodes_sig, R):
    """(sets, A, N, T) x (C, N) -> baselined, windowed (sets, A, C, Twin)."""
    s = torch.einsum("cn,bant->bact", torch.tensor(R, dtype=torch.float64), nodes_sig)
    return ds.baseline_correct(s)[..., WINDOW[0]:WINDOW[1]]


def main():
    log = get_logger("s1_observability")
    OUT.mkdir(parents=True, exist_ok=True)
    sc, d12, cen_ctx, idx = anatomy12()
    net = ds.Net(w_n=torch.tensor(sc), dist=torch.tensor(d12),
                 lm_dm=torch.eye(N, dtype=torch.float64), n=N, c=N)
    R = regimes(cen_ctx)
    log.info("anatomy: 10 cortical parcels %s + 2 hip; regimes: %s",
             idx.tolist(), {k: v.shape for k, v in R.items()})

    # teachers: truth z in the fitted coordinate system (log vs base)
    n_t = len(SEEDS)
    truth_z = np.zeros((n_t, 10))
    for i, s in enumerate(SEEDS):
        eff = draw_teacher(N, seed=s, spread=0.5).effective
        rng = np.random.default_rng(400 + s)
        truth_z[i, 0] = np.log(eff["a"] / ds.NOMINAL_EFF["a"])
        truth_z[i, 1] = rng.uniform(-0.5, 0.5)                     # a_hip independent
        for j, p_ in enumerate(GLOBALS):
            base = GSTAR if p_ == "g" else ds.NOMINAL_EFF[p_]
            truth_z[i, 2 + j] = np.log(eff[p_] * (GSTAR / ds.NOMINAL_EFF["g"] if p_ == "g" else 1)
                                       / base)
    tz = torch.tensor(truth_z)
    nodes_true = node_sims(tz, net, n_t)
    targets = {k: project(nodes_true, Rk) for k, Rk in R.items()}

    # ---- CRB by central finite differences over the 10 log-parameters
    h = 1e-3
    zs = [truth_z]
    for j in range(10):
        for sgn in (+1, -1):
            zp = truth_z.copy(); zp[:, j] += sgn * h; zs.append(zp)
    allz = torch.tensor(np.concatenate(zs, 0))
    sims = node_sims(allz, net, allz.shape[0]).reshape(21, n_t, len(AMPS), N, -1)
    crb = {}
    for k, Rk in R.items():
        proj = project(sims.reshape(21 * n_t, len(AMPS), N, -1), Rk).reshape(
            21, n_t, -1)
        J = (proj[1::2] - proj[2::2]) / (2 * h)                    # (10, n_t, obs)
        vals = []
        for i in range(n_t):
            sig = float(targets[k][i].pow(2).mean().sqrt()) / SNR
            F = (J[:, i] @ J[:, i].T) / sig ** 2
            C = torch.linalg.pinv(F)
            vals.append(100 * float(C[1, 1].sqrt()))               # a_hip, log-space -> ~%
        crb[k] = np.array(vals)
        log.info("CRB(a_hip) %-8s median %7.2f%%  worst %8.2f%%", k,
                 np.median(vals), np.max(vals))

    # ---- fits: 3 regimes x 8 teachers x R_STARTS, one batched custom loop
    # mu-init per (regime, teacher): node sims are regime-independent, project cheaply
    mus = np.linspace(0.5, 1.5, MU_GRID)
    zmu = np.tile(truth_z * 0, (MU_GRID, 1))                       # base params
    zmu = np.zeros((MU_GRID * 1, 10))
    zmu[:, PNAMES.index("mu") ] = np.log(mus)
    smu = node_sims(torch.tensor(zmu), net, MU_GRID)
    rows = []
    for k, Rk in R.items():
        pmu = project(smu, Rk)                                     # (MU_GRID, A, C, T)
        for i in range(n_t):
            y = targets[k][i]
            L = ((pmu - y[None]) ** 2).mean((1, 2, 3)) / (y ** 2).mean()
            z_mu0 = float(np.log(mus[int(np.argmin(L.numpy()))]))
            for r in range(R_STARTS):
                z0 = np.zeros(10); z0[PNAMES.index("mu")] = z_mu0
                if r > 0:
                    z0 = z0 + np.random.default_rng(1000 + i * 10 + r).normal(0, 0.25, 10)
                rows.append(dict(regime=k, teacher=i, start=r, z0=z0))
    B = len(rows)
    Cmax = max(Rk.shape[0] for Rk in R.values())
    Rpad = np.zeros((B, Cmax, N)); maskR = np.zeros((B, Cmax))
    Yp = torch.zeros((B, len(AMPS), Cmax, L_WIN), dtype=torch.float64)
    for ir, r in enumerate(rows):
        Rk = R[r["regime"]]; c = Rk.shape[0]
        Rpad[ir, :c] = Rk; maskR[ir, :c] = 1
        Yp[ir, :, :c] = targets[r["regime"]][r["teacher"]]
    RpT = torch.tensor(Rpad); mT = torch.tensor(maskR)[:, None, :, None]
    bounds = torch.tensor([BOUND] * 9 + [B_K], dtype=torch.float64)
    z0 = np.clip(np.stack([r["z0"] for r in rows]), -0.95 * bounds.numpy(), 0.95 * bounds.numpy())
    u = torch.tensor(np.arctanh(z0 / bounds.numpy()), dtype=torch.float64, requires_grad=True)
    torch.manual_seed(0)
    opt = torch.optim.Adam([u], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR * .05)
    ynorm = (Yp ** 2 * mT).sum((1, 2, 3)).clamp(min=1e-30)
    t0 = time.time()
    for it in range(ITERS):
        z = bounds * torch.tanh(u)
        ns = node_sims(z, net, B, grad=True, gw=200)               # (B, A, N, T)
        sim = torch.einsum("bcn,bant->bact", RpT, ns)
        sim = ds.baseline_correct(sim)[..., WINDOW[0]:WINDOW[1]] * mT
        loss_row = ((sim - Yp) ** 2 * mT).sum((1, 2, 3)) / ynorm
        loss = loss_row.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 50 == 0 or it == ITERS - 1:
            log.info("  it %3d (%5.0fs) loss median %.3e worst %.3e", it, time.time() - t0,
                     float(loss_row.detach().median()), float(loss_row.detach().max()))
    with torch.no_grad():
        zf = (bounds * torch.tanh(u)).numpy()
    lf = loss_row.detach().numpy()

    # restart selection + verdicts
    res = {}
    log.info("=" * 72)
    for k in R:
        sel = [i for i, r in enumerate(rows) if r["regime"] == k]
        zk = zf[sel].reshape(n_t, R_STARTS, 10)
        lk = lf[sel].reshape(n_t, R_STARTS)
        pick = lk.argmin(1)
        zw = zk[np.arange(n_t), pick]
        err = 100 * np.abs(np.exp(zw - truth_z) - 1)
        e_hip, e_ctx = err[:, 1], err[:, 0]
        iden_hip = np.median(e_hip) <= 10 and e_hip.max() <= 25
        iden_ctx = np.median(e_ctx) <= 10 and e_ctx.max() <= 25
        info_ok = np.median(crb[k]) <= 10
        verdict = ("OBSERVABLE" if iden_hip else
                   "INFORMATION-LIMITED" if not info_ok else "SEARCH-LIMITED")
        res[k] = dict(crb_med=float(np.median(crb[k])), ahip_med=float(np.median(e_hip)),
                      ahip_worst=float(e_hip.max()), actx_med=float(np.median(e_ctx)),
                      iden_hip=bool(iden_hip), iden_ctx=bool(iden_ctx), verdict=verdict)
        log.info("%-8s CRB(a_hip) %6.2f%% | fit a_hip med %6.2f%% worst %7.2f%% %s | "
                 "a_ctx med %6.2f%% %s | %s",
                 k, np.median(crb[k]), np.median(e_hip), e_hip.max(),
                 "ID" if iden_hip else "--", np.median(e_ctx),
                 "ID" if iden_ctx else "--", verdict)
    if not res["direct"]["iden_hip"]:
        log.info("GATE S1-A FAILED: direct-contact regime cannot identify a_hip; the "
                 "machinery, not the physics, is the blocker. No other verdicts stand.")
    else:
        log.info("GATE S1-A PASS. PRIMARY (observer question, cortical-only): %s",
                 res["cortical"]["verdict"])
    np.savez_compressed(OUT / "s1_observability.npz", truth_z=truth_z, z_fit=zf, loss=lf,
                        crb_direct=crb["direct"], crb_cortical=crb["cortical"],
                        crb_scalp=crb["scalp"],
                        rows=np.array([f"{r['regime']}|{r['teacher']}|{r['start']}"
                                       for r in rows]))
    log.info("saved %s", OUT / "s1_observability.npz")


if __name__ == "__main__":
    main()
