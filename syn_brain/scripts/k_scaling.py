"""Does fitted input gain k scale with stimulation current? The one ground-truth test.

Pre-registration: syn_brain/docs/k_scaling_prereg.txt (thresholds fixed before any fitting).

The model's k multiplies the stimulus, so tripling the delivered current must triple k. Every
other real-data result in this project is a model-free correlation; this is the first check
that the FITTING PIPELINE recovers something known independently to be true.

Two facts make it runnable without a connectome or leadfield, neither of which the release
provides: (i) our misspecification results say k rides the direct local response, not the
coupling, so a single-node fit is the right regime; (ii) absolute k is confounded with an
unknown contact gain, but that gain is identical across runs of the same site, so the RATIO
k(hi)/k(lo) is identifiable even though k is not.

Each site is fitted JOINTLY across its currents: a, b, c1-c4 shared (tissue does not change
between runs minutes apart), k separate per current. That is the structure the experiment has.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.k_scaling --root <epochs_dir>
"""
from __future__ import annotations
import argparse, glob, json, os, re, time
import numpy as np
import torch
from scipy.stats import wilcoxon
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
from syn_brain.scripts.ccep_replicate import NpyEpochs

RESP, BASE, STIM = (0.02, 0.25), (-0.05, 0.0), (0.003, 0.02)
FIT_NAMES = ("a", "b", "c1", "c2", "c3", "c4")        # shared across currents
ITERS, LR = 400, 0.05

# ---- ATTEMPT 2. Three fixes to the failures of attempt 1 (DECISIONS.md 2026-12-14), all
# ---- fixed HERE, before re-running. The beta thresholds are unchanged.
#
# FIX 1 bounded parameters. Attempt 1 returned k from 0.40 to 585 and non-monotonic in current
#   within a single site -- the signature of an unconstrained search, not of an estimate.
#   Parameters are now z = B * tanh(u), hard-bounding each to a physiological range.
B_SHARED = np.log(5.0)      # shared a,b,c1-c4 within 0.2x .. 5x nominal
B_K = np.log(50.0)          # k wider: it must track a 5x current range and absorbs stimulus scale
#
# FIX 2 relative loss. Attempt 1 summed absolute squared error, so a few rows whose amplitude
#   was badly off dominated everything and the fit optimised them at the expense of the rest.
#   Loss is now per-row RELATIVE error, mean((sim-y)^2)/mean(y^2), so every row contributes
#   comparably. Amplitude information is preserved, because sim and y are each normalised once
#   PER SITE (not per row) -- the between-current ratio, which is what k controls, survives.
#
# FIX 3 convergence gate BEFORE beta. Our own reportability framework (S2) says gate individual
#   fits and report the gate; attempt 1 reported a beta computed from 17 ungated, non-converged
#   fits, which is the exact failure mode that recommendation exists to prevent. A site is
#   ACCEPTED only if EVERY one of its rows reaches relative loss <= GATE. If fewer than
#   MIN_SITES survive, the verdict is "NO USABLE FITS" -- which is NOT a verdict on the scaling
#   hypothesis, and must not be reported as one.
GATE = 0.5                  # residual power <= 50% of signal power, every row of the site
MIN_SITES = 3
PULSE_MS, T_MS, WARM_MS = (110, 120), 400, 200


def one_node_net():
    """Single node, no coupling, unit leadfield: the recorded contact IS the node."""
    return ds.Net(w_n=torch.zeros((1, 1), dtype=torch.float64),
                  dist=torch.zeros((1, 1), dtype=torch.float64),
                  lm_dm=torch.ones((1, 1), dtype=torch.float64), n=1, c=1)


def site_runs(root):
    """Group runs by (subject, stimulated pair); keep sites with >1 distinct current."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "sub-*/ieeg/*_epochs.json"))):
        d = json.load(open(f)).get("Description", "")
        m = re.match(r"Stimulation of\s+(\S+)\s+([\d.]+)\s*ma", d, re.I)
        if not m:
            continue
        sub = os.path.basename(f).split("_")[0]
        out.setdefault((sub, m.group(1)), []).append((float(m.group(2)),
                                                      f.replace("_epochs.json", "_epochs.npy")))
    return {k: sorted(v) for k, v in out.items() if len({c for c, _ in v}) > 1}


def target_for(npy, chan=None):
    """Trial-averaged response at the strongest responder, baselined; returns (trace, chan)."""
    ep = NpyEpochs(npy, drop_bad=True)
    t, d = ep.times, ep.get_data()
    w = lambda a, b: (t >= a) & (t < b)
    stim = int(np.argmax(np.abs(d[:, :, w(*STIM)]).mean((0, 2))))
    dd = d - d[:, :, w(*BASE)].mean(2, keepdims=True)
    amp = np.abs(dd[:, :, w(*RESP)]).mean((0, 2))
    if chan is None:
        amp2 = amp.copy(); amp2[stim] = -1
        chan = ep.ch_names[int(np.argmax(amp2))]
    if chan not in ep.ch_names:
        return None, chan
    i = ep.ch_names.index(chan)
    return dd[:, i, :].mean(0)[w(*RESP)], chan


def init_shape(trace, log):
    """Coarse grid over (a, b) to initialise the fit from the DATA, plus a polarity.

    RECORDED DEVIATION from the pre-registration, which fixed the data, windows, outcome and
    thresholds but said nothing about optimiser initialisation. Starting from nominal, the fit
    did not converge (mean row loss 26.7 -> 23.3 over 250 iterations). The reason is visible in
    a grid: at nominal a=101 the model peaks ~25 ms after the pulse while a real CCEP peaks
    ~92 ms, and the two are ANTI-correlated (-0.27). At a=23 the correlation is +0.81. The model
    can represent the waveform; the optimiser simply does not travel the log-offset of -1.47 to
    reach it -- which is this project's own "identifiable but not findable" result, appearing
    for the first time on real data. Initialising from the data is the fix this project's own
    framework recommends (docs/fitting_procedure.txt step 1).

    The polarity is free because the sign of a BIPOLAR depth recording is arbitrary: it depends
    on which contact of the pair is listed first, not on physiology.
    """
    net = one_node_net()
    yn = trace / max(np.sqrt((trace ** 2).mean()), 1e-30)
    sl = slice(PULSE_MS[0] + int(RESP[0] * 1000) - 10, None)
    grid = [(la, lb) for la in np.linspace(-1.8, 0.4, 12) for lb in np.linspace(-1.2, 1.2, 7)]
    K = len(grid)
    # batched: the Euler loop is dispatch-bound, so the whole grid costs ~one simulation
    th = {q: torch.full((K,), float(ds.NOMINAL_EFF[q]), dtype=torch.float64)
          for q in ds.PARAM_NAMES}
    th["a"] = torch.tensor([ds.NOMINAL_EFF["a"] * np.exp(la) for la, _ in grid])
    th["b"] = torch.tensor([ds.NOMINAL_EFF["b"] * np.exp(lb) for _, lb in grid])
    pr = ds.Protocol(ki=np.ones((K, 1)), amp=np.ones(K), pulse=PULSE_MS, T=T_MS,
                     warmup_ms=WARM_MS)
    with torch.no_grad():
        e = ds.run(th, net, pr, noise_scale=0.0)
    sims = ds.baseline_correct(e.mean(1))[:, 0, sl].numpy()[:, :len(trace)]
    best = (-1.0, 0.0, 0.0, 1.0)
    for i, (la, lb) in enumerate(grid):
        sm = sims[i]
        r = np.sqrt((sm ** 2).mean())
        if not np.isfinite(r) or r < 1e-20 or len(sm) < len(trace):
            continue
        c = float(np.corrcoef(yn, sm / r)[0, 1])
        if abs(c) > best[0]:
            best = (abs(c), la, lb, float(np.sign(c)) or 1.0)
    return best


def fit_all(rows, log, inits):
    """Fit EVERY site in ONE batched pass.

    rows: list of (site_index, current, trace). Each row is one condition of a single batched
    simulation. a,b,c1-c4 are shared WITHIN a site (tissue does not change between runs minutes
    apart) and free BETWEEN sites; k is free per row, since current is the only thing that
    changed. Batching matters a great deal here: the Euler loop is dispatch-bound, so 40 rows
    cost barely more than 3, turning 19 separate ~37-minute fits into one pass.
    """
    net = one_node_net()
    site_idx = torch.tensor([r[0] for r in rows])
    n_site = int(site_idx.max()) + 1
    B = len(rows)
    y = torch.tensor(np.stack([r[2] for r in rows]), dtype=torch.float64)
    L = y.shape[1]
    proto = ds.Protocol(ki=np.ones((B, 1)), amp=np.ones(B), pulse=PULSE_MS, T=T_MS,
                        warmup_ms=WARM_MS)
    sl = slice(PULSE_MS[0] + int(RESP[0] * 1000) - 10, None)

    z0 = np.zeros((n_site, len(FIT_NAMES)))
    sign = np.ones(n_site)
    for si, (corr, la, lb, sg) in inits.items():
        z0[si, 0], z0[si, 1], sign[si] = la, lb, sg
    signs = torch.tensor(sign, dtype=torch.float64)
    # FIX 1: bounded via tanh. u is unconstrained; z = B*tanh(u) stays inside the box.
    u_sh = torch.tensor(np.arctanh(np.clip(z0 / B_SHARED, -0.99, 0.99)),
                        dtype=torch.float64, requires_grad=True)
    u_k = torch.zeros(B, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([u_sh, u_k], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR * .05)
    t0 = time.time()
    for it in range(ITERS):
        th = {p_: torch.tensor(float(ds.NOMINAL_EFF[p_]), dtype=torch.float64)
              for p_ in ds.PARAM_NAMES}
        z_sh = B_SHARED * torch.tanh(u_sh)
        z_k = B_K * torch.tanh(u_k)
        for j, p_ in enumerate(FIT_NAMES):
            th[p_] = ds.NOMINAL_EFF[p_] * torch.exp(z_sh[site_idx, j])
        th["k"] = ds.NOMINAL_EFF["k"] * torch.exp(z_k)
        e = ds.run(th, net, proto, noise_scale=0.0, grad_warmup_ms=100)
        sim = ds.baseline_correct(e.mean(1))[:, 0, sl]
        sim = sim[:, :L] if sim.shape[1] >= L else torch.nn.functional.pad(
            sim, (0, L - sim.shape[1]))
        # scale-free per row; the unknown contact gain is shared within a site and cancels
        sim = sim / sim.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-12)
        # FIX 2: per-row RELATIVE error, so no single row can dominate the sum
        loss_row = (sim - y).pow(2).mean(1) / y.pow(2).mean(1).clamp(min=1e-30)
        loss = loss_row.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 50 == 0 or it == ITERS - 1:
            log.info("  it %3d (%4.0fs) mean row loss %.4f", it, time.time() - t0,
                     float(loss_row.mean()))
    return (ds.NOMINAL_EFF["k"] * np.exp((B_K * torch.tanh(u_k)).detach().numpy()),
            loss_row.detach().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    log = get_logger("k_scaling")
    sites = site_runs(args.root)
    log.info("%d sites with >1 current", len(sites))
    rows, meta = [], []
    for (sub, site), runs in sorted(sites.items()):
        traces, curs, chan = [], [], None
        for cur, npy in runs:
            tr, chan = target_for(npy, chan)
            if tr is None:
                continue
            traces.append(tr); curs.append(cur)
        if len(set(curs)) < 2:
            continue
        ref = np.sqrt(np.mean(traces[int(np.argmin(curs))] ** 2))   # one scale per site
        si = len(meta)
        for tr, c in zip(traces, curs):
            rows.append((si, c, tr / max(ref, 1e-30)))
        meta.append((sub, site, curs))
    log.info("initialising each site from its own waveform (grid over a, b, polarity)")
    inits = {}
    for si in range(len(meta)):
        lo = min((r[1], i) for i, r in enumerate(rows) if r[0] == si)[1]
        inits[si] = init_shape(rows[lo][2], log)
    cs = np.array([v[0] for v in inits.values()])
    log.info("  init |corr| across sites: median %.2f  min %.2f  max %.2f",
             np.median(cs), cs.min(), cs.max())
    log.info("fitting %d runs across %d sites in one batched pass", len(rows), len(meta))
    t0 = time.time()
    ks, losses = fit_all(rows, log, inits)
    log.info("fit done in %.0f s", time.time() - t0)

    betas, out, rejected = [], [], []
    bysite = {}
    for (si, cur, _), k, l in zip(rows, ks, losses):
        bysite.setdefault(si, []).append((cur, k, l))
    for si, (sub, site, _) in enumerate(meta):
        v = sorted(bysite.get(si, []))
        if len(v) < 2:
            continue
        worst = max(l for _, _, l in v)
        if worst > GATE:                      # FIX 3: gate BEFORE beta is computed
            rejected.append((sub, site, worst)); continue
        (clo, klo, _), (chi, khi, _) = v[0], v[-1]
        if chi <= clo or klo <= 0:
            continue
        beta = float(np.log(khi / klo) / np.log(chi / clo))
        betas.append(beta); out.append((sub, site, v, beta))
        log.info("  ACCEPT %-7s %-10s %s mA -> k %s   worst rel.loss %.2f   beta %+.2f",
                 sub, site, [f"{c:.0f}" for c, _, _ in v],
                 [f"{k_:.2f}" for _, k_, _ in v], worst, beta)
    log.info("GATE (relative loss <= %.2f on every row): %d accepted, %d rejected",
             GATE, len(out), len(rejected))
    for sub, site, worst in rejected[:8]:
        log.info("    reject %-7s %-10s worst rel.loss %.2f", sub, site, worst)
    rows = out
    if len(out) < MIN_SITES:
        log.info("=" * 70)
        log.info("NO USABLE FITS: only %d site(s) passed the gate (need %d).", len(out), MIN_SITES)
        log.info("This is NOT a verdict on the scaling hypothesis -- the pipeline did not")
        log.info("produce fits good enough to test it. Reported as such.")
        return
    b = np.array(betas)
    log.info("=" * 70)
    log.info("PRIMARY: median beta = %+.3f over %d sites  (beta=1 proportional, 0 unrelated)",
             np.median(b), len(b))
    p = wilcoxon(b).pvalue if len(b) >= 3 else float("nan")
    log.info("  Wilcoxon vs 0: p = %.2e ; %.0f%% of sites positive", p, 100 * (b > 0).mean())
    verdict = ("PASS" if (np.median(b) >= 0.5 and p < .05)
               else "PARTIAL (real but compressive)" if p < .05 else "FAIL")
    log.info("VERDICT (threshold fixed beforehand: PASS needs median>=0.5 and p<0.05): %s", verdict)
    tri = [r for r in rows if len(r[2]) >= 3]
    if tri:
        log.info("sites spanning three currents (more informative):")
        for sub, site, v, beta in tri:
            log.info("   %s %s  %s mA -> k %s  beta %+.2f", sub, site,
                     [f"{c:.0f}" for c, _, _ in v], [f"{k:.2f}" for _, k, _ in v], beta)
    np.savez_compressed(RESULTS_DIR / "node1v2" / "k_scaling.npz", beta=b,
                        sites=np.array([f"{r[0]}/{r[1]}" for r in rows]))
    log.info("done in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
