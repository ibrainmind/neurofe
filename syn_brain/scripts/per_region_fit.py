"""Per-region fitting: is the localisation the CRB promises actually REACHABLE by a fit?

This is the end-to-end test of the localisation claim. scripts/montage.py and
scripts/effective_radius.py established, from Fisher information alone, that one coil position
makes roughly ONE region identifiable and that the radius is set by the stimulus spot rather
than the connectome. But this project's repeated lesson is that a Cramer-Rao bound is NOT an
achievable accuracy -- g at N=2 had a 0.75% bound and a 42% error. So the bound tells us the
protocol is worth attempting; only a fit tells us it works.

DESIGN, following the montage result (~1 resolvable region per site):
  * N=50 parcels, partitioned into R regions
  * R stimulation sites, one inside each region -- so the montage matches the parameterisation
  * fitted: per-region `a` (R values) + the 8 remaining GLOBAL parameters
  * `a` is the choice because the global study found it the best-recovered regional candidate
    and because `k` is structurally unmeasurable away from a coil (zero Jacobian column).

ARMS:
  regional  fit per-region a                 -- the test
  global    fit ONE global a on the SAME data -- the control. It is misspecified by
            construction, and the gap between the arms is what regionalisation buys.

THRESHOLDS, FIXED BEFORE RUNNING (same as docs/identifiable_core_plan.txt):
  a region's `a` is IDENTIFIED iff median |rel err| <= 10% AND worst subject <= 25%.
  The regional arm SUCCEEDS iff >= 2 regions are IDENTIFIED -- i.e. it genuinely localises,
  rather than recovering one region and calling the rest noise.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.per_region_fit <regional|global>
"""
from __future__ import annotations
import sys, time
import numpy as np, torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core import anatomy as an
from syn_brain.scripts.node1v2_study import OUT, PULSE, T, WARM, WINDOW, NAMES9

N, R, NFIT, ITERS, LR = 50, 5, 8, 300, 0.03
AMP = 1000.0
GLOB = [n for n in NAMES9 if n != "a"]          # the 8 parameters that stay global


def regions_and_sites(anat):
    """R spatially contiguous regions from the true tract-distance matrix, and one site per
    region: the member parcel with the largest within-region connectivity (the natural target)."""
    d = an.tract_distance(anat, fill=np.inf).copy()
    finite = np.isfinite(d)
    d[~finite] = np.nanmax(d[finite]) * 2.0
    d = 0.5 * (d + d.T); np.fill_diagonal(d, 0.0)
    lab = fcluster(linkage(squareform(d, checks=False), method="average"), R, criterion="maxclust")
    groups = [np.where(lab == c)[0] for c in np.unique(lab)]
    sites = [int(g[np.argmax(anat.sc[np.ix_(g, g)].sum(1))]) for g in groups]
    return groups, sites


def main(arm):
    log = get_logger("per_region_fit")
    anat = an.load_anatomy(N); net = ds.Net.from_anatomy(anat)
    groups, sites = regions_and_sites(anat)
    log.info("arm=%s  N=%d  R=%d regions (sizes %s)  sites %s", arm, N, R,
             [len(g) for g in groups], sites)
    M = torch.zeros((R, N), dtype=torch.float64)
    for r, g in enumerate(groups):
        M[r, g] = 1.0

    ncond = len(sites); B = NFIT * ncond
    ki = np.stack([an.site_weights(anat, sites[i % ncond]).ravel() for i in range(B)])
    proto = ds.Protocol(ki=ki, amp=np.full(B, AMP), pulse=PULSE, T=T, warmup_ms=WARM)

    rng = np.random.default_rng(7)
    truths = [draw_teacher(N, seed=100 + t, spread=0.5).effective for t in range(NFIT)]
    z_a_true = rng.uniform(-0.4, 0.4, (NFIT, R))           # per-region a, +-~50%
    log.info("teacher per-region a spread: |z| up to %.2f", np.abs(z_a_true).max())

    def forward(z_a, z_g):
        """z_a (NFIT,R) log-offsets for regional a; z_g (NFIT,len(GLOB)) for the globals."""
        th = {}
        for j, n in enumerate(GLOB):
            v = torch.as_tensor([ds.NOMINAL_EFF[n]], dtype=torch.float64) * torch.exp(z_g[:, j])
            th[n] = v.repeat_interleave(ncond)
        a_node = ds.NOMINAL_EFF["a"] * torch.exp(z_a @ M)          # (NFIT, N)
        th["a"] = a_node.repeat_interleave(ncond, 0).unsqueeze(-1)  # (B, N, 1)
        th["std_in"] = torch.full((B,), float(ds.NOMINAL_EFF["std_in"]), dtype=torch.float64)
        e = ds.run(th, net, proto, noise_scale=0.0, grad_warmup_ms=200)
        return ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]]

    zg_true = torch.tensor(np.stack([[np.log(t[n] / ds.NOMINAL_EFF[n]) for n in GLOB]
                                     for t in truths]), dtype=torch.float64)
    with torch.no_grad():
        y = forward(torch.tensor(z_a_true), zg_true).detach()

    n_a = R if arm == "regional" else 1
    z_a = torch.zeros((NFIT, n_a), dtype=torch.float64, requires_grad=True)
    z_g = torch.zeros((NFIT, len(GLOB)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([z_a, z_g], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR * 0.05)
    scale = y.reshape(NFIT, -1).pow(2).mean(1)
    t0 = time.time()
    for it in range(ITERS):
        za = z_a if arm == "regional" else z_a.expand(NFIT, R)
        e = forward(za, z_g)
        loss = (e - y).reshape(NFIT, -1).pow(2).mean(1) / scale
        opt.zero_grad(); loss.sum().backward(); opt.step(); sched.step()
        if it % 50 == 0 or it == ITERS - 1:
            log.info("it %3d (%4.0fs) loss median %.3e best %.3e worst %.3e", it,
                     time.time() - t0, float(loss.median()), float(loss.min()), float(loss.max()))
    za = (z_a if arm == "regional" else z_a.expand(NFIT, R)).detach().numpy()
    err = np.exp(za - z_a_true) - 1
    log.info("--- arm=%s: per-region a (threshold median<=10%% AND worst<=25%%) ---", arm)
    nid = 0
    for r in range(R):
        e = 100 * np.abs(err[:, r]); ok = np.median(e) <= 10 and e.max() <= 25
        nid += ok
        log.info("  region %d (n=%2d, site %2d)  median %6.1f%%  worst %7.1f%%   %s",
                 r, len(groups[r]), sites[r], np.median(e), e.max(),
                 "IDENTIFIED" if ok else "-")
    log.info("regions IDENTIFIED = %d/%d   -> %s", nid, R,
             "SUCCESS" if nid >= 2 else "FAIL (threshold was >=2)")
    np.savez_compressed(OUT / f"perregion_{arm}.npz", err=err, z_a_true=z_a_true,
                        loss=loss.detach().numpy(), sites=np.array(sites),
                        sizes=np.array([len(g) for g in groups]))
    log.info("saved perregion_%s.npz", arm)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "regional")
