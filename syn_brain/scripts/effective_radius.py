"""How far from the coil does a stimulation site still make parameters identifiable?

"Near the coil" has TWO candidate meanings and they make different predictions:
  (a) ANATOMICAL proximity -- the stimulus itself is a Gaussian spot (anatomy.site_weights,
      sigma = 10 mm), so direct drive falls off within ~2-3 cm.
  (b) NETWORK proximity -- a node the coil never touches still receives the evoked activity
      through the connectome, so it can be identifiable while being far in millimetres.

If the effective radius matches the stimulus sigma, localisation is limited by where the coil
points. If it extends well beyond, the network is doing the work and the montage should be
chosen by CONNECTIVITY, not by covering the scalp evenly. That changes protocol design, so it
is worth measuring rather than assuming.

Reported per node, for one stimulation site:
    sensitivity  rms d EEG / d log(a at that node)   -- always finite, directly interpretable
    tract distance to the site (mm)      } the two candidate notions of "near"
    direct stimulus weight, SC weight    }

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.effective_radius --nodes 100 --site 85
"""
from __future__ import annotations
import argparse
import numpy as np
from scipy.stats import spearmanr
from syn_brain.core.paths import get_logger
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy, site_weights, tract_distance
from syn_brain.scripts.node1v2_study import OUT
from syn_brain.scripts.montage import per_node_jacobian


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=100)
    ap.add_argument("--site", type=int, default=85)
    ap.add_argument("--param", default="a")
    args = ap.parse_args()
    log = get_logger("effective_radius")
    anat = load_anatomy(args.nodes)
    net = ds.Net.from_anatomy(anat)
    J, labels = per_node_jacobian(net, anat, [args.site], [args.param], log)
    sens = np.sqrt((J ** 2).mean(1))                       # per node

    # anatomy.dist is 0 where two parcels have NO connection, so using it raw puts every
    # unconnected node in the nearest distance bin alongside the site itself. tract_distance()
    # fills those with inf, which is what "no tract" actually means.
    d = tract_distance(anat, fill=np.inf)[args.site].copy()
    d[args.site] = 0.0
    w_stim = site_weights(anat, args.site).ravel()         # direct Gaussian drive
    w_sc = anat.sc[args.site].copy()                       # structural connectivity
    rel = sens / sens.max()

    log.info("site %d, N=%d, parameter %s", args.site, net.n, args.param)
    log.info("stimulus spot: %d nodes above 1%% of peak drive, max tract distance %.0f mm",
             int((w_stim > 0.01 * w_stim.max()).sum()),
             float(d[w_stim > 0.01 * w_stim.max()].max()))

    log.info("--- what predicts per-node sensitivity? (Spearman, n=%d) ---", net.n)
    fin = np.isfinite(d)
    log.info("   tract distance (mm)      rho = %+.2f  (connected nodes only, n=%d)",
             spearmanr(d[fin], sens[fin]).statistic, int(fin.sum()))
    log.info("   direct stimulus weight   rho = %+.2f", spearmanr(w_stim, sens).statistic)
    log.info("   SC weight to the site    rho = %+.2f", spearmanr(w_sc, sens).statistic)

    log.info("unconnected nodes (no tract to the site): %d/%d", int(~np.isfinite(d)).sum()
             if np.ndim(np.isfinite(d)) == 0 else int((~np.isfinite(d)).sum()), net.n)
    log.info("--- sensitivity vs distance, binned (connected nodes only) ---")
    edges = np.array([0, 20, 40, 60, 80, 100, 130, 1e9])
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi) & np.isfinite(d)
        if m.sum():
            log.info("   %3.0f-%3.0f mm: n=%2d  median sens %.3e  (%.1f%% of peak)  max %.1f%%",
                     lo, min(hi, 999), m.sum(), np.median(sens[m]),
                     100 * np.median(rel[m]), 100 * rel[m].max())

    for thr in (0.50, 0.10, 0.01):
        inside = rel >= thr
        log.info("nodes retaining >=%4.0f%% of peak sensitivity: %2d/%d, tract distance up to %.0f mm",
                 100 * thr, int(inside.sum()), net.n,
                 float(d[inside].max()) if inside.any() else 0.0)

    # does the network carry it beyond the spot?
    far = d > 3 * 10.0                                     # beyond 3 sigma of the stimulus spot
    if far.any():
        log.info("beyond 3 sigma of the stimulus spot (%d nodes): median %.1f%% of peak, max %.1f%%",
                 int(far.sum()), 100 * np.median(rel[far]), 100 * rel[far].max())
        best = int(np.argmax(np.where(far, rel, -1)))
        log.info("   most sensitive FAR node: #%d at %.0f mm, %.1f%% of peak, "
                 "direct drive %.1e, SC to site %.3f",
                 best, d[best], 100 * rel[best], w_stim[best], w_sc[best])
    np.savez_compressed(OUT / f"radius_site{args.site}.npz", sens=sens, dist=d,
                        w_stim=w_stim, w_sc=w_sc, site=args.site, labels=np.array(labels))
    log.info("saved radius_site%d.npz", args.site)


if __name__ == "__main__":
    main()
