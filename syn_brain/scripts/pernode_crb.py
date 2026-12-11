"""Per-node Cramer-Rao bound: can 62-channel EEG tell node 3's 'a' from node 7's 'a'?

WHY THIS EXISTS
---------------
Every result in this study so far fits NINE GLOBAL parameters -- one value of 'a' for the whole
brain. That is a subject-level summary: it can say "this subject's excitatory time constant is
low", never "it is low HERE". Clinically the second statement is the one worth having. neurofe
supports regional parameters in principle (models/utils.py Par accepts an ndarray and the JR
equations act elementwise on the (n_nodes, 1) state); core/diffsim.py now does too (a parameter
given as an (N, 1) tensor broadcasts along the node axis -- see diffsim._col and
tests/test_diffsim.py::test_per_node_uniform_matches_scalar_bit_for_bit).

This script asks the question BEFORE any fitting: is the information even there? The CRB is a
lower bound on the standard error of ANY unbiased estimator, so if the per-node CRB is huge, no
optimiser, prior or multi-start can rescue localisation -- the data does not contain it. If it
is small, a failure to localise would be the estimator's fault, which is a different problem
(and the one docs/node1v2_study_plan.txt already found for the global case).

WHAT IS COMPUTED
----------------
The same methodology as scripts/node1v2_study.py, deliberately REUSING its code rather than
reimplementing it (a parallel copy of the simulator is exactly how the sample-and-hold bug
survived the whole network study):
  * node1v2_study.crb() computes the bound and carries its guard -- a parameter with an
    identically zero Jacobian column leaves the Fisher matrix singular, and pinv would report
    ~0 variance for that direction, i.e. "perfectly determined", the exact opposite of the
    truth. Those are reported as inf. That guard is load-bearing HERE: 'k' scales the
    stimulus, and the stimulus mask is zero away from the coil, so k at an unstimulated node
    has an exactly zero column by construction. A per-node analysis without that guard would
    report the unstimulated nodes' k as the best determined parameters in the whole model.
  * node1v2_study.jacobian() is used unchanged for the GLOBAL comparison arm.
  * jacobian_pernode() below is the per-node analogue: same central differences on the same
    log-scale offsets, same window, same noise-free runs; the only difference is that the
    perturbation is applied to ONE NODE's copy of the parameter.

Reported for each probed parameter:
  per-node CRB (one standard error per node, relative because parameters are log-scaled),
  the GLOBAL CRB on the same parameters for comparison,
  the Fisher condition number (how far the per-node problem is from singular),
  the correlation between node columns of the Jacobian, and
  the CRB of the CONTRAST a_i - a_j and of the COMMON MODE (a_i + a_j)/2.

The contrast is the number that answers William's question. A small per-node CRB with a column
correlation of 0.9999 would mean the two nodes are individually "well determined" only as a
pair -- the sum is pinned and the difference is not -- which is precisely the failure mode
localisation has to rule out. Reporting only the diagonal of the covariance would hide it.

mu is NOT offered per node: it sets the pairwise delay dist[i,j]/mu, not a node-local rate, so
"node 3's mu" is ambiguous between sender and receiver. diffsim.run() raises on it.

COST / HOW TO RUN
-----------------
Serial central differences: 2 runs per column, n_params * N columns, plus 2 * n_params for the
global arm. At the defaults (N=10, params a,k, 3 amplitudes, 1000 ms warm-up) that is 44 runs
of ~14000 Euler steps, roughly 4-5 minutes on one core. Full run:

    cd /home/william/Documents/playground/jr_synthetic/neurofe && \
    PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python -m syn_brain.scripts.pernode_crb

Tiny smoke configuration (11 s, used to verify the plumbing without burning cores). Shrink the
window and pulse together with T -- the default pulse sits at samples 110:120, so a short T
would silently leave the stimulus outside the recording and make every k column zero:

    PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python -m syn_brain.scripts.pernode_crb \
        --nodes 3 --params a,k --amps 1000 --T 60 --pulse 10,20 --warmup 50 \
        --window 5,60 --pair 0,2 --tag smoke

Writes syn_brain/results/node1v2/pernode_crb<tag>.npz
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from syn_brain.core.paths import RESULTS_DIR, get_logger
from syn_brain.core.anatomy import load_anatomy, site_weights
from syn_brain.core import diffsim as ds
from syn_brain.scripts import node1v2_study as n1v2

OUT = RESULTS_DIR / "node1v2"
WINDOW = n1v2.WINDOW                      # (100, 400), the same analysis window as E2
SIGMA = n1v2.SIGMA                        # real baseline EEG noise, uV
DEFAULT_PARAMS = ("a", "k")               # the two the global study found most recoverable
IDENTIFIED_PCT = 10.0                     # docs/identifiable_core_plan.txt section 4


# --------------------------------------------------------------- per-node parameter plumbing
def theta_pernode(z: dict, n_nodes: int, base: dict | None = None) -> dict:
    """Parameter dict in which `z`'s keys are PER-NODE vectors of log offsets.

    theta[name] = base[name] * exp(z[name]) with z[name] of length n_nodes, tagged by
    ds.per_node() so diffsim reads it along the node axis rather than the batch axis (a bare
    1-D tensor still means per batch row -- B and N can coincide, so the layout must be
    declared, not guessed). Every other parameter stays a global scalar.
    """
    base = base or ds.NOMINAL_EFF
    th = {n: torch.tensor(float(base[n]), dtype=torch.float64) for n in ds.PARAM_NAMES}
    for n, zv in z.items():
        zv = np.asarray(zv, dtype=float)
        if zv.shape != (n_nodes,):
            raise ValueError(f"z[{n!r}] must have shape ({n_nodes},), got {zv.shape}")
        th[n] = ds.per_node(float(base[n]) * np.exp(zv))
    return th


def jacobian_pernode(net, proto, names, h: float = 1e-4, window=WINDOW, log=None):
    """d EEG / d log(parameter at node j), central differences in float64.

    The per-node analogue of node1v2_study.jacobian(): same step h, same noise-free run, same
    baseline correction and window. Columns are ordered name-major and labelled "name@node".
    """
    N = net.n
    if not 0 <= window[0] < window[1] <= proto.T:
        raise ValueError(f"window {tuple(window)} is empty or outside the recorded T={proto.T}")

    def eeg_at(z):
        with torch.no_grad():
            e = ds.run(theta_pernode(z, N), net, proto, noise_scale=0.0)
        return ds.baseline_correct(e[:, 0])[..., window[0]:window[1]].numpy()

    cols, labels = [], []
    for name in names:
        for j in range(N):
            z = {n: np.zeros(N) for n in names}      # every probed name stays per-node, so the
            z[name][j] = h                           # +h and -h runs differ in one entry only
            plus = eeg_at(z)
            z[name][j] = -h
            minus = eeg_at(z)
            cols.append((plus - minus) / (2 * h))
            labels.append(f"{name}@{j}")
            if log is not None:
                log.info("  column %-8s rms dEEG/dlog = %.3e", labels[-1],
                         float(np.sqrt((cols[-1] ** 2).mean())))
    return np.stack(cols, -1), labels            # (cond, chan, t, P), [P]


# ------------------------------------------------------------------------------ CRB analysis
def covariance(J, sigma=SIGMA):
    """pinv of the Fisher matrix, with zero-sensitivity directions blanked to inf.

    Same construction and the same guard as node1v2_study.crb() -- that function returns only
    the diagonal, and the whole point here is the OFF-diagonal (how much node i's parameter
    trades against node j's). Rows/columns of parameters the data cannot see at all are set to
    inf so any contrast involving them is inf rather than a pinv artefact.
    """
    Jm = J.reshape(-1, J.shape[-1])
    sens = np.sqrt((Jm ** 2).mean(0))
    F = Jm.T @ Jm / sigma ** 2
    cov = np.linalg.pinv(F, rcond=1e-15)
    dead = sens <= 1e-300
    cov[dead, :] = np.inf
    cov[:, dead] = np.inf
    return cov, F, sens, dead


def contrast_se(cov, i, j, mode="diff"):
    """Standard error of (x_i - x_j) or of (x_i + x_j)/2, in log units (i.e. relative)."""
    c = np.zeros(cov.shape[0])
    c[i], c[j] = (1.0, -1.0) if mode == "diff" else (0.5, 0.5)
    idx = np.flatnonzero(c)
    sub = cov[np.ix_(idx, idx)]
    if not np.isfinite(sub).all():        # a dead parameter is involved; 0*inf would give nan
        return np.inf
    v = float(c[idx] @ sub @ c[idx])
    return float(np.sqrt(max(v, 0.0)))


def cond_number(F, keep=None):
    """lambda_max / lambda_min of the Fisher matrix; inf if the smallest eigenvalue is <= 0.

    `keep` restricts to the parameters with non-zero sensitivity: the full matrix is singular
    by construction whenever any column is dead (unstimulated k), so its condition number is
    always inf and says nothing. The restricted one is the number that measures conditioning.
    """
    if keep is not None:
        F = F[np.ix_(keep, keep)]
    if F.size == 0:
        return np.nan
    ev = np.linalg.eigvalsh(F)
    lo, hi = float(ev.min()), float(ev.max())
    return np.inf if lo <= 0 else hi / lo


def corr_matrix(J):
    """Cosine similarity between Jacobian columns -- 1.0 means the two are indistinguishable."""
    Jm = J.reshape(-1, J.shape[-1])
    nrm = np.linalg.norm(Jm, axis=0)
    safe = np.where(nrm > 0, nrm, 1.0)
    R = (Jm.T @ Jm) / np.outer(safe, safe)
    R[nrm == 0, :] = np.nan
    R[:, nrm == 0] = np.nan
    return R


# -------------------------------------------------------------------------------------- main
def build(args):
    anat = load_anatomy(args.nodes)
    net = ds.Net.from_anatomy(anat)
    sites = [int(s) for s in args.sites.split(",")]
    amps = [float(a) for a in args.amps.split(",")]
    for s in sites:
        if not 0 <= s < net.n:
            raise ValueError(f"stimulation site {s} outside 0..{net.n - 1}")
    ki = np.concatenate([np.tile(site_weights(anat, centre=s)[:, 0], (len(amps), 1))
                         for s in sites], axis=0)
    amp = np.array(amps * len(sites))
    pulse = tuple(int(x) for x in args.pulse.split(","))
    if not 0 <= pulse[0] < pulse[1] <= args.T:
        raise ValueError(f"pulse {pulse} does not fall inside the recorded T={args.T}; k would "
                         "have an identically zero Jacobian column for every node")
    proto = ds.Protocol(ki=ki, amp=amp, pulse=pulse, T=args.T, warmup_ms=args.warmup)
    return anat, net, proto, sites, amps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nodes", type=int, default=10)
    ap.add_argument("--params", default=",".join(DEFAULT_PARAMS),
                    help="comma-separated parameters to put per node (mu is not allowed)")
    ap.add_argument("--sites", default="0", help="comma-separated stimulation centre nodes")
    ap.add_argument("--amps", default="500,1000,2000")
    ap.add_argument("--T", type=int, default=n1v2.T)
    ap.add_argument("--pulse", default=f"{n1v2.PULSE[0]},{n1v2.PULSE[1]}",
                    help="stimulus pulse (start,stop) samples -- must fall inside --T, or k "
                         "has an identically zero column and is reported as inf")
    ap.add_argument("--warmup", type=int, default=n1v2.WARM)
    ap.add_argument("--h", type=float, default=1e-4)
    ap.add_argument("--window", default=f"{WINDOW[0]},{WINDOW[1]}",
                    help="analysis window (samples) -- shrink it only for smoke runs")
    ap.add_argument("--pair", default="3,7", help="the two nodes the headline question is about")
    ap.add_argument("--no-global", action="store_true", help="skip the global comparison arm")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args(argv)

    names = tuple(n for n in args.params.split(",") if n)
    for n in names:
        if n not in ds.PARAM_NAMES:
            raise ValueError(f"unknown parameter {n!r}; known: {ds.PARAM_NAMES}")
        if n == "mu":
            raise ValueError("mu cannot be per-node: it sets the pairwise delay dist[i,j]/mu, "
                             "not a node-local rate (diffsim.run raises on it)")
    pair = tuple(int(x) for x in args.pair.split(","))
    window = tuple(int(x) for x in args.window.split(","))

    OUT.mkdir(parents=True, exist_ok=True)
    log = get_logger("pernode_crb")
    anat, net, proto, sites, amps = build(args)
    # The global comparison arm must use the IDENTICAL window. node1v2_study.jacobian() reads
    # it from its module scope, so point that at the same window rather than copying the
    # function here -- the copy is what would drift.
    n1v2.WINDOW = window
    log.info("per-node CRB: N=%d nodes, C=%d channels, params=%s, sites=%s, amps=%s, "
             "T=%d, warmup=%d ms, window=%s, sigma=%.3f uV", net.n, net.c, list(names),
             sites, amps, args.T, args.warmup, window, SIGMA)
    log.info("%d per-node columns (+%d global) x 2 runs each",
             len(names) * net.n, 0 if args.no_global else len(names))

    t0 = time.time()
    J, labels = jacobian_pernode(net, proto, names, h=args.h, window=window, log=log)
    cov, F, sens, dead = covariance(J)
    se, eig, sens2 = n1v2.crb(J, labels)          # reuse: same bound, same zero-column guard
    assert np.allclose(sens, sens2)
    keep = ~dead
    R = corr_matrix(J)
    log.info("per-node Jacobian + CRB done in %.1f s", time.time() - t0)

    out = {"names": np.array(names), "labels": np.array(labels), "se_pernode": se,
           "eig_pernode": eig, "sens_pernode": sens, "dead_pernode": dead, "corr": R,
           "cov": cov, "n_nodes": net.n, "n_channels": net.c, "sites": np.array(sites),
           "amps": np.array(amps), "sigma": SIGMA, "h": args.h, "window": np.array(window),
           "T": args.T, "warmup_ms": args.warmup, "pair": np.array(pair)}

    cond_all = cond_number(F)
    cond_keep = cond_number(F, np.flatnonzero(keep))
    out["cond_pernode"], out["cond_pernode_live"] = cond_all, cond_keep
    log.info("Fisher condition number: %.3e over all %d columns, %.3e over the %d with "
             "non-zero sensitivity", cond_all, len(labels), cond_keep, int(keep.sum()))

    def pct(v):
        return "inf" if not np.isfinite(v) else f"{100 * v:.3g}%"

    for name in names:
        idx = [labels.index(f"{name}@{j}") for j in range(net.n)]
        log.info("PER-NODE CRB %-6s %s", name,
                 "  ".join(f"{j}:{pct(se[i])}" for j, i in enumerate(idx)))
        sub = R[np.ix_(idx, idx)]
        off = sub[~np.eye(net.n, dtype=bool)]
        if np.isfinite(off).any():
            log.info("   node-column correlation: max |r| = %.6f, median |r| = %.4f",
                     np.nanmax(np.abs(off)), np.nanmedian(np.abs(off)))
        out[f"idx_{name}"] = np.array(idx)

    # ---- global arm, for comparison: node1v2_study.jacobian() verbatim
    if not args.no_global:
        t1 = time.time()
        Jg = n1v2.jacobian(net, proto, names, h=args.h)
        se_g, eig_g, sens_g = n1v2.crb(Jg, names)
        _, Fg, _, dead_g = covariance(Jg)
        out["se_global"], out["eig_global"], out["sens_global"] = se_g, eig_g, sens_g
        out["cond_global"] = cond_number(Fg, np.flatnonzero(~dead_g))
        log.info("GLOBAL CRB (%.1f s): %s  | condition number %.3e", time.time() - t1,
                 "  ".join(f"{n}={pct(v)}" for n, v in zip(names, se_g)), out["cond_global"])

        # SELF-CHECK, free once both arms exist. Moving the global log-parameter moves every
        # node's copy of it together, so by the chain rule the global Jacobian column must
        # equal the SUM of that parameter's per-node columns. This is an independent test of
        # the node-axis wiring: if _col() put the per-node vector on the wrong axis, or a
        # node's perturbation leaked into its neighbours' columns, the identity breaks. The
        # residual is second-order in h (both sides are central differences on a nonlinear
        # map), so it is reported, not asserted.
        resid = {}
        for name in names:
            idx = [labels.index(f"{name}@{j}") for j in range(net.n)]
            summed = J[..., idx].sum(-1)
            gcol = Jg[..., list(names).index(name)]
            scale = np.abs(gcol).max()
            rel = float(np.abs(summed - gcol).max() / scale) if scale > 0 else np.nan
            resid[name] = rel
            log.info("   chain-rule check %-6s max|sum(per-node) - global| / max|global| "
                     "= %.2e", name, rel)
        out["chainrule_resid"] = np.array([resid[n] for n in names])

        for name in names:
            idx = [labels.index(f"{name}@{j}") for j in range(net.n)]
            fin = [se[i] for i in idx if np.isfinite(se[i])]
            g = se_g[list(names).index(name)]
            if fin and np.isfinite(g) and g > 0:
                log.info("   %-6s per-node median CRB is %.1fx the global CRB "
                         "(%s vs %s); %d/%d nodes have no information at all",
                         name, float(np.median(fin)) / g, pct(float(np.median(fin))), pct(g),
                         net.n - len(fin), net.n)

    # ---- the headline question
    log.info("-" * 72)
    i_, j_ = pair
    if max(pair) >= net.n:
        log.info("pair %s is outside 0..%d, skipping the contrast", pair, net.n - 1)
    else:
        for name in names:
            a_i, a_j = labels.index(f"{name}@{i_}"), labels.index(f"{name}@{j_}")
            d = contrast_se(cov, a_i, a_j, "diff")
            m = contrast_se(cov, a_i, a_j, "mean")
            r = R[a_i, a_j]
            out[f"contrast_{name}"] = np.array([d, m, r])
            log.info("Q: can %d-channel EEG distinguish node %d's %r from node %d's %r?",
                     net.c, i_, name, j_, name)
            log.info("   marginal CRB   node %d: %s    node %d: %s", i_, pct(se[a_i]),
                     j_, pct(se[a_j]))
            log.info("   column correlation r = %s", "nan" if np.isnan(r) else f"{r:.6f}")
            log.info("   CONTRAST  (%s@%d - %s@%d) CRB = %s   common mode CRB = %s",
                     name, i_, name, j_, pct(d), pct(m))
            verdict = ("NO -- the difference is not in the data" if not np.isfinite(d)
                       else "YES" if 100 * d <= IDENTIFIED_PCT else "NO")
            log.info("   verdict vs the plan's %.0f%% identified-threshold: %s "
                     "(reference only -- that threshold was pre-registered for GLOBAL "
                     "parameter recovery, not for this contrast)", IDENTIFIED_PCT, verdict)

    path = OUT / f"pernode_crb{args.tag and '_' + args.tag}.npz"
    np.savez_compressed(path, **out)
    log.info("saved -> %s  (total %.1f s)", path, time.time() - t0)
    return out


if __name__ == "__main__":
    main()
