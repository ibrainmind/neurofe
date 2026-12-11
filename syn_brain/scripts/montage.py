"""Montage design + region partition: how many regions can we localise, and from how many sites?

THE REFRAME. "Per-node or per-region, and how many regions?" is not a modelling choice to be
made by taste -- it is a measurement, and it is the SAME question as "where do we stimulate".
A region parameter is one value shared by its member nodes, so by the chain rule its Jacobian
column is the SUM of the member nodes' columns (verified to 1e-7 in scripts/pernode_crb.py).
That means one per-node Jacobian per montage scores EVERY candidate partition for free.

So the procedure is:
  1. per-node Jacobian, once per montage                    (the only expensive step)
  2. any partition -> region columns by summation -> CRB     (instant)
  3. report how many regions clear a CRB target, as a function of granularity and of montage

The right partition is then the COARSEST one the data can resolve: too fine and nothing is
identifiable (per-node fails -- see pernode_crb), too coarse and the localisation you wanted is
gone. Two partition families are compared:
  spatial  -- average-linkage clustering on the true tract-distance matrix. Anatomically
              contiguous by construction; the sensible a priori choice.
  fisher   -- average-linkage clustering on the CONFUSABILITY matrix |corr(J_i, J_j)| between
              per-node Jacobian columns. Nodes whose columns are highly correlated are
              indistinguishable FROM THE SENSORS, so they belong in one region whatever the
              anatomy says. This partition is derived from identifiability, not assumed.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.montage --nodes 100 --sites 0
"""
from __future__ import annotations
import argparse
import numpy as np, torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from syn_brain.core.paths import get_logger
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy, site_weights
from syn_brain.scripts.node1v2_study import OUT, AMPS, PULSE, T, WARM, WINDOW, SIGMA

H = 1e-4
BATCH = 24                 # parameter sets evaluated per diffsim call


def per_node_jacobian(net, anat, sites, params, log, n_amp=3):
    """d EEG / d log(param at node i), for every node. Returns (n_cols, n_data) and labels."""
    N = net.n
    ki = np.zeros((len(sites) * n_amp, N))
    for s_i, c in enumerate(sites):                       # Gaussian spot, not a delta
        w = site_weights(anat, int(c)).ravel()
        ki[s_i * n_amp:(s_i + 1) * n_amp] = w
    proto = ds.Protocol(ki=ki, amp=np.tile(np.array(AMPS), len(sites)),
                        pulse=PULSE, T=T, warmup_ms=WARM)
    n_cond = len(sites) * n_amp

    def run_many(perturbs):
        """perturbs: list of (param, node, signed step). One batched diffsim call."""
        K = len(perturbs)
        th = {k: torch.full((K * n_cond,), float(v), dtype=torch.float64)
              for k, v in ds.NOMINAL_EFF.items()}
        for k in th:
            th[k] = th[k].reshape(K, n_cond)
        pernode = {}
        for j, (pname, node, step) in enumerate(perturbs):
            v = torch.full((N,), float(ds.NOMINAL_EFF[pname]), dtype=torch.float64)
            v[node] = v[node] * np.exp(step)
            pernode.setdefault(pname, []).append(v)
        big = {k: v.reshape(-1) for k, v in th.items()}
        for pname, vs in pernode.items():
            # (B, N, 1): per node AND per batch row, so every perturbation in the chunk rides
            # in ONE diffsim call. ds.per_node() cannot express this -- it is for a single
            # per-node vector shared by the whole batch -- so build the 3-D layout directly
            # (diffsim._col documents it).
            stacked = torch.stack(vs)                       # (K, N)
            big[pname] = stacked.repeat_interleave(n_cond, 0).unsqueeze(-1)
        pb = ds.Protocol(ki=np.tile(ki, (K, 1)), amp=np.tile(proto.amp, K),
                         pulse=PULSE, T=T, warmup_ms=WARM)
        with torch.no_grad():
            e = ds.run(big, net, pb, noise_scale=0.0).mean(1)
            e = ds.baseline_correct(e)[..., WINDOW[0]:WINDOW[1]]
        return e.numpy().reshape(K, -1)

    cols, labels = [], []
    todo = [(p, i) for p in params for i in range(N)]
    for b0 in range(0, len(todo), BATCH):
        chunk = todo[b0:b0 + BATCH]
        plus = run_many([(p, i, +H) for p, i in chunk])
        minus = run_many([(p, i, -H) for p, i in chunk])
        cols.append((plus - minus) / (2 * H))
        labels += [f"{p}@{i}" for p, i in chunk]
        log.info("  jacobian %d/%d columns", min(b0 + BATCH, len(todo)), len(todo))
    return np.concatenate(cols, 0), labels


def region_crb(J, groups, sigma=SIGMA):
    """Region parameter = shared by its members, so its column is the SUM of member columns."""
    R = np.stack([J[g].sum(0) for g in groups])            # (n_regions, n_data)
    sens = np.sqrt((R ** 2).mean(1))
    F = R @ R.T / sigma ** 2
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(F, rcond=1e-15)), 0, None))
    se[sens <= 1e-8 * max(sens.max(), 1e-300)] = np.inf    # relative guard, not just exact zero
    return se


def partition(mat, n_reg):
    """Average-linkage clusters from a square dissimilarity matrix."""
    d = 0.5 * (mat + mat.T); np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    lab = fcluster(Z, n_reg, criterion="maxclust")
    return [np.where(lab == c)[0] for c in np.unique(lab)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=100)
    ap.add_argument("--sites", default="0")
    ap.add_argument("--params", default="a")
    ap.add_argument("--target", type=float, default=10.0, help="CRB %% a region must clear")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    log = get_logger("montage")
    sites = [int(s) for s in args.sites.split(",")]
    params = args.params.split(",")
    anat = load_anatomy(args.nodes)
    net = ds.Net.from_anatomy(anat)
    log.info("montage: N=%d, sites=%s, params=%s, CRB target %.1f%%",
             net.n, sites, params, args.target)

    J, labels = per_node_jacobian(net, anat, sites, params, log)
    N = net.n
    res = {"labels": np.array(labels), "sites": np.array(sites)}

    for pi, p in enumerate(params):
        Jp = J[pi * N:(pi + 1) * N]
        C = np.corrcoef(Jp)
        C = np.nan_to_num(C, nan=0.0)
        res[f"confuse_{p}"] = np.abs(C)
        log.info("[%s] node-column confusability |r|: median %.3f, max %.3f",
                 p, np.median(np.abs(C)[~np.eye(N, dtype=bool)]), np.abs(C)[~np.eye(N, dtype=bool)].max())
        dist = anat.dist.copy()
        for fam, mat in (("spatial", dist), ("fisher", 1.0 - np.abs(C))):
            row = []
            for n_reg in (2, 5, 10, 20, 50, N):
                if n_reg > N:
                    continue
                g = partition(mat, n_reg) if n_reg < N else [np.array([i]) for i in range(N)]
                se = 100 * region_crb(Jp, g)
                row.append((n_reg, int((se <= args.target).sum()), float(np.median(se[np.isfinite(se)]))))
            res[f"{fam}_{p}"] = np.array(row)
            log.info("[%s/%s] regions -> resolvable at %.0f%%: %s", p, fam, args.target,
                     "  ".join(f"{int(a)}->{int(b)} (med {c:.3g}%)" for a, b, c in row))
    np.savez_compressed(OUT / f"montage{args.tag}.npz", **res)
    log.info("saved montage%s.npz", args.tag)


if __name__ == "__main__":
    main()
