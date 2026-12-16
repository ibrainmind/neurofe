"""Edge-EEG axis: how much does a LOW-CHANNEL montage know? CRB vs channel count.

Serves William's long-run goal (2026-12-15): low-channel headsets/headbands for daily-life
biomarker calibration. On the S1 12-node system (10 cortical + 2 hippocampal nodes, cortical
stimulation), compute CRB(a_ctx) and CRB(a_hip) at 20 dB per-channel SNR for scalp montages of
K channels: even-coverage subsets (farthest-point sampling on electrode positions) for
K in (185, 64, 32, 16, 8, 4), plus FRONTAL-ONLY subsets (headband reality: the K most anterior
electrodes) for K in (8, 4). DESCRIPTIVE -- no thresholds; this maps the information curve the
headband question lives on. Caveats inherited from S1: sphere head model, white per-channel
noise (flatters dense montages by ignoring spatially correlated physiological noise -- stated
wherever these numbers are quoted; the LOW-K end is the trustworthy end of the curve).

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.edge_channels
"""
from __future__ import annotations
import glob, json
import numpy as np
import torch
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.core import diffsim as ds
import syn_brain.scripts.s1_observability as s1

OUT = RESULTS_DIR / "subcortex"
KS = (185, 64, 32, 16, 8, 4)
K_FRONT = (8, 4)
SNR = 10.0


def electrode_positions():
    import pandas as pd
    sub = "syn_brain/data/osf_ccep/ccepcoreg/derivatives/epochs/sub-01"
    el = pd.read_csv(glob.glob(f"{sub}/eeg/*electrodes.tsv")[0], sep="\t")
    return {str(r["name"]): np.array([r["x"], r["y"], r["z"]], float)
            for _, r in el.iterrows()}


def farthest_point(names, pos, k):
    P = np.array([pos[n] for n in names])
    chosen = [int(np.argmax(P[:, 2]))]                  # start at the vertex-most electrode
    while len(chosen) < k:
        dmin = np.min(np.linalg.norm(P[:, None] - P[chosen][None], axis=2), axis=1)
        dmin[chosen] = -1
        chosen.append(int(np.argmax(dmin)))
    return np.array(sorted(chosen))


def main():
    log = get_logger("edge_channels")
    torch.set_num_threads(3)
    sc, d12, cen_ctx, idx = s1.anatomy12()
    net = ds.Net(w_n=torch.tensor(sc), dist=torch.tensor(d12),
                 lm_dm=torch.eye(s1.N, dtype=torch.float64), n=s1.N, c=s1.N)
    L = s1.scalp_leadfield(cen_ctx)                     # (185, 12), avg-referenced
    pos = electrode_positions()
    import pandas as pd
    sub = "syn_brain/data/osf_ccep/ccepcoreg/derivatives/epochs/sub-01"
    names = list(pd.read_csv(glob.glob(f"{sub}/eeg/*electrodes.tsv")[0], sep="\t")["name"].astype(str))

    # truths: 3 teachers, as in S1 (its truth_z build, seeds 300-302)
    from syn_brain.core.params import draw_teacher
    seeds = (300, 301, 302)
    truth_z = np.zeros((len(seeds), 10))
    for i, s in enumerate(seeds):
        eff = draw_teacher(s1.N, seed=s, spread=0.5).effective
        rng = np.random.default_rng(400 + s)
        truth_z[i, 0] = np.log(eff["a"] / ds.NOMINAL_EFF["a"])
        truth_z[i, 1] = rng.uniform(-0.5, 0.5)
        for j, p_ in enumerate(s1.GLOBALS):
            base = s1.GSTAR if p_ == "g" else ds.NOMINAL_EFF[p_]
            truth_z[i, 2 + j] = np.log(
                eff[p_] * (s1.GSTAR / ds.NOMINAL_EFF["g"] if p_ == "g" else 1) / base)

    # FD Jacobian over node signals ONCE; channel subsets are projections after the fact
    h = 1e-3
    zs = [truth_z]
    for j in range(10):
        for sgn in (+1, -1):
            zp = truth_z.copy(); zp[:, j] += sgn * h; zs.append(zp)
    allz = torch.tensor(np.concatenate(zs, 0))
    sims = s1.node_sims(allz, net, allz.shape[0]).reshape(21, len(seeds), len(s1.AMPS),
                                                          s1.N, -1)

    def crb_for(rows):
        Lk = L[rows] - L[rows].mean(0, keepdims=True)   # re-reference within the montage
        proj = s1.project(sims.reshape(-1, len(s1.AMPS), s1.N, sims.shape[-1]), Lk)
        proj = proj.reshape(21, len(seeds), -1)
        J = (proj[1::2] - proj[2::2]) / (2 * h)
        out = []
        for i in range(len(seeds)):
            sig = float(proj[0, i].pow(2).mean().sqrt()) / SNR
            F = (J[:, i] @ J[:, i].T) / sig ** 2
            C = torch.linalg.pinv(F)
            out.append((100 * float(C[0, 0].sqrt()), 100 * float(C[1, 1].sqrt())))
        a_ctx, a_hip = np.median([o[0] for o in out]), np.median([o[1] for o in out])
        return a_ctx, a_hip

    log.info("CRB at 20 dB per-channel SNR (white-noise caveat: dense montages flattered)")
    res = {}
    for k in KS:
        rows = farthest_point(names, pos, k) if k < len(names) else np.arange(len(names))
        res[f"even{k}"] = crb_for(rows)
        log.info("  even coverage K=%3d: CRB(a_ctx) %7.2f%%   CRB(a_hip) %8.2f%%",
                 k, *res[f"even{k}"])
    order = np.argsort([-pos[n][1] for n in names])      # most anterior first (y = front)
    for k in K_FRONT:
        rows = np.array(sorted(order[:k]))
        res[f"front{k}"] = crb_for(rows)
        log.info("  FRONTAL only  K=%3d: CRB(a_ctx) %7.2f%%   CRB(a_hip) %8.2f%%",
                 k, *res[f"front{k}"])
    np.savez_compressed(OUT / "edge_channels.npz",
                        **{k: np.array(v) for k, v in res.items()})
    log.info("saved %s", OUT / "edge_channels.npz")


if __name__ == "__main__":
    main()
