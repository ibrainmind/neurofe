"""Scalp SINGLE-CHANNEL split-half reliability: the control study A declared missing.

Study A's O4 found depth- and scalp-fitted parameters share nothing (rho ~ 0). Two readings
were left open (study A report, section O4; modality-wall prereg M3 table): the scalp fit is
(a) internally RELIABLE but measures something different (a mixing/head-model problem), or
(b) just noise. This settles it with the identical frozen pipeline: even/odd-trial halves of
every scalp session, own data-driven inits, same gate, same RELIABLE threshold as study A's O1
(median per-subject rho >= 0.6 AND Wilcoxon p < .05; >= 5 dual-gated sessions per subject,
>= 10 subjects). Declared before running: either outcome is informative --
(a) strengthens the volume-conduction account (the mixture is stable, so modelling it can
work); (b) says single-channel scalp fits are not a measurement at all.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.scalp_splithalf          # fit
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.scalp_splithalf analyse
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.stats import wilcoxon, spearmanr
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.scripts.cohort_reliability import (all_sessions, traces_for, grid_sims,
                                                  init_from_grid, fit_chunk, GATE, PARAMS,
                                                  CHUNK, OUT as COHORT_OUT)

ROOT = "syn_brain/data/osf_ccep/ccepcoreg/derivatives/epochs"
OUT = RESULTS_DIR / "cohort_reliability"        # lives with study A, distinct prefix


def build(log):
    grid, sims = grid_sims()
    rows = []
    for s in [x for x in all_sessions(ROOT) if x["mod"] == "eeg"]:
        tr, why = traces_for(s)
        if tr is None:
            continue
        for arm, key in (("h1_own", "h1"), ("h2_own", "h2")):
            corr, la, lb, sg = init_from_grid(tr[key], grid, sims)
            y = tr[key] * sg
            y = y / max(np.sqrt((y ** 2).mean()), 1e-30)
            rows.append(dict(sub=s["sub"], ses=s["ses"], mod="eeg", site=s["site"],
                             cur=s["cur"], arm=arm, chan=tr["chan"],
                             n_trials=tr["n_trials"], rms=tr["rms"],
                             init_corr=corr, la=la, lb=lb, sign=sg, trace=y))
    log.info("scalp half rows: %d", len(rows))
    return rows


def run_fits(log):
    rows = build(log)
    meta = ("sub", "ses", "mod", "site", "cur", "arm", "chan", "n_trials", "rms",
            "init_corr", "la", "lb", "sign")
    for c0 in range(0, len(rows), CHUNK):
        ci = c0 // CHUNK
        f = OUT / f"scalph_chunk{ci:03d}.npz"
        if f.exists():
            log.info("chunk %d exists, skipping", ci); continue
        chunk = rows[c0:c0 + CHUNK]
        log.info("scalph chunk %d: %d rows", ci, len(chunk))
        fitted, losses, atb = fit_chunk(chunk, log, f"sh{ci}")
        np.savez_compressed(f, loss=losses, at_bound=atb,
                            **{p_: fitted[p_] for p_ in PARAMS},
                            **{m: np.array([r[m] for r in chunk]) for m in meta})
        log.info("scalph chunk %d saved: gate pass %d/%d", ci,
                 int((losses <= GATE).sum()), len(chunk))
    log.info("SCALP HALVES DONE")


def analyse(log):
    import glob
    cols = {}
    for f in sorted(glob.glob(str(OUT / "scalph_chunk*.npz"))):
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            cols.setdefault(k, []).append(z[k])
    d = {k: np.concatenate(v) for k, v in cols.items()}
    ses, arm, subs = d["ses"], d["arm"], d["sub"]
    gated = d["loss"] <= GATE
    i1 = {str(s): i for i, s in enumerate(ses) if arm[i] == "h1_own"}
    i2 = {str(s): i for i, s in enumerate(ses) if arm[i] == "h2_own"}
    common = sorted(set(i1) & set(i2))
    j1 = np.array([i1[s] for s in common]); j2 = np.array([i2[s] for s in common])
    ok = gated[j1] & gated[j2]
    log.info("scalp sessions with both halves gated: %d/%d", int(ok.sum()), len(common))
    for p_ in PARAMS:
        rhos = []
        for s in np.unique(subs[j1][ok]):
            m = ok & (subs[j1] == s)
            if m.sum() < 5 or np.std(d[p_][j1][m]) == 0 or np.std(d[p_][j2][m]) == 0:
                continue
            rhos.append(spearmanr(d[p_][j1][m], d[p_][j2][m]).statistic)
        v = np.array(rhos)
        if len(v) >= 10:
            p = wilcoxon(v).pvalue
            ok_ = np.median(v) >= 0.6 and p < 0.05
            log.info("  %-3s median rho %+.3f  subjects %d  p %.2e  -> %s",
                     p_, np.median(v), len(v), p, "RELIABLE" if ok_ else "no")
        else:
            log.info("  %-3s NO USABLE COHORT (%d subjects)", p_, len(v))


def main():
    log = get_logger("scalp_splithalf")
    if len(sys.argv) > 1 and sys.argv[1] == "analyse":
        analyse(log)
    else:
        run_fits(log)


if __name__ == "__main__":
    main()
