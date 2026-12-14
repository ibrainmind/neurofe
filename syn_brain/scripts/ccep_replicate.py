"""Replicate the CCEP coupling test across all subjects of the open Momi 2025 release.

Pre-registration: syn_brain/docs/ccep_replication_prereg.txt, written before the download
finished and before any subject beyond sub-01 was examined. Nothing in the processing below
may be changed after seeing the result; the only adaptation permitted (and recorded) is how
epochs are formed if the release ships continuous rather than epoched data.

THE QUESTION. neurofe's Laplacian coupling is identically sum_k w_jk (E_k - E_j) -- it
transmits DIFFERENCES only. If cortex behaves that way, a site that is already active before
the pulse should show a SMALLER evoked response. Diffusive predicts negative; non-diffusive
predicts ~zero. sub-01 gave +0.14 to +0.17 across three state measures, i.e. contradicted in
sign. This asks whether that holds across subjects.

THE STATISTICAL POINT THAT MOTIVATES THE WHOLE RUN. In sub-01 we pooled 89 contacts from 7
stimulation sites into one test. Contacts within a subject share an anatomy, an implantation,
a pathology and a medication state, so pooling them overstates the evidence -- it is
pseudo-replication. Here the unit of analysis is the SUBJECT: aggregate within subject first,
then test across subjects. The naive pooled number is also reported, labelled as such, only
so the two can be compared.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.ccep_replicate --root <bids_dir>
"""
from __future__ import annotations
import argparse, glob, os, re, warnings
import numpy as np
from scipy.stats import spearmanr, rankdata, wilcoxon

STATE_MEASURES = ("sd", "mean_abs", "bandpower_8_30")
PRE = (-0.30, -0.20)      # predictor window -- disjoint from the baseline on purpose
BASE = (-0.05, 0.0)
RESP = (0.02, 0.25)
STIM = (0.003, 0.02)
RESPONDER_FACTOR = 3.0


def partial_spearman(x, y, z):
    """Spearman(x, y) controlling for z, via residuals of the rank transforms."""
    X, Y, Z = (rankdata(v) for v in (x, y, z))
    Z = np.c_[np.ones(len(Z)), Z]
    rx = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    ry = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def state_of(seg, measure, sfreq):
    if measure == "sd":
        return seg.std(2)
    if measure == "mean_abs":
        return np.abs(seg).mean(2)
    x = seg - seg.mean(2, keepdims=True)
    F = np.fft.rfft(x, axis=2)
    f = np.fft.rfftfreq(x.shape[2], 1.0 / sfreq)
    return np.abs(F[:, :, (f >= 8) & (f <= 30)]).mean(2)


def session_rhos(ep, measure):
    """Partial rho per responding contact for one stimulation session."""
    import mne
    t, d = ep.times, ep.get_data()
    sf = ep.info["sfreq"]
    w = lambda a, b: (t >= a) & (t < b)
    stim = int(np.argmax(np.abs(d[:, :, w(*STIM)]).mean((0, 2))))
    dd = d - d[:, :, w(*BASE)].mean(2, keepdims=True)
    amp = np.abs(dd[:, :, w(*RESP)]).mean(2)
    st = state_of(d[:, :, w(*PRE)], measure, sf)
    med = np.median(amp, 0)
    responders = [c for c in np.where(med > RESPONDER_FACTOR * np.median(med))[0] if c != stim]
    out = []
    for c in responders:
        other = np.median(np.delete(st, c, axis=1), 1)
        if np.std(st[:, c]) == 0 or np.std(other) == 0:
            continue
        out.append(partial_spearman(st[:, c], amp[:, c], other))
    return out, ep.ch_names[stim], len(responders)


def find_sessions(root):
    """All intracranial recordings, grouped by subject. Tolerant of layout."""
    pats = ["**/*ieeg*.fif", "**/*ieeg*.edf", "**/*ieeg*.vhdr", "**/*ieeg*.set",
            "**/ieeg/*.fif", "**/ieeg/*.edf"]
    files = set()
    for p in pats:
        files.update(glob.glob(os.path.join(root, p), recursive=True))
    bysub = {}
    for f in sorted(files):
        m = re.search(r"(sub-[A-Za-z0-9]+)", f)
        if m:
            bysub.setdefault(m.group(1), []).append(f)
    return bysub


def main():
    import mne
    warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bysub = find_sessions(args.root)
    print(f"found {len(bysub)} subjects, {sum(len(v) for v in bysub.values())} sessions\n")
    per_subject = {m: {} for m in STATE_MEASURES}
    pooled = {m: [] for m in STATE_MEASURES}
    nsess = {}

    for sub, files in sorted(bysub.items()):
        got = {m: [] for m in STATE_MEASURES}
        ok = 0
        for f in files:
            try:
                ep = (mne.read_epochs(f, verbose=False, preload=True)
                      if f.endswith(".fif") and "epo" in os.path.basename(f) or f.endswith(".fif")
                      else None)
                if ep is None or len(ep) < 10:
                    continue
            except Exception:
                continue
            for m in STATE_MEASURES:
                try:
                    r, _, _ = session_rhos(ep, m)
                except Exception:
                    r = []
                got[m] += r
            ok += 1
        if ok == 0 or not got["sd"]:
            print(f"  {sub}: no usable sessions"); continue
        nsess[sub] = ok
        for m in STATE_MEASURES:
            if got[m]:
                per_subject[m][sub] = float(np.median(got[m]))
                pooled[m] += got[m]
        print(f"  {sub}: {ok} sessions, {len(got['sd']):4d} responding contacts, "
              f"subject median rho(sd) = {per_subject['sd'].get(sub, float('nan')):+.3f}")

    print("\n" + "=" * 78)
    print("PRIMARY OUTCOME -- unit of analysis is the SUBJECT (pre-registered)")
    print("=" * 78)
    print(f"{'state measure':<18}{'n subj':>7}{'median rho':>12}{'% subj >0':>11}{'Wilcoxon p':>13}")
    for m in STATE_MEASURES:
        v = np.array(list(per_subject[m].values()))
        if len(v) < 3:
            print(f"{m:<18}{len(v):>7}   too few subjects"); continue
        p = wilcoxon(v).pvalue
        print(f"{m:<18}{len(v):>7}{np.median(v):>+12.3f}{100*(v>0).mean():>10.0f}%{p:>13.2e}")
    print("\nSECONDARY -- naive pooled over all contacts (PSEUDO-REPLICATED, for comparison)")
    for m in STATE_MEASURES:
        v = np.array(pooled[m])
        print(f"  {m:<18} n={len(v):5d} contacts  median {np.median(v):+.3f}  "
              f"p={wilcoxon(v).pvalue:.1e}")

    v = np.array(list(per_subject["sd"].values()))
    print("\n" + "=" * 78)
    if len(v) >= 3:
        p = wilcoxon(v).pvalue
        verdict = ("CONTRADICTED -- sub-01 replicates" if (np.median(v) > 0 and p < .05)
                   else "SUPPORTED -- sub-01 was an artifact; retract" if (np.median(v) < 0 and p < .05)
                   else "INCONCLUSIVE")
        print(f"DIFFUSIVE PREDICTION (negative rho): {verdict}")
        print(f"  subject-level median {np.median(v):+.3f}, n={len(v)}, p={p:.2e}")
    if args.out:
        np.savez_compressed(args.out,
                            **{f"subj_{m}": np.array(list(per_subject[m].values()))
                               for m in STATE_MEASURES},
                            subjects=np.array(list(per_subject["sd"].keys())))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
