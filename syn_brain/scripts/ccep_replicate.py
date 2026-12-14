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


class NpyEpochs:
    """Minimal Epochs shim for the OSF release, which ships .npy + .tsv rather than .fif.

    RECORDED ADAPTATION (pre-registration section 3 permits a loader change only). The release
    stores (trials, channels, samples) in .npy, channel metadata in _channels.tsv (including a
    good/bad `status` column), and per-trial info in _epochs.tsv (including `zero_time`, the
    offset of t=0 within the epoch). Times are reconstructed as arange(n)/sfreq - zero_time.
    Nothing about the analysis windows or statistics changes.

    The release also baseline-corrects over [-0.3, 0] (stated in the .json sidecar). That window
    contains our predictor window, so it is worth being explicit: subtracting a constant leaves
    the standard-deviation predictor exactly invariant, and the response is re-baselined on
    [-0.05, 0] here, so the dataset's correction cancels there too. The mean-|amplitude| and
    band-power predictors are not strictly invariant, which is one reason all three are reported.
    """

    def __init__(self, npy, drop_bad=True):
        import pandas as pd
        base = str(npy)[: -len("_epochs.npy")]
        self._d = np.load(npy)
        ch = pd.read_csv(base + "_channels.tsv", sep="\t")
        ev = pd.read_csv(base + "_epochs.tsv", sep="\t")
        sf = float(ch["sampling_frequency"].iloc[0])
        zero = float(ev["zero_time"].iloc[0])
        keep = np.ones(len(ch), bool)
        if drop_bad:
            keep = (ch["status"].astype(str).str.lower() == "good").to_numpy()
        self._d = self._d[:, keep, :]
        self.ch_names = list(ch["name"][keep])
        self.times = np.arange(self._d.shape[2]) / sf - zero
        self.info = {"sfreq": sf}
        self.trial_type = str(ev["trial_type"].iloc[0]) if "trial_type" in ev else ""
        self.n_bad = int((~keep).sum())

    def get_data(self):
        return self._d

    def __len__(self):
        return self._d.shape[0]


def find_sessions(root):
    """All intracranial recordings, grouped by subject. Tolerant of layout."""
    # INTRACRANIAL ONLY. The release ships 323 ieeg and 323 scalp-eeg sessions side by side
    # under derivatives/epochs/sub-XX/{ieeg,eeg}/. A pattern that matches both silently doubles
    # the session count and mixes modalities -- the stimulated-contact rule (argmax of the early
    # response) is meaningless on scalp, and the responder threshold behaves differently there.
    pats = ["**/ieeg/*_epochs.npy", "**/*ieeg*.fif", "**/*ieeg*.edf", "**/*ieeg*.vhdr"]
    files = set()
    for p in pats:
        files.update(glob.glob(os.path.join(root, p), recursive=True))
    files = {f for f in files if os.sep + "eeg" + os.sep not in f.replace("ieeg", "XXXX")}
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
    ap.add_argument("--keep-bad", action="store_true",
                    help="keep channels the release flags as bad (sensitivity check)")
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
                ep = (NpyEpochs(f, drop_bad=not args.keep_bad) if f.endswith(".npy")
                      else mne.read_epochs(f, verbose=False, preload=True))
                if ep is None or len(ep) < 10 or len(ep.ch_names) < 5:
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
