"""Is the cortico-subcortical edge diffusive? State-dependence at HIPPOCAMPAL receivers.

Pre-registration: docs/hippocampal_edge_prereg.txt (2026-12-15, before this ran). Processing
is the frozen cortical pipeline (ccep_replicate), receivers restricted to scout-labelled
subcortical contacts; the 5 subcortical-stimulation sessions are excluded from the primary
and reported separately.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.hippocampal_edge
"""
from __future__ import annotations
import glob, json, os, re
import numpy as np
from scipy.stats import wilcoxon
from syn_brain.core.paths import get_logger, RESULTS_DIR
from syn_brain.scripts.ccep_replicate import (NpyEpochs, state_of, partial_spearman,
                                              PRE, BASE, RESP, STIM, RESPONDER_FACTOR)

ROOT = "syn_brain/data/osf_ccep/ccepcoreg/derivatives/epochs"
STATE = "mean_abs"          # pre-registered primary; sd and bandpower are secondary
GROUPS = {"Hippocampus": ("Hippocampus-L", "Hippocampus-R"),
          "Amygdala": ("Amygdala-L", "Amygdala-R"),
          "Putamen": ("Putamen-L", "Putamen-R")}


def labels_by_subject():
    z = np.load(RESULTS_DIR / "subcortex" / "contact_labels.npz", allow_pickle=True)
    out = {}
    for sub, name, struct, _ in z["hits"]:
        out.setdefault(str(sub), {})[str(name)] = str(struct)
    return out


def main():
    log = get_logger("hippocampal_edge")
    labels = labels_by_subject()
    per = {g: {} for g in GROUPS}                # group -> sub -> [rho]
    per["Cortical"] = {}
    reach_num = reach_den = 0
    amp_ratio = []
    sub_stim_sessions = []
    for f in sorted(glob.glob(os.path.join(ROOT, "sub-*/ieeg/*_epochs.npy"))):
        sub = os.path.basename(f).split("_")[0]
        j = f.replace("_epochs.npy", "_epochs.json")
        site = ""
        if os.path.exists(j):
            m = re.match(r"Stimulation of\s+(\S+)", json.load(open(j)).get("Description", ""), re.I)
            site = m.group(1) if m else ""
        lab = labels.get(sub, {})
        if site in lab:                          # subcortical stimulation: separate bucket
            sub_stim_sessions.append((sub, site, lab[site], f))
            continue
        ep = NpyEpochs(f, drop_bad=True)
        if len(ep) < 10:
            continue
        t, d = ep.times, ep.get_data()
        sf = ep.info["sfreq"]
        w = lambda a, b: (t >= a) & (t < b)
        stim = int(np.argmax(np.abs(d[:, :, w(*STIM)]).mean((0, 2))))
        dd = d - d[:, :, w(*BASE)].mean(2, keepdims=True)
        amp = np.abs(dd[:, :, w(*RESP)]).mean(2)
        st = state_of(d[:, :, w(*PRE)], STATE, sf)
        med = np.median(amp, 0)
        responders = [c for c in np.where(med > RESPONDER_FACTOR * np.median(med))[0]
                      if c != stim]
        hip_idx = [i for i, n in enumerate(ep.ch_names)
                   if lab.get(n, "").startswith("Hippocampus")]
        if hip_idx:
            reach_den += 1
            hits = [c for c in responders if c in set(hip_idx)]
            if hits:
                reach_num += 1
                ctx_resp = [c for c in responders if c not in set(hip_idx)]
                if ctx_resp:
                    amp_ratio.append(float(np.median(med[hits]) / np.median(med[ctx_resp])))
        for c in responders:
            other = np.median(np.delete(st, c, axis=1), 1)
            if np.std(st[:, c]) == 0 or np.std(other) == 0:
                continue
            rho = partial_spearman(st[:, c], amp[:, c], other)
            struct = lab.get(ep.ch_names[c], "")
            grp = next((g for g, names in GROUPS.items()
                        if any(struct == s for s in names)), None)
            per[grp or "Cortical"].setdefault(sub, []).append(rho)

    log.info("=" * 70)
    log.info("REACHABILITY: >=1 hippocampal responder in %d/%d cortical-stim sessions "
             "with hippocampal contacts (%.0f%%)", reach_num, reach_den,
             100 * reach_num / max(reach_den, 1))
    if amp_ratio:
        log.info("  hippocampal/cortical responder amplitude ratio: median %.2f", np.median(amp_ratio))
    res = {}
    for g in ("Hippocampus", "Cortical", "Amygdala", "Putamen"):
        subs = {s: np.median(v) for s, v in per[g].items() if len(v) >= 3}
        v = np.array(list(subs.values()))
        if len(v) >= 5:
            p = wilcoxon(v).pvalue
            log.info("%-12s median per-subject rho %+.3f  subjects %d (>0: %d)  p %.2e%s",
                     g, np.median(v), len(v), (v > 0).sum(), p,
                     "   <- PRIMARY" if g == "Hippocampus" else "")
            res[g] = dict(median=float(np.median(v)), n=len(v), p=float(p))
        else:
            log.info("%-12s underpowered: %d subjects with >=3 contact-sessions", g, len(v))
            res[g] = dict(n=len(v))
    hip = res.get("Hippocampus", {})
    if "p" in hip:
        verdict = ("NON-DIFFUSIVE GAIN AT THE CORTICO-HIPPOCAMPAL EDGE (same as cortex)"
                   if hip["median"] > 0 and hip["p"] < 0.05 else
                   "DIFFUSIVE-LIKE EDGE (hybrid coupling indicated)"
                   if hip["median"] < 0 and hip["p"] < 0.05 else "INCONCLUSIVE")
        log.info("PRIMARY VERDICT (rule in docs/hippocampal_edge_prereg.txt): %s", verdict)
    log.info("subcortical-STIMULATION sessions (separate, reverse edge): %d", len(sub_stim_sessions))
    for sub, site, struct, _ in sub_stim_sessions:
        log.info("   %s stim %s (%s)", sub, site, struct)
    out = RESULTS_DIR / "subcortex"
    np.savez_compressed(out / "hippocampal_edge.npz",
                        **{f"{g}_{s}": np.array(v) for g, d_ in per.items()
                           for s, v in d_.items()},
                        reach=np.array([reach_num, reach_den]))
    log.info("saved %s", out / "hippocampal_edge.npz")


if __name__ == "__main__":
    main()
