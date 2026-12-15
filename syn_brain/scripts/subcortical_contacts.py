"""E-scout: do any depth contacts in the OSF release sit in SUBCORTICAL structures?

Why it matters: the single largest gap between this project and the PD programme is that our
model is cortex-only (hu_meeting report, section 7). If any of the release's sEEG contacts sit
in thalamus / basal ganglia / hippocampus, then cortico-subcortical coupling is measurable
TODAY, with a known input, from data already in hand -- the highest-value item on the
"what we would ask Davide for" list, answered without asking.

Method (SCOUT-GRADE, stated plainly): electrode coordinates from the release's
*_electrodes.tsv (extracted from the OSF zips by scripts/fetch_osf_metadata.sh), taken in the
release's MNI space if provided (coordsystem.json decides; subject-space-only coordinates are
skipped and counted). Each contact is looked up in FreeSurfer fsaverage aseg.mgz (MNI305);
the MNI152->MNI305 difference (~1-2 mm) and electrode localisation error are of the same
order, so labels within 2 mm of a subcortical voxel are reported as hits, and this is a
screening result, not an anatomical claim.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.subcortical_contacts --meta <zips_meta_dir>
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
from syn_brain.core.paths import get_logger, RESULTS_DIR

ASEG = "/home/william/mne_data/MNE-sample-data/subjects/fsaverage/mri/aseg.mgz"
SUBCORT = {10: "Thalamus-L", 49: "Thalamus-R", 11: "Caudate-L", 50: "Caudate-R",
           12: "Putamen-L", 51: "Putamen-R", 13: "Pallidum-L", 52: "Pallidum-R",
           17: "Hippocampus-L", 53: "Hippocampus-R", 18: "Amygdala-L", 54: "Amygdala-R",
           26: "Accumbens-L", 58: "Accumbens-R", 16: "Brain-Stem",
           28: "VentralDC-L", 60: "VentralDC-R"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="dir containing extracted sub-*/ieeg/*electrodes.tsv")
    a = ap.parse_args()
    log = get_logger("subcortical_contacts")
    import nibabel as nib
    import pandas as pd
    img = nib.load(ASEG)
    aseg = np.asarray(img.dataobj)
    inv = np.linalg.inv(img.affine)

    def label_at(xyz_mm, tol_mm=2):
        v = (inv @ np.r_[xyz_mm, 1.0])[:3]
        best = 0
        for dz in range(-tol_mm, tol_mm + 1):
            for dy in range(-tol_mm, tol_mm + 1):
                for dx in range(-tol_mm, tol_mm + 1):
                    if dx * dx + dy * dy + dz * dz > tol_mm * tol_mm:
                        continue
                    i, j, k = (v + [dx, dy, dz]).round().astype(int)
                    if 0 <= i < aseg.shape[0] and 0 <= j < aseg.shape[1] and 0 <= k < aseg.shape[2]:
                        val = int(aseg[i, j, k])
                        if val in SUBCORT and (dx, dy, dz) == (0, 0, 0):
                            return val, 0.0
                        if val in SUBCORT and best == 0:
                            best = val
        return best, (np.nan if best else None)

    files = sorted(glob.glob(os.path.join(a.meta, "**", "*electrodes.tsv"), recursive=True))
    log.info("%d electrodes.tsv files", len(files))
    hits, skipped, n_contacts = [], [], 0
    for f in files:
        sub = os.path.basename(f).split("_")[0]
        cs_files = glob.glob(os.path.join(os.path.dirname(f), "*coordsystem.json"))
        space = ""
        if cs_files:
            space = json.load(open(cs_files[0])).get("iEEGCoordinateSystem", "")
        if "mni" not in space.lower() and "152" not in space and "305" not in space:
            skipped.append((sub, space or "unknown")); continue
        df = pd.read_csv(f, sep="\t")
        for _, row in df.iterrows():
            try:
                xyz = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
            except (ValueError, KeyError):
                continue
            if not np.isfinite(xyz).all():
                continue
            n_contacts += 1
            # BIDS MNI coords are in mm (sanity: if |xyz| < 1 everywhere it is metres)
            if np.abs(xyz).max() < 1.0:
                xyz = xyz * 1000
            val, d = label_at(xyz)
            if val:
                hits.append((sub, str(row.get("name", "?")), SUBCORT[val],
                             "exact" if d == 0.0 else "<=2mm"))
    log.info("contacts checked: %d (files skipped for non-MNI space: %d %s)",
             n_contacts, len(skipped), skipped[:5])
    log.info("SUBCORTICAL HITS: %d", len(hits))
    bysub, bystruct = {}, {}
    for sub, name, struct, how in hits:
        bysub.setdefault(sub, []).append((name, struct, how))
        bystruct[struct] = bystruct.get(struct, 0) + 1
    for s, v in sorted(bystruct.items(), key=lambda kv: -kv[1]):
        log.info("  %-16s %d", s, v)
    for sub in sorted(bysub):
        log.info("  %s: %s", sub, ", ".join(f"{n}->{st}" for n, st, _ in bysub[sub][:12]))
    out = RESULTS_DIR / "subcortex"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "contact_labels.npz",
                        hits=np.array([list(h) for h in hits], dtype=object) if hits
                        else np.zeros((0, 4), dtype=object),
                        n_contacts=n_contacts, allow_pickle=True)
    log.info("saved %s", out / "contact_labels.npz")


if __name__ == "__main__":
    main()
