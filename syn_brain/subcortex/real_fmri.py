"""Fetch public resting-state fMRI (ABIDE preprocessed, typical controls) with nilearn and extract
  cortex      Schaefer-200 / 7-network parcels, the atlas of our structural connectome
              (external/pytepfit: Schaefer2018_200Parcels_7Networks);
  subcortex   the 61 non-cortical Seitzman-2018 ROIs (thalamus 12, basal ganglia 16, cerebellum 27,
              hippocampus 4, amygdala 2; 4 mm spheres), the atlas CRRP uses for its THA / BG / CB
              routes, plus the 14 Harvard-Oxford subcortical nuclei as a coarse cross-check.

    PYTHONPATH=. .venv/bin/python -m syn_brain.subcortex.real_fmri --sites UM_1 USM PITT --n 60

Why these sites: LCF / CRRP use HCP S1200 (4 x 1200 TRs at 0.72 s), which needs a ConnectomeDB
account. ABIDE is open but runs are short; UM_1 (~300 vols, TR 2 s), USM (~240) and Leuven /
Stanford (~240) are the longest. Pitt (~196 vols, TR 1.5 s) was fetched first.

Raw volumes go to nilearn's cache (~/nilearn_data, outside the repo, ~100 MB per subject).
Each subject's parcellated series is cached in results/subcortex/real/subjects/<FILE_ID>.npz, so
reruns and interrupted downloads resume. The combined file abide_schaefer200.npz holds
  ts      (T, 200) z-scored cortex      ts_sub  (T, 61) z-scored Seitzman non-cortical
  ts_ho   (T, 14) z-scored HO subcortex  site, sub, tr, labels, sub_labels, sub_region, ho_labels
ABIDE: Craddock et al., Preprocessed Connectomes Project, C-PAC, band-pass, no GSR.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np

from syn_brain.core.paths import RESULTS_DIR

OUT = RESULTS_DIR / "subcortex" / "real"
SUBJ = OUT / "subjects"
HO_KEEP = ("Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala", "Accumbens")


def atlases():
    from nilearn import datasets
    schaefer = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
    seitz = datasets.fetch_coords_seitzman_2018(ordered_regions=True)
    regions = np.asarray(seitz.regions)
    keep = ~np.char.startswith(regions.astype(str), "cortex")
    coords = seitz.rois[["x", "y", "z"]].to_numpy()[keep]
    ho = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    ho_lab = [l for l in ho.labels if any(k in l for k in HO_KEEP)]
    return schaefer, coords, regions[keep], ho, ho_lab


def maskers(schaefer, coords, ho, ho_lab):
    from nilearn.image import load_img, new_img_like
    from nilearn.maskers import NiftiLabelsMasker, NiftiSpheresMasker
    kw = dict(standardize="zscore_sample", detrend=True)
    m_ctx = NiftiLabelsMasker(labels_img=schaefer.maps, **kw)
    m_sub = NiftiSpheresMasker(seeds=[tuple(c) for c in coords], radius=4.0, allow_overlap=True, **kw)
    # relabel HO so only the kept nuclei remain, numbered 1..14 in ho_lab order
    img = load_img(ho.maps)
    data = np.asarray(img.dataobj).astype(int)
    new = np.zeros_like(data)
    for k, lab in enumerate(ho_lab, 1):
        new[data == ho.labels.index(lab)] = k
    m_ho = NiftiLabelsMasker(labels_img=new_img_like(img, new), **kw)
    return m_ctx, m_sub, m_ho


def extract(f, ms, min_tr):
    import nibabel as nib
    x = ms[0].fit_transform(f)
    if x.shape[0] < min_tr or x.shape[1] != 200:
        return None
    return {"ts": x.astype(np.float32), "ts_sub": ms[1].fit_transform(f).astype(np.float32),
            "ts_ho": ms[2].fit_transform(f).astype(np.float32),
            "tr": float(nib.load(f).header.get_zooms()[-1])}


def combine(regions, ho_lab, labels):
    rows = []
    for p in sorted(SUBJ.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        rows.append({k: z[k] for k in z.files})
    if not rows:
        return
    obj = lambda k: np.array([r[k] for r in rows] + [None], dtype=object)[:-1]   # noqa: E731
    np.savez(OUT / "abide_schaefer200.npz", ts=obj("ts"), ts_sub=obj("ts_sub"), ts_ho=obj("ts_ho"),
             site=np.array([str(r["site"]) for r in rows]), sub=np.array([str(r["sub"]) for r in rows]),
             tr=np.array([float(r["tr"]) for r in rows]), labels=np.array(labels),
             sub_region=np.array(regions), ho_labels=np.array(ho_lab))
    T = [len(r["ts"]) for r in rows]
    print(f"wrote {OUT / 'abide_schaefer200.npz'}: {len(rows)} subjects, T {min(T)}-{max(T)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", default=["UM_1", "USM", "PITT"])
    ap.add_argument("--n", type=int, default=200, help="max subjects per site")
    ap.add_argument("--min-tr", type=int, default=150, help="drop runs shorter than this many volumes")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    from nilearn import datasets
    schaefer, coords, regions, ho, ho_lab = atlases()
    ms = maskers(schaefer, coords, ho, ho_lab)
    labels = [l.decode() if isinstance(l, bytes) else str(l) for l in schaefer.labels]
    labels = [l for l in labels if l.lower() != "background"]
    SUBJ.mkdir(parents=True, exist_ok=True)
    for site in a.sites:
        abide = datasets.fetch_abide_pcp(n_subjects=a.n, SITE_ID=[site], pipeline="cpac",
                                         band_pass_filtering=True, global_signal_regression=False,
                                         derivatives=["func_preproc"], quality_checked=True, DX_GROUP=2)
        pheno = abide.phenotypic
        for i, f in enumerate(abide.func_preproc):
            fid = str(pheno["FILE_ID"].iloc[i])
            if (SUBJ / f"{fid}.npz").exists():
                continue
            r = extract(f, ms, a.min_tr)
            if r is None:
                print("skip (short run)", fid, flush=True)
                continue
            np.savez(SUBJ / f"{fid}.npz", site=site, sub=str(pheno["SUB_ID"].iloc[i]), **r)
            print(site, fid, r["ts"].shape, r["ts_sub"].shape, r["ts_ho"].shape, "TR", r["tr"], flush=True)
        combine(regions, ho_lab, labels)


if __name__ == "__main__":
    main()
