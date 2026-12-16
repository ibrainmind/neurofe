# Server migration note (written 2026-12-15, end of the two-day run)

William is moving to a new, more capable server. This file is the handoff: what must move,
how to rebuild what doesn't, and what runs first.

## 1. What is in git vs what must be moved or rebuilt

**In git (nothing to do):** all code, preregs, DECISIONS.md, reports/PDFs, the Schaefer
centroids CSV, and one force-added result (`results/subcortex/real/abide_schaefer200.npz`).

**NOT in git — copy or rebuild:**

| item | size | copy | rebuild from scratch |
|---|---|---|---|
| `syn_brain/data/osf_ccep/` (CCEP cohort: epochs + anat + electrode metadata) | 26 GB | rsync from old server | re-download: the six OSF zip parts (URLs + size verification in `scripts/fetch_osf_metadata.sh`; total ~24 GB), then extract `ccepcoreg/derivatives/epochs/**` and `ccepcoreg/sub-*/anat/**` and all `*electrodes.tsv` / `*coordsystem.json`. 7z handles the multipart zip pointed at the `.zip` with `.z01..z05` present. Verify: 323 ieeg + 323 eeg `*_epochs.npy`, 108 electrodes files. |
| `syn_brain/results/` (every cached fit: study-A chunks, S1, cross_fix cells, leadfields, labels) | ~0.7 GB | **strongly prefer rsync** — these are the data products behind every DECISIONS entry | re-running everything costs ~a day of compute; study-A chunks (`results/cohort_reliability/chunk*.npz`) are the depth ground truth that the modality-wall and scalp studies JOIN AGAINST — without them those analyses cannot run |
| `~/mne_data/MNE-sample-data` (fsaverage aseg for contact labelling) | ~1.5 GB | optional | `mne.datasets.sample.data_path()` re-downloads |

## 2. Environment

- Python 3.12 venv at repo root: `bash setup_venv.sh` (or equivalent), then the packages added
  since: `pip install nibabel` (mne, pandas, scipy, torch are in the base setup).
- LaTeX for report builds: TinyTeX was at `~/.TinyTeX` (each `paper/*/build.sh` adds it to
  PATH); any pdflatex works.
- Sanity gate before any science: `PYTHONPATH=. .venv/bin/python -m pytest syn_brain/tests -q`
  (21 tests; the diffsim suite pins simulator semantics incl. the new `buffer_rate=1`
  bit-identity and per-row batched nets).
- Thread/benchmark note: all chunk sizes (e.g. `CHUNK=320` in `modality_wall.py`,
  `cohort_reliability.py`) were tuned for the old 8-core/31 GB box. On a bigger server they
  can grow; the Euler loop is dispatch-bound, so larger batches are nearly free until the
  autograd memory of the delay buffer binds (~7 GB per 320-row network chunk).

## 3. The pending compute queue (stopped cleanly at migration)

Run `bash syn_brain/scripts/pending_runs.sh` — every stage is chunk-cached/resumable, and each
has a frozen prereg with verdict rules:

1. **Scalp single-channel split-half** (`scalp_splithalf.py`, prereg in its docstring) —
   stopped at chunk 0, iteration ~0; resumes from zero. Settles study-A O4's ambiguity.
2. **Modality-wall ATTEMPT 2** (`modality_wall.py --attempt2`; addendum in
   `docs/modality_wall_prereg.txt`) — variable-projection orientations; smoke showed 9/10
   gated vs attempt 1's 0/309. M3 split-half is the overfitting arbiter. Leadfields rebuild
   in ~3 min if `results/modality_wall/leadfield_sub-*.npz` didn't move.
3. **Coupling hybrid arm** (`coupling_hybrid.py`; reframe addendum in
   `docs/coupling_decision_prereg.txt`) — laplacian warm-start -> momi refine; decides
   whether "both" is literal.
4. **Edge-channels curve** (`edge_channels.py`) — CRB vs channel count incl. frontal-only
   headband montages; serves the low-channel-EEG long-run goal.

After those, the designed-but-not-started items: **S2 of the subcortex path** (fit
cortico-hippocampal subnetworks to the 249 hippocampal-recording sessions with the held-out
contact-prediction trick; design in `paper/subcortex_path/report.pdf`) and the S1 follow-ups
chosen by its verdict (see DECISIONS 2026-12-15, S1 entry).

## 4. Known paths that assume the old machine

- `scripts/subcortical_contacts.py`: `ASEG = /home/william/mne_data/...` — update or symlink.
- `paper/*/build.sh`: TinyTeX path appended to PATH; harmless if pdflatex is elsewhere.
- Session waiter scripts lived in the Claude session scratchpad (ephemeral) — superseded by
  `scripts/pending_runs.sh` (committed).
