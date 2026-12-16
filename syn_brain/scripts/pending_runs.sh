#!/bin/bash
# Pending compute queue at the 2026-12-15 server migration (see docs/MIGRATION.md).
# Every stage is chunk-cached and resumable; re-running a completed stage is a no-op.
# Run from the repo root. Expects the dataset at syn_brain/data/osf_ccep/ and the
# study-A results in syn_brain/results/cohort_reliability/ (MIGRATION.md explains both).
set -e
cd "$(dirname "$0")/../.."
PY="PYTHONPATH=. .venv/bin/python"

# 1. Scalp single-channel split-half (O4 disambiguation; was stopped mid-chunk-0)
eval $PY -m syn_brain.scripts.scalp_splithalf
eval $PY -m syn_brain.scripts.scalp_splithalf analyse

# 2. Modality-wall ATTEMPT 2 (variable-projection orientations; prereg addendum).
#    Needs leadfields: results/modality_wall/leadfield_sub-*.npz (rebuild: --stage leadfields)
eval $PY -m syn_brain.scripts.modality_wall --stage leadfields
eval $PY -m syn_brain.scripts.modality_wall --stage full    --attempt2
eval $PY -m syn_brain.scripts.modality_wall --stage halves  --attempt2
eval $PY -m syn_brain.scripts.modality_wall --stage analyse --attempt2

# 3. Coupling hybrid arm (the "both" hypothesis; reframe addendum thresholds)
eval $PY -m syn_brain.scripts.coupling_hybrid

# 4. Edge-channels information curve (headband goal; cheap, no-grad)
eval $PY -m syn_brain.scripts.edge_channels

echo "PENDING QUEUE DONE -- see each script's prereg for the verdict rules."
