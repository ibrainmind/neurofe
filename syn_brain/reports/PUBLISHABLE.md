# Publishable results tracker

Running list of results that could become papers, per William's standing instruction
(2026-12-15): publishing is NOT the priority — biomarkers for PD/AD early detection and
digital-twin circuit modelling are — but keep track of what could be published along the way.
One line of status each; details live in DECISIONS.md and the linked artifacts.

| # | candidate paper | status | evidence | missing |
|---|----------------|--------|----------|---------|
| P1 | **Cortical coupling is not diffusive** (36 subj, 323 sessions, sign-contradiction + resection-inversion consequence) | science complete, unwritten | DECISIONS 2026-12-13; `scripts/ccep_replicate.py`; `resection_v2.py` | robustness checks, writing. The only perishable item (data is open, anyone can scoop). |
| P2 | **What stimulation-evoked fitting can reliably measure** (cohort reliability study A) | **results in 2026-12-15**: a reliable (+0.73) & run-stable (11%); k fails; gate validated; init grid ≈ the measurement | `paper/cohort_reliability/report.pdf`; DECISIONS 2026-12-15 | writing; scalp split-half follow-up |
| P7 | **The modality wall**: depth- and scalp-fitted parameters of the same stimulation events share nothing (ρ≈0, 262 dual-gated session pairs) — the measured case for leadfield/multichannel fitting in TMS-EEG | result in hand 2026-12-15 (part of study A, O4) | same as P2 | scalp split-half control; a multichannel-fit counterpart would make it a full paper |
| P3 | **Pitfalls of differentiable neural-mass fitting** (sample-and-hold bug, mu-ripple ≠ interpolation (2026-12-15), CRB-vs-backprop gaps, gate-before-report, pseudo-replication) | catalogue accumulating | DECISIONS.md entries incl. 2026-12-15 optfix_mu_interp FAIL | framing + writing |
| P4 | **Attainability-aware stimulation protocol design** (design tool) | formulated | `paper/design_tool/report.pdf` | phase-1 experiments (adversarial validation, attainability forecasting) |
| P5 | **State-dependent CCEP gain** as a usable phenomenon (timing/closed-loop) | finding in hand | state-dependence results (part of P1 evidence) | novelty check vs phase-dependent TMS literature; framing |
| P6 | **Coupling characterisation** (crossover with fix stack, all cells): laplacian = search vehicle (4 ids, 2.2%), momi = physical form; a,k identified in ALL cells; misspecification severe both ways | **complete 2026-12-15**; verdict KEEP LAPLACIAN for sys-ID | DECISIONS 2026-12-15; `cross_fix_*.npz` | hybrid arm (tonight); writing |
| P8 | **The cortico-hippocampal edge is non-diffusive and loud** (72% reachability, amplitude ratio 0.96, rho +0.075 p=5e-4, 20 subjects) — first direct characterisation of the cortico-subcortical edge in this dataset | result in hand 2026-12-15 | `scripts/hippocampal_edge.py`; DECISIONS 2026-12-15 | S1–S3 of the subcortex path would complete the story |
| P9 | **Edge/headband axis** (long-run goal, 2026-12-15): channels-needed curves (CRB and refits at K=8/16 from the 185-ch data) + the shape-grid template readout (study A O2: 93% of a's reliability, trivially edge-computable) | axis opened | study A O2; MW machinery | channel-subsampling experiments once MW attempt 2 verdict is in |
