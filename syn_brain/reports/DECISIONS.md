# Decision log (append-only)

Format: date — decision — one-line reasoning. Only decisions that could plausibly have gone
another way and changed a conclusion; not routine implementation choices.

## 2026-11-22 — Adopting CLAUDE.md process without restarting at Phase 0

`syn_brain/CLAUDE.md`, `docs/prompt.md` and `docs/overview.md` (provided by William) define a
phase-gated process (Phase 0-5, `study/phaseN_*.md` specs, `reports/DECISIONS.md`). Those
phase specs don't exist yet, and writing them now would mean re-deriving pass criteria for
work already done. **Decision:** treat the existing single-node virtual-TMS study
(`docs/single_node_study_plan.txt`, which already fixes its own pass criteria in section 6
before running) as the live spec in force, and apply the new process's reporting style
(one-page verdicts, PDF output, decision log, adversarial self-review) to it going forward,
rather than re-deriving a Phase 0-5 structure retroactively. `study/00_overview.md` is kept
as the stated long-term goal; phase spec files are not authored unless/until a true restart
is wanted.

## 2026-11-22 — Firing-state follow-up (E9/E10) scope

Tested only tonic drive p=120 (threshold crossing) and p=150 (settled active branch), SP1000
and DOSE protocols, 10 starts, noise-free (E9) and 0.42 uV noise (E10) — not the full Part A
input-family sweep (A1-A6) in the study plan. Reasoning: this directly answers the question
asked ("push the node into the firing state and check recovery") at low compute; the other
input families are a separate, larger follow-up.

## 2026-11-22 — settle_ms default raised from 300 to 1500 in core/node.py

Diagnostic (this session): the pre-stimulus baseline at tonic drive p=115-200 is still
drifting by up to 0.5 uV at the old default `settle_ms=300` (bigger than the 0.42 uV sensor
noise floor), settling to <0.005 uV by `settle_ms=1500` at every p from 0-240 checked.
Affects every experiment that uses tonic drive (E7, E9, E10); does not affect p=0 experiments
(already converged by 300 ms there). **Decision:** change the default in `simulate`/
`simulate_rows` rather than add a per-call override, so every current and future caller gets
the fix without having to remember to ask for it. Cost: ~2.7x more compute per iteration for
any tonic-driven fit. Re-ran E9/E10 with the fix (old settle=300 results kept in
`/tmp/.../scratchpad/train_E9-E10_settle300_OLD.npz` for the before/after comparison in the
report, not committed). E7 was not re-run this session (p=110 residual was already small,
~0.003 uV, at the old default) — flagged in the report as a residual gap, not re-tested, to
keep this session's compute bounded.

**Outcome (2026-11-22, same day):** the fix did NOT improve recovery — c1·c2/c3·c4 median
error got worse at both p=120 and p=150 after correcting settle_ms, while the EEG fit itself
stayed equally good (loss ~3-6e-3 either way). This rules settle time out as the cause of the
p=120-vs-p=150 recovery gap; it is kept anyway as a genuine correctness fix. Full report:
`reports/bifurcation_followup.pdf`. Leading remaining hypothesis: the student crosses its own
quiet/active branch during cold ±50% random-start search, which settle time cannot fix.
Decision: proceed to the continuation experiment (warm-start from p=150, step down to p=120)
rather than re-ask William before testing this — matches the standing rule to make a
reasonable call on an unspecified design choice and log it, not stop and ask.

**Continuation experiment outcome (2026-11-22, same day):** warm-starting from the converged
p=150 solution and stepping down through p=140/130 to p=120 does NOT reliably fix recovery —
it changes the failure mode rather than removing it. Per-start spread (not just the median)
shows p=120-via-continuation is sharply bimodal: c3·c4 median got worse (52%->222%, nearly
all starts land near 200%+); c1·c2 median improved (81%->17%, passing the 20% gate) but only
because a minority of starts land in an excellent basin while most do not, plus 3 catastrophic
outliers (300-600%). p=150 cold-start Adam has no such catastrophic outliers in the same
10-start sample. **Closing this investigation with a final recommendation**: use p>=150 (plain
cold-start Adam) as the default operating point for Part A; p~115-140 is treated as a
multi-modal-posterior region, pointing at study-plan Part C methods built for that (C6
simulation-based inference, C7 HMC/NUTS) rather than further Adam/optimizer engineering. Not
pursued further this session, to respect the compute-budget standing rule and because the
practical question (what operating point to use) is already answered. Full writeup:
`reports/bifurcation_followup.pdf`.

## 2026-11-22 — Closing the single-node study with an explicit identifiability+generalization verdict before any network-phase work

William flagged (correctly) that the firing-state investigation never answered the parent
study's actual questions: are parameters identified, and do fits generalize? Added two more
experiments (E11: temporal hold-out at p=150, mirrors E8; E12: 4 perturbed teachers at p=150,
mirrors E6) plus a free re-analysis of existing E9 fits for cross-amplitude generalization.
Combined with the original rest-state study (E1-E8), wrote a single final verdict:
`reports/single_node_conclusions.pdf`. Headline: k and a are identifiable everywhere;
c3·c4 is identifiable only at p>=150 and only inconsistently (7-28% across 4 perturbed
teachers, one teacher's c1·c2 fails at 91-95%); generalization (temporal hold-out, held-out
amplitude) fails at BOTH operating points, worse in absolute terms at p=150 than at rest for
the late window. **Decision: do not proceed to network-scale work (Phase 2) for the loop-gain
parameters.** Recommend testing an uncertainty-aware method (Part C) on this same single-node
problem first -- it is the cheap place to find out whether any method can honestly report
"not identified" instead of a confident wrong point estimate. Network-level background-drive
work (fixing the missing late-TEP-activity finding) is a separate, parallel, lower-priority
track that improves teacher realism, not identifiability -- flagged explicitly so the two
aren't conflated in future planning.

## 2026-11-22 — Mechanism behind the c1·c2/c3·c4 recovery failure (William asked "why", not just "that it fails")

Investigated directly rather than leaving it at "sloppy/multi-modal". Found three distinct,
compounding causes:

1. **Protocol design flaw (fixable):** a single fixed p=150 does not put every teacher in the
   same dynamical regime. Direct state-space check (6s settle + 1s stability window, bypassing
   `simulate()`'s baseline correction which masked this earlier): nominal/T0/T1 land in a clean,
   non-oscillating active state at p=150 (spread <0.001 mV over 1s); T2 and T3 sustain large
   oscillations there (spread 1.5-7.6 mV) -- a direct violation of the study plan's own risk
   criterion ("no sustained oscillation"), undetected until now because the per-teacher E12 run
   didn't check it. T3 has a stable active window at p=240 instead (spread 0.003 mV) -- fixable
   by per-teacher calibration.
2. **A structural dynamical limit for some parameter draws (not fixable by choice of p):** T2
   has NO tonic drive level that is both "engaged" (sigmoid slope > 0.6) and non-oscillating --
   scanning p=70-95 in small steps shows the quiet state (slope 0.14-0.21) jumps straight into a
   ~4-5 mV sustained oscillation (slope 0.68) with no intervening stable active window. For this
   draw, the model cannot be brought to a state where the loop is both engaged and measurable
   without inducing abnormal rhythmic activity -- a genuine property of that parameter set, not
   a fitting failure. Plausibly relevant to real E/I-balance biology: parameter shifts that
   reduce inhibition are exactly the kind that could abolish a quiet engaged state this way.
3. **Genuine nonlinear cross-coupling between the loops (not fixable by operating point alone):**
   Fisher eigenvectors at p=150 (nominal) show the two softest directions (10,000x and 500x
   below the stiffest) are dominated by a mixed (c1, c2, c4) combination, not a clean c1·c2
   pair -- c3 loads only weakly on them. The excitatory and inhibitory loops share the pyramidal
   population and become cross-coupled once genuinely nonlinear (sigmoid-engaged), which the
   linear small-signal theory (section 2 of the study plan) does not capture. This likely
   explains why c3·c4 cleans up with a good operating point but c1·c2 does not, even for
   dynamically well-behaved teachers (T0 at p=150, dynamically stable, still gets c1·c2=53%).

Decision: not rerunning full E9-style training with per-teacher calibrated p this session (T3
only; T2 should be flagged as excluded/pathological, not "fixed") -- the stability-screening
result is already conclusive and cheap to obtain; a full backprop confirmation is the natural
next step if this becomes a priority, but the mechanism is established either way. Recommended
next experiment instead: richer stimuli (paired-pulse, train, E+I injection) AT the firing
state, to test whether they resolve the (c1,c2,c4) entanglement the way they tightened bounds
at rest in the original study.

## 2026-11-22 — E/I-balance bifurcation map (major effort, per William/Zheng's request)

Built a full phase diagram: tonic drive p (0-280) x an E/I-balance multiplier m (c1,c2 *=
sqrt(m), c3,c4 /= sqrt(m); m=1 nominal). Vectorized batch simulation made the whole 15x19 grid
cheap (~20s per classification pass), so this was done properly rather than at a few spot
points. Full report: `reports/ei_balance_bifurcation_map.pdf`.

Key findings:
- Clean, monotonic quiet-to-active boundary that bends with E/I balance (E-dominant needs less
  drive to engage) -- model behaves sensibly.
- First-pass regime classification (settle 6s + one 1s window) WRONGLY flagged part of the
  quiet-to-active transition as a limit cycle. Caught by comparing two time-separated windows:
  a genuine limit cycle plateaus; what was flagged was a slowly-damping spiral (critical
  slowing down, again) that fully settles by ~10-15s. Corrected before trusting the diagram.
  Also found: a sustained-oscillation island only exists in ONE place (balanced-to-slightly-
  I-leaning, m 0.5-1.5, high drive p>210ish) -- the earlier T2/T3 oscillation (full independent
  parameter draws, not this clean m-axis) is NOT reproduced by this 2D slice, meaning other
  parameter directions reach instability that this axis doesn't show.
- Hysteresis test (does reducing drive escape a confirmed, plateaued limit cycle): tested on
  the nominal/balanced case and on the independently-fragile T2 teacher. Neither showed
  hysteresis -- ramping drive down exits the oscillation and lands on exactly the same quiet
  state a cold start reaches at that drive level (matched to ~3 decimal places). No bistability
  via drive alone found, for the two cases tested (explicitly flagged as not exhaustive).
- CRB by region: SP1000 alone is catastrophic for E-dominant ("too much E") states (median
  >2500% on both loop gains) -- a single pulse is nearly uninformative there. RICH (paired-
  pulse + train + E/I injection) restores good bounds everywhere (median 10-19%).
- Backprop confirmation (10 starts, 3 representative points, not just CRB): RICH genuinely
  helps (beats SP1000 in 5/6 comparisons). c3·c4 passes the 20% gate with RICH at balanced and
  I-dominant points; misses narrowly at E-dominant (20.5%). **c1·c2 remains hard everywhere even
  with RICH, worst in the E-dominant state (39.8%)** -- the one persistent, now well-
  characterized limit, consistent with the (c1,c2,c4) Fisher entanglement found earlier.

Decision: this is now a solid enough answer to report back rather than keep iterating further
this session -- the remaining open item (c1·c2 in E-dominant states) is specific and actionable
(more stimulus diversity, or an uncertainty-aware method) rather than vague. Standalone
analysis scripts, not yet folded into single_node_tms.py/build_jobs() as permanent experiments
-- worth doing if this becomes a recurring part of the study rather than a one-off investigation.

## 2026-11-22 — Validated (not assumed) that parameter accuracy predicts generalization

William asked for direct empirical validation of "if the student learned the teacher's
parameters, it should generalize" rather than taking it as a logical given (it is only exactly
true for perfect recovery; with partial recovery and known sloppy/gauge directions it's an
empirical question). Correlated per-model parameter-recovery error against per-model
generalization error, reusing already-saved E9/E11/E12 fits -- no new training needed.
Added as section 4 of `reports/single_node_conclusions.pdf`.

Result: clean confirmation, with the right structure. Error in the theoretically-identifiable
quantities (a rho=0.78, c3·c4 rho=0.71, c4 rho=0.57, b rho=0.65, k rho=0.47, c2/c1·c2 rho=0.51,
all p<0.03) correlates significantly with both temporal-hold-out and held-out-amplitude
generalization error. Error in individual c1 does NOT (rho=-0.14, p=0.55) -- exactly as the
linear theory predicts (c1 only enters the EEG as the product c1·c2, so its individual error
should be noise, not signal, with respect to prediction). This independently corroborates the
structural identifiability analysis using real generalization behavior, not just Fisher theory.
Practical takeaway folded into the report: screen fitted models by error in identifiable
combinations (b, c1·c2, c3·c4) and stiff parameters (a, k), not by raw overall parameter error.

## 2026-11-23 — Tested three practical fixes for unreliable c1·c2/c3·c4 recovery (ensemble, hard bounds, loss-as-selector)

William asked for a concrete fix rather than just a diagnosis, and specifically to try bounding
individual c1-c4. Tested directly at the hardest case (E-dominant, m=1.87, p=105), 20 restarts
each condition. Added as section 5 of `reports/single_node_conclusions.pdf`.

**Hard box constraints on c1-c4 (clamped to 0.5-2.0x population-nominal) do NOT help -- they
roughly DOUBLE the median error** (E-dominant c1·c2: 26.2%->63.6%; c3·c4: 12.4%->27.3%), even
though the true values sit comfortably inside the bounds. Likely mechanism: a hard clamp has
zero gradient the instant a parameter hits the wall, which can trap the optimizer against the
wall in a landscape already known to be rugged, rather than helping it find the true answer.
**Decision: don't pursue hard bounds further; a soft/differentiable penalty would avoid this
failure mode but was not tested this session** (flagged as the correct follow-up if priors are
wanted).

**A bigger ensemble (20 vs 10 starts) + picking the lowest-training-loss restart IS a valid,
cheap practical fix -- but only together with the RICH stimulus protocol.** Checked directly
whether "best loss" predicts "best parameters" across 20 restarts, comparing SP1000-only vs
RICH: with SP1000 alone, final loss does NOT predict c1·c2 accuracy at all (Spearman rho=+0.09,
p=0.70) -- the single best-FITTING model in the whole ensemble had 64% c1·c2 error, among the
WORST of the 20, despite a training loss orders of magnitude lower than every other start. With
RICH, loss strongly predicts accuracy (rho=+0.83, p<0.001) and the best-loss start is genuinely
the most accurate (3.1%/0.8% error). **Mechanism: richer stimulation doesn't just tighten the
Cramer-Rao bound, it makes the loss surface itself discriminating, so "which fit looks best" is
only a trustworthy question with the right stimulus.** This directly explains the earlier
settle-time finding ("both runs converge to comparably good loss despite very different
parameters") -- that was always an SP1000-only comparison.

**Decision: validated practical recipe going forward is RICH protocol + >=20 restarts + select
by lowest loss, NOT hard parameter bounds.** This is a cheap point-estimate fix, not a
substitute for a real posterior method (no calibrated uncertainty), but it is now a tested,
concrete answer rather than a hopeful assumption. Caveat: tested at one point with one seed;
the qualitative SP1000-vs-RICH contrast is large and mechanistically well-explained, but exact
correlation values would shift elsewhere.

## 2026-11-22 — Equation-level bifurcation analysis of the E/I map (for the JR parameter explainer)

While updating `reports/jr_parameters_explainer.pdf` with the E/I-balance results, computed the
fixed points and their linear stability (eigenvalues) directly from the node equations over the
same (p, m) plane (`scripts/jr_parameters_explainer.py`: `equilibria`, `fig_stability_map`), and
checked the key claims by direct simulation. Agrees with `ei_balance_bifurcation_map.pdf` on the
main structure (boundary bends with m; real oscillation band at m ~0.55-0.95, p >~ 160). Two
findings that qualify that report:

1. **Hysteresis exists at the quiet/active transition.** For m = 1 the quiet and active states
   coexist for p in [36.5, 114.6) (fold). Direct test: settle active at p = 150, step drive down
   -> stays active at p = 110/80/50 (E-I 5.98/5.70/5.33 mV) while cold starts are quiet
   (2.09/0.79/-0.23 mV); drops to quiet between p = 50 and 40. E-dominant columns are bistable
   already at p = 0. The earlier "no hysteresis" result concerned leaving the limit cycle, and
   its ramp did not compare against a cold start inside this window -- both findings stand.
   Cold-start-only maps label this band "quiet".
2. **The m = 1, high-drive "limit cycle" is produced by neurofe's Euler step, not the model.** The
   active state at m = 1 stays stable in the equations up to p ~ 280 but is very weakly damped
   (Re ~ -0.1 /s at p = 270); explicit Euler at dt = 0.1 ms adds ~ +w^2 dt/2 ~ +0.24 /s at 11 Hz.
   Simulated 30 s from a cold start: dt = 0.1 ms -> sustained 1.19 mV at p = 270; dt = 0.01 ms ->
   decays to 0.11 mV. The m = 0.8 limit cycle is identical at both steps (6.9 vs 6.8 mV) -- real.
   Implication for the inverse-crime rule (teacher at finer dt than student): near a Hopf
   boundary, teacher and student can disagree about whether the column oscillates at all.

Also: excitatory-interneuron sigmoid slope is 0.000 at the E-dominant test point (m = 1.87,
p = 105) vs 0.106 balanced and 0.300 I-dominant -- the excitatory loop is saturated, which
explains why c1*c2 is unidentifiable there regardless of stimulus. No thresholds changed; no new
fits run.

## 2026-11-24 — Corrected ei_balance_bifurcation_map.pdf to match the equation-level analysis above

Re-derived the whole phase diagram using `jr_parameters_explainer.equilibria()` (exact fixed
points + eigenvalues, immune to integration-step error) in place of the original Euler-simulation
classification, on the same (p, m) grid. Rebuilt Figure 1 and rewrote the Verdicts and section 3
("Is the limit cycle a trap?") to match.

Confirmed on the full 285-point grid: of the 20 points the old method called "limit cycle", 17
are genuinely confirmed (no stable fixed point exists at all) and only 2 (both at m~1, p=255-270
-- exactly the point used for the original hysteresis test) are the Euler-step artifact. The
bigger correction is a 27-point **bistable (fold) region** the simulation-only method could never
see (a cold start always lands on the quiet branch even where a stable active branch also
coexists) -- this was previously silently folded into "quiet". The corrected "active, stable"
region is larger (134 vs ~80 points), especially for E-dominant m (45->99 points), which makes
the single-pulse-vs-RICH identifiability gap even more extreme than first reported (E-dominant
SP1000 CRB median now ~265,000% / ~29,700%, not ~2,800% / ~3,300% -- the earlier number
under-sampled the true active region).

The three backprop-validation points (balanced p=150, E-dominant p=105, I-dominant p=240) were
individually re-checked with `equilibria()` and are all genuinely stable, undamped active
states -- no correction needed to Table 1 or to the recommendation in
`single_node_conclusions.pdf` section 6 (Laplace calibration, also run at p=150).

**Withdrawn finding:** section 3's original "no hysteresis" result (ramping down from m=1,
p=270) tested a point now known to be numerically stable in the true equations -- there was no
real limit cycle there to escape from. **Replacement finding (real, confirmed):** genuine
hysteresis exists at the quiet/active fold itself (p in [36.5, 114.6) for the balanced case,
bistable from p=0 for E-dominant columns) -- a different mechanism than the one originally
tested, and not previously known to this study.

Not pursued further this session: extending `equilibria()` to arbitrary (not just m-axis)
parameter draws, so the T2/T3-style independently-perturbed teachers (whose oscillation was only
checked by long simulation, not analytically) can be placed on the same exact map.

## 2026-11-24 — Built and validated a Laplace posterior across 24 random teachers (closes the posterior-method gap)

Used Workflow (William opted in) to run 4 parallel batches of 6 teachers each (24 total,
independently-drawn, +-30% perturbation of all 7 fitted parameters, screened for a stable
non-oscillating active state at p=150), each fit with the validated recipe (RICH, 15 restarts,
lowest-loss selected), then a Laplace approximation (Fisher/CRB covariance at the MAP point)
for a 90% credible interval on log(c1*c2) and log(c3*c4). Added as section 6 of
`reports/single_node_conclusions.pdf`.

**Methodological correction applied here and recommended going forward:** every earlier
experiment in this study drew random restarts within +-50% of each teacher's OWN TRUE value --
convenient, but real data never gives you that. This run starts every restart from the
POPULATION-NOMINAL value instead (same reference regardless of the teacher's actual deviation),
which is the honest version of not knowing a patient's true state in advance. Mathematically,
`log(theta/nominal)` vs `log(theta/truth)` are the same optimization problem (differ only by a
constant shift in log-space) -- the choice only matters for where random starts are drawn, not
for what the optimizer finds once underway.

**Result: point estimates are accurate (median |error| 7.5% c1*c2, 4.0% c3*c4 -- both comfortably
under the 20% target) and credible intervals are well-calibrated (96% empirical coverage vs a
90% target, n=24).** This is BETTER than earlier single-point checks because this sample is
dynamically well-behaved teachers at a safe operating point, not a deliberately hard stress
test (E-dominant, oscillation-adjacent) -- not a contradiction of earlier findings, a different
(easier, more representative-of-typical-subjects) part of parameter space.

**But found a real, small, systematic bias**: 18/24 teachers (75%) have their MAP point estimate
BELOW the true value, for both combinations (Wilcoxon p=0.01-0.02, not noise). Likely cause:
"winner's curse" -- picking the lowest-loss result out of 15 restarts selects for whichever
random perturbation happens to reduce loss, not just for accuracy, a well-known bias wherever
an estimate is chosen as the best of many. Coverage is still good (intervals are wide enough to
absorb the bias), but the point estimate itself is not unbiased. Not fixed this session --
flagged as the next concrete check (does bias grow with ensemble size, as the hypothesis
predicts; does a holdout-based selection rule remove it).

Decision: this closes the "build a real posterior, check calibration" recommendation from the
previous entry. Recommended next steps (not yet done): characterize/correct the winner's-curse
bias; extend calibration to harder operating points (E-dominant, oscillation-adjacent) before
trusting this for Part B disease-marker work, since disease mechanisms will plausibly push some
patients toward exactly those harder states.

## 2026-11-24 — Network study plan written; Part N0/N1 (coupling fix + Fisher sweep) executed

Wrote `docs/network_study_plan.txt` (format matches `single_node_study_plan.txt`), after reading
`core/fitting.py`, `scripts/identifiability.py`, `scripts/recover_clean.py` directly and finding a
parallel effort had already built most of the harness this plan originally proposed building from
scratch — revised the plan's inventory (section 2) to reflect that before writing the rest of it.

**N0.1/N0.2 (coupling fix + tiny-scale sanity check): done.** Added `coupling_mode` to
`core/diffsim.py` (`"laplacian"` default, unchanged; new `"non_diffusive"`: neighbours send a
firing rate `S(E_j)`, always >=0, so mean drive grows with g and in-degree, instead of the
zero-mean Laplacian). 3-node scan confirms it works as intended (g=0 -> -1.861 mV rest baseline;
g=200 -> +5.978 to +5.996 mV, at/above v0). 10-node scan at nominal g=1000.01: fully engaged
(6.023 mV), zero oscillation amplitude at every tested g (180-400) over 9 s — no bistability/
oscillation risk introduced by the fix itself, for this teacher.

**N0.3 (thread coupling_mode through identifiability.py/recover_clean.py): done, and caught a real
bug before it became a false network-level finding.** Nominal g=1000.01 is calibrated for the
self-cancelling Laplacian; under `non_diffusive` coupling at that same g, `g*coupling` reaches
2000-5000 per node (confirmed by direct computation, not inferred), which saturates
`core/diffsim.py`'s `U_BOUND=500` safety clip (`tanh(rE/U_BOUND)*U_BOUND`) and kills gradients.
**Decision: added `--g-override` to both scripts rather than silently using each teacher's own
drawn g**, and swept it (300/200/150/120/100/70/50) to characterize the actual operating range —
exactly the kind of harness bug this plan's own risk list (section 8) said N0.3 existed to catch.
The ensemble wrapper (>=15-20 restarts, nominal-centered) from N0.3's task list is **not yet
built** — flagged as the next thing to add if the N2 single-start pilot below looks promising.

**N1 (Fisher/CRB sweep, 10 nodes, tier S1): done, gate passed comfortably.** Full CRB table (8
sites x 3 amplitudes protocol) is in `docs/network_study_plan.txt` section 4. Three findings:

1. non_diffusive at the teacher's own nominal g (1000.01) is catastrophic (g/c1/c2/mu blow out to
   35-1400%) — this is the U_BOUND bug above, not a property of the coupling idea.
2. Once g is in a non-saturating range, non_diffusive has a clean interior sweet spot at
   g~=100-120: every parameter under ~2% (mu=0.93%, the long-standing Phase-1 blind spot, and g
   itself=0.68%, both excellent). Degrades in opposite directions either side (g>=150:
   re-saturating; g<=70: under-engaged, c3/c4 hit hardest).
3. **Unexpected, and the finding that most changes this plan's framing:** the existing Laplacian
   (rest, zero mean drive — what Phase 1 actually used) is ALREADY excellent at network scale for
   every parameter (worst case c4=2.7%, including mu=0.003% and g=0.0033%) — unlike the
   single-node study, where rest-state c1-c4 bounds were 56-250% with one pulse. Likely cause:
   pooling 24 largely-independent site x amplitude conditions constrains shared GLOBAL parameters
   even without any single node individually engaged. **This does not mean Phase 1 should have
   succeeded at rest — it demonstrably failed, with this same Laplacian coupling, using neurofe's
   real JansenRit.fit.** The CRB-says-rest-is-fine vs Phase-1-backprop-got-stuck gap is now the
   single most important open question, and is exactly why N2 (below) runs both coupling modes
   side by side rather than assuming the coupling fix is the fix that matters. Candidate
   non-coupling explanations the single-node study independently showed matter and that N0.3's
   harness fixes regardless of coupling mode: raw (non-log) parameterisation, integer delays,
   single-pulse/single-site stimulus, single point estimate with no restarts.

**N2 pilot (backprop recovery, single start, both coupling modes) launched this session, same
teacher/sites/amplitudes as N1** — direct background processes (`nohup`), not `Workflow`, after
this session's earlier experience of `Workflow` agents' turns ending before a detached background
job actually finished.

**N2 pilot result (one teacher, single nominal-centered start, 300 iterations, full 8-site x
3-amplitude design used for training — this is a single-teacher pilot, NOT yet the >=8-teacher
N2 gate in section 5):**

  Laplacian (rest coupling): loss drops cleanly from 0.11 to 5.5e-6. Recovery at iter 299: a
  +0.1%, b -0.2%, g +0.6%, c3 +2.2%, c4 -3.7%, mu -0.2%, k -0.0% — all excellent, including g
  and mu. c1*c2 = -16.5% error, c3*c4 = -1.6% error (both under the 20% single-node target,
  individual c1/c2 are off by design — only their product is identifiable). Train rel. RMSE
  0.0036 (from a start of 0.383).

  Non_diffusive, g=100 (the CRB "sweet spot" from N1): loss plateaus at ~7.5e-3 by iteration 60
  and never moves again — training rel. RMSE only reaches 0.128 (vs Laplacian's 0.0036, ~35x
  worse). Recovery at iter 299: g +114%, c1 +141%, c2 +168%, c3 -44.6%, c4 +84.4%, mu -33%.
  c1*c2 = +547% error (catastrophic); c3*c4 happens to land at +2.1% (close, likely because the
  fit drifted along the known c3/c4 degenerate direction rather than actually constraining it).

**This directly confirms the CRB-vs-backprop gap N1 flagged, and resolves the open question in
the opposite direction from what motivated this coupling fix in the first place:**

- The Laplacian (rest) coupling — Phase 1's own, unchanged coupling — recovers essentially
  everything from a SINGLE nominal-centered start, no ensemble needed, once the other N0.3
  harness fixes are in place (log-scaled parameters, fractional delays, the rich 8-site x
  3-amplitude design). This strongly suggests Phase 1's actual failure was never about missing
  mean drive — it was the four OTHER things the single-node study already found matter (raw
  parameterisation, integer delays, single-pulse/single-site stimulus, no restarts/ensemble),
  all of which this pilot already fixes and none of which touch the coupling term.
- Non_diffusive coupling, even at its CRB-favoured operating point, gets stuck in a bad basin
  from a single start and does not recover — a textbook Fisher-good-but-landscape-bad failure,
  the same pattern single-node E9-E12 diagnosed for c1*c2 at a bad operating point, now appearing
  for the coupling term itself. The missing N0.3 ensemble/restart wrapper is the natural next
  check (does one of >=15 nominal-centered restarts escape this basin) before concluding
  non_diffusive coupling is unusable, not just unlucky here.

**Decision: do not adopt the non-diffusive coupling fix as a prerequisite for the network study.**
The existing Laplacian coupling, combined with the harness fixes already built this session
(log-scale params, fractional delays via `core/diffsim.py`, rich multi-site/multi-amplitude
design), already clears a single-teacher pilot version of the N2 bar. Proceed to the real N2 gate
(>=8 independent teachers, Laplacian coupling, still a single start per teacher as a first pass)
before adding an ensemble wrapper or revisiting non_diffusive coupling — both are now
lower-priority than this result initially suggested.

## 2026-11-24 — Ran the real 8-teacher N2 gate with a held-out split; FAILS in substance despite a technical pass

Trained on 4 of 8 sites x ONE amplitude (1000) — chosen to leave a genuine held-out set (those 4
sites at 500/2000, plus the other 4 sites at all 3 amplitudes) — 8 independently-drawn teachers
(seed 0-7), Laplacian coupling, single nominal-centered start each, 300 iterations, same as the
single-teacher pilot otherwise. Full numbers and root-cause analysis in
`docs/network_study_plan.txt` Part N2's "8-TEACHER N2 GATE RESULT" block.

**By the letter of the pre-registered pass criteria (median |error| <20% for k, a, c3*c4; mu shows
positive progress): technically PASSES** (a=0.8%, k=1.2%, c3*c4=7.6%, mu progress positive for all
8). **Flagging this as misleading rather than reporting a clean pass** (standing adversarial-
self-review rule): only 2 of 8 teachers (seed 0, seed 5) actually converged to a good EEG fit at
all — the other 6 plateaued at a loss 10,000-100,000x worse, with `g` off by 23-111% and `c1*c2`
off by 55-470%, and held-out RMSE tracked training RMSE closely (median 0.184 vs 0.180) — so this
is NOT a generalisation gap, it is most teachers simply failing to fit the training data.
**Verdict: FAIL in substance.**

**Root cause, diagnosed not just observed:** the held-out split I chose cut training richness from
24 conditions (the successful pilot's 8 sites x 3 amplitudes) down to 4 (4 sites x 1 amplitude) —
a much bigger cut than intended, made in service of creating a held-out set. This reproduces the
single-node study's own earlier finding almost exactly (`single_node_conclusions.pdf` section 5):
with a low-diversity stimulus, loss does not predict accuracy and the optimizer gets stuck in bad
basins; a RICH multi-amplitude design was what fixed it there. The one teacher that converged
perfectly here (seed 0) is the SAME teacher the single-teacher pilot used (seed 0), where it also
converged perfectly with the FULL 24-condition design — consistent with "this teacher has an
easy-to-find basin even with little data; most do not."

**Decision: redo the held-out split rather than reach for the ensemble/restart wrapper next.** The
wrapper fixes "stuck in a bad basin"; this result looks more like "not enough information to find
any basin" for most teachers, which an ensemble restart cannot generally fix (restarting 15-20
times from the same impoverished data just finds many different bad basins). New design: train on
4 of 8 sites x ALL 3 amplitudes (12 conditions, same per-site richness that worked in the pilot,
now on half the sites), hold out the other 4 sites entirely — isolates "does training on half the
anatomy generalise to the rest" from "is 1 amplitude enough signal to fit at all" (demonstrated
here that it is not, for 6/8 teachers), which this first attempt accidentally conflated.

## 2026-11-24 — Reran the N2 gate with 3x training richness: aggregate pass/fail unchanged, but found the real governing factor (per-teacher stimulus gain, not protocol richness)

Same 8 teachers, same coupling/start/iteration count, training richness tripled (4 sites x 1
amplitude -> 4 sites x all 3 amplitudes, other 4 sites held out entirely). Full numbers in
`docs/network_study_plan.txt` Part N2's "RERUN RESULT" block.

**Result: essentially no change in the aggregate picture.** Median |rel_error| barely moved
(g 33.3%->30.3%, c1*c2 60.0%->56.5%, c3*c4 7.6%->6.0%, a/k/mu still <5%) despite 3x the training
data. Per-teacher final loss improved for 4/8 teachers, got WORSE for 1/8 (t6), and the two
clearly-good teachers (t0, t5) and two clearly-bad ones (t1, t3) stayed exactly as good/bad as
before. **Conclusion: training richness (how many sites/amplitudes) is not the dominant factor —
something about specific teachers is.**

**Found the real factor by checking what the three consistently-bad teachers (t1, t3, t6) have in
common across BOTH designs: their drawn stimulus gain `k` is 45-50% below nominal** (log-offset
-0.66, -0.57, -0.56 — the three most extreme negative k draws of all 8, by a wide margin; next
closest is -0.10). Spearman correlation of k's log-offset against log10(final training loss):
rho=-0.79 (p=0.02) in the first design, rho=-0.95 (p=0.0003) in the second — strong, and gets
STRONGER with more training data, ruling out "not enough data" as the explanation for the
correlation itself. The SIGN matters (weaker-than-nominal k correlates with failure), not just the
magnitude of the k deviation.

**Mechanism: this is the same structural problem the single-node study already diagnosed, showing
up through a different nuisance parameter.** The 2026-11-22 "Mechanism behind the c1.c2/c3.c4
recovery failure" entry found that a single fixed tonic drive `p` does not put every single-node
teacher in the same dynamical regime. Here, the network pilot's stimulus is pulsed (not tonic), so
the equivalent nuisance parameter is the teacher's own stimulus GAIN `k`: the same fixed pulse
amplitudes (500/1000/2000) produce a weaker effective drive for a low-k teacher, plausibly leaving
that teacher's network less engaged for this fixed protocol — structurally identical diagnosis,
different knob.

**Decision: do not reach for the ensemble/restart wrapper yet — that is the right fix for "stuck in
one of many basins," and this looks more like "wrong regime for this teacher's own gain," a
different failure mode requiring a different fix** (same distinction the single-node study made
between a protocol-design fix and a landscape/optimizer fix). Next experiment (not yet run):
calibrate stimulus amplitude per teacher (e.g. scale amps by nominal_k / teacher_k, or screen each
teacher for an engaged operating amplitude before fitting) rather than reusing one fixed amplitude
set for every random draw, mirroring the single-node per-teacher-p calibration recommendation from
2026-11-22.

## 2026-11-24 — Per-teacher amplitude calibration: partially confirms the k-mismatch diagnosis, finds a new asymmetry, and surfaces a probably-pathological teacher

Added `--amp-scale-by-k` to `scripts/recover_clean.py`: every stimulus amplitude is multiplied by
`NOMINAL_EFF["k"] / teacher["k"]`, so a below-nominal-gain teacher gets a stronger pulse and an
above-nominal-gain teacher gets a weaker one (symmetric compensation). Reran the same 8 teachers,
same design otherwise (4 of 8 sites x all 3 amplitudes, other 4 held out). Full numbers in
`docs/network_study_plan.txt` Part N2's "PER-TEACHER AMPLITUDE CALIBRATION RESULT" block.

**Aggregate improved — best of the three designs tried**: median train rel. RMSE 0.135 (vs 0.180,
0.195), held-out 0.103 (vs 0.184, 0.145), `c1*c2` median |error| 41.6% (vs 60.0%, 56.5%). But three
distinct, more specific findings sit underneath that aggregate improvement, not one clean story:

1. **The k-hypothesis is directly confirmed for the two most extreme cases.** t1 (k 66% below
   nominal, amplitude boosted 1.94x) and t3 (k 57% below nominal, boosted 1.77x) both went from
   clearly stuck (loss 0.071, 0.056) to clearly converged (0.0031, 0.0067) — a clean, large effect
   exactly where the diagnosis predicted it.
2. **Symmetric compensation has a real cost on the other side.** t5 (k 40% ABOVE nominal, amplitude
   REDUCED to 0.67x of baseline) regressed 4x (loss 0.0010->0.0041), and t7 (mildly below-nominal
   k, amplitude only slightly boosted) also regressed (0.0069->0.024) despite getting more, not
   less, amplitude — both losing information relative to the fixed-amplitude baseline. **The
   compensation should only ever increase amplitude, never decrease it below baseline** — reducing
   drive for an already-adequately-driven teacher throws away signal it was using, even though
   that teacher's own k "says" it needs less.
3. **t6 breaks the simple story and needs its own diagnosis.** It has almost the same below-nominal
   k as t3 (-0.56 vs -0.57) and got almost the same amplitude boost (1.75x vs 1.77x) — yet t3 was
   fixed and t6 was not. More strikingly, t6's loss got MONOTONICALLY WORSE across all three
   designs tried this session regardless of what changed (0.018 -> 0.031 -> 0.040), independent of
   both training richness and amplitude scale. This looks like the network-scale analogue of the
   single-node study's T2/T3 pathological teachers (2026-11-22 entry) — a draw with no good
   operating point for THIS stimulus family, not a calibration problem amplitude can fix.

**Decision: two follow-ups, neither run yet.** (a) Clamp `amp_scale` at a maximum of 1.0
(`max(1, nominal_k/teacher_k)`) so weak-k teachers still get boosted but strong-k teachers are
never driven below the fixed baseline — should recover t5/t7 without losing t1/t3's fix, if the
"reduction causes harm" diagnosis is right. (b) Run a direct stability/engagement check on teacher
6 specifically (the `equilibria()`-style two-window method from `ei_balance_bifurcation_map.pdf`,
not another protocol tweak) to test whether it has any good operating point at all, the same
diagnostic step that identified T2 as structurally unfixable in the single-node study rather than
a target for more stimulus engineering.

## 2026-11-25 — Teacher-6 diagnosis: not uniquely pathological, and the whole per-teacher-amplitude investigation turns out to be a CRB-good-but-backprop-bad problem

Ran both follow-ups from the previous entry. Full numbers in `docs/network_study_plan.txt` Part
N2's "TEACHER-6 DIAGNOSIS" block.

**Stability check (two-window, teachers 0/3/6, no stimulation and 12 site/amplitude pulse
conditions each) overturns the working hypothesis.** Teacher 0 decays cleanly everywhere. But
teachers 3 AND 6 both show slow/non-decaying residual dynamics — several conditions for BOTH
teachers have late-window amplitude >= 90% of early-window (some actually growing), and teacher
3's no-stimulus baseline residual (0.451 mV after 5s) is larger than teacher 6's (0.237 mV).
**This directly contradicts "teacher 6 is uniquely pathological, teacher 3 is not"** — by this
measure teacher 3, which the amplitude fix cleanly repaired, is the more dynamically sloppy of the
two.

**Fisher/CRB comparison (`identifiability.py --teacher 3` and `--teacher 6`, Laplacian coupling)
changes the diagnosis again, in a cleaner direction.** Teacher 3's CRB is excellent at every
protocol, including the sparsest single-site design (c1=0.63%, c2=0.003%, c4=9.9% — all comfortably
under 20% with ONE stimulation site, no amplitude boost needed for information reasons). Teacher
6's CRB is worse at sparse protocols (1 site: c1=24%, c2=15%, c4=18%) but still clears 20%
comfortably at the actual training design's richness (8 sites x 3 amplitudes: everything <3%).

**Reinterpreting the whole per-teacher-amplitude investigation in light of this:** teacher 3's CRB
was already excellent BEFORE any amplitude boost — so the amp-scale fix did not supply missing
information, it fixed an optimisation problem (a weak pulse gives Adam too small a gradient signal
to escape a bad start, even though the true answer was always locatable in principle). Teacher 6's
CRB, while weaker at sparse protocols, is still good enough at the training design actually used —
yet real backprop (even with its own amplitude boost applied) remains stuck far worse than CRB
predicts. **Both teacher 3 (originally) and teacher 6 (still) are CRB-good-but-backprop-bad cases —
the single most recurring failure mode in this entire study, at every scale tried so far — not
protocol/information problems solvable by per-teacher amplitude tuning.**

**Decision: stop treating per-teacher amplitude calibration as the primary fix; build and test the
N0.3 ensemble/restart wrapper next.** It is now motivated by both teacher 3's original failure
(before the amp fix) and teacher 6's persistent one, not a secondary nice-to-have — this directly
mirrors the single-node study's own validated recipe (RICH protocol + >=15-20 restarts +
lowest-loss selection, `single_node_conclusions.pdf` sections 5-6), which this network study has
built everything around except the restart wrapper itself. Keep the amp-scale clamp as a
complementary, low-cost fix (it did not hurt already-good teachers once clamped) — the two fixes
address different mechanisms and should be used together, not treated as alternatives.

## 2026-11-25 — Built and pilot-tested the ensemble/restart wrapper: confirmed as a real fix, not just a hypothesis

Added `scripts/recover_ensemble.py` — a lightweight aggregator, not a new simulation path: it
reads N independent `recover_clean.py` runs for the same teacher that differ only in
`--init-seed`, and selects the one with the lowest TRAINING loss (never held-out — that would be
selecting on data you would not have for real). This is exactly the recipe
`single_node_conclusions.pdf` sections 5-6 validated at the single-node level, ported to network
scale for the first time. Full numbers in `docs/network_study_plan.txt` Part N2's "ENSEMBLE/RESTART
WRAPPER" block.

**Pilot, compute-bounded per the standing rule** (full 8-teacher x >=15-restart x 300-iteration
would be many hours — flagged rather than just run): targeted only the 3 teachers still failing
after the amplitude clamp (t4, t6, t7), 2-3 random restarts each, 150 iterations.

**Teacher 6 (the single worst teacher of all 8, loss 0.0402): a different random start reaches loss
0.0017 — a 24x improvement**, and dramatically better than its own other two restarts (0.064,
0.085) — directly confirming this was a stuck-basin problem, not an information limit. `c3*c4` goes
from badly wrong to +6.9% (now passes the 20% bar); `c1*c2` improves to -23.4% (close). **Teacher 7:
best of 3 restarts reaches loss 0.0054 (was 0.0237, 4.4x better)** — clearly improved, not yet a
clean fit (`c3*c4`/`c1*c2` still miss the bar). **Teacher 4: only 2 restarts (smaller pilot), modest
~25% loss improvement but individual parameters moved in a DIFFERENT (not clearly better)
direction** — looks like a different point along the same (b, c1, c2, c4) sloppy-direction
trade-off this study already documented for the single node (2026-11-22 "Mechanism behind the
c1.c2/c3.c4 recovery failure" entry) rather than a clean fix; inconclusive with so few restarts.

**Verdict: the ensemble/restart wrapper is a validated, working fix, not a hypothesis anymore.** It
took the worst-performing teacher in the whole N2 gate from the bottom of the pack to a
near-passing fit using just 3 cheap, short restarts. This closes the loop opened by the
teacher-6/teacher-3 diagnosis entry above: CRB-good-but-backprop-bad was the right call, and
restarts — not more protocol engineering — is the right fix.

**Not yet done, flagged rather than auto-run (compute-budget rule):** a full 8-teacher N2 gate with
the ensemble wrapper as standard (proper ensemble size, ~8-10 restarts, full 300 iterations for a
polished number) is the natural next step to get the real N2 verdict, but is several hours of
wall-clock even at full 8-way parallelism (this 150-iteration, 2-3-restart pilot alone took ~40
minutes) — an explicit decision point, not an automatic continuation.

## 2026-11-26 — Full 8-teacher N2 gate, final verdict: PASS on the pre-registered criteria, with two caveats flagged rather than hidden

William asked to run it. 5-restart ensemble per teacher (reused single-start + 4 fresh random
restarts), full 300 iterations, same design as the prior attempts (Laplacian, amp-scale clamp, 4 of
8 sites x 3 amplitudes training, other 4 held out). ~5 hours wall-clock across 4 sequential
8-way-parallel batches. Full numbers in `docs/network_study_plan.txt` Part N2's "FULL N2 GATE,
FINAL VERDICT" block.

**Against the plan's own pre-registered criteria: PASS, by a comfortable margin, not a borderline
call.** Median |rel_error|: a=0.3%, k=0.7%, c3*c4=4.2% (all well under the 20% bar); mu progress
positive in all 8 teachers (median +1.01, essentially full recovery — the parameter that had zero
gradient in neurofe's real Phase 1 fit is now reliably recovered). c1*c2, not a named gate
criterion, also comes in at 12.0% — better than any single-node operating point tested in this
whole project.

**Two things the gate does not cover, flagged rather than left implicit:**
1. `g` fails badly (median |error| 27.1%, systematically under-estimated in 6/8 teachers by
   21-65%, "progress" scores ranging -4.85 to +23.88 — not noise around a right answer). It was
   never one of the three named gate parameters (the criteria were scoped to single-node-
   identifiable quantities before this session's g behavior was known), but "PASS" here certifies
   loop-gain and conduction-delay recovery, not network-coupling-strength recovery — that
   distinction must travel with the verdict, not get lost in a one-word summary.
2. No Laplace/credible-interval coverage check was run at network scale (the fuller N2 design also
   asked for this, mirroring `laplace_calibration.py`'s single-node validation). This result is
   point estimates only — accurate on average, but with no check on whether the model is over- or
   under-confident about that accuracy.

Decision: report this as PASS with both caveats attached, not as an unqualified pass — consistent
with the standing adversarial-self-review rule and with how every other milestone in this study has
been reported.

## 2026-11-26 — Holistic review after the N2 pass: diagnose g's bias before N3 scale-up or network-scale Laplace calibration, not either of those next

Reviewed the whole study (CLAUDE.md, both study plans, the full decision log, README, and what's
actually on disk in `results/`) to decide the next concrete step now that N2 has passed with the two
flagged caveats (g fails badly; no calibration check run). Did not run any new training — did two
free analyses of data already on disk, which changed the shape of the decision.

**Analysis 1 (zero new compute): the already-computed nominal-teacher Fisher/CRB data
(`results/identifiability/nominal.json`, "8 sites, 3 amplitudes" protocol) rules out "g is a sloppy/
degenerate direction" as the explanation for its N2 failure.** g's CRB there is 0.0033% — the single
best-identified parameter in the whole table. Its correlations with every other parameter are modest
(|corr| 0.02–0.54, strongest with c2 at -0.54 and mu at +0.48 — not a near-1.0 degeneracy), and it
loads at ~0 (5.98e-5, 5.66e-4) on both of the two softest eigendirections (which are instead
dominated by (c1, c2, c3, c4), matching the single-node study's own (b, c1, c2, c4) entanglement
finding). **Locally, around the true value, g is one of the best-constrained parameters in the model
— the N2 failure is not an information problem.**

**Analysis 2 (zero new compute): directly inspecting the 8 already-saved N2-gate ensemble results
(`results/recovery_ensemble/*_N2full_ens_t*.json`) shows a clear, non-random directional pattern, not
scatter around the right answer.** Sorting teachers by true g: t0=523, t1=586, t6=750 (the three
LOWEST true g) all converge close to truth (fitted 523/556/594, errors 0%/-5%/-21%). t3=1206, t7=1172,
t2=1223, t4=1461 (the four HIGHEST true g) all converge to fitted values clustered in a much narrower,
much lower band (622/482/813/505) **regardless of which direction their own restart started from** —
e.g. t4 started at 1219 (already close to its truth of 1461) and was pulled DOWN to 505, while t3
started at 616 (needing to move UP to reach 1206) and only crept up to 622. t5=881 (moderate) is the
one exception, overshooting from 968 to 1062 instead of moving down to 881. This looks like fits with
a high true g are being pulled toward a g~500-800 attractor band regardless of where they start, not
like noisy estimation around the correct value.

**Mechanism hypothesis, grounded in a bug this exact study already found and fixed once (N0.3):**
`core/diffsim.py`'s `step_ms` computes `rE = noise + g * coupling + c2 * E_s`, then clips with
`rE_bd = U_BOUND * tanh(rE / U_BOUND)`, `U_BOUND = 500`. N0.3 already proved this clip silently kills
gradients once its argument routinely exceeds ~500 (that is exactly why non_diffusive coupling at the
teacher's nominal g=1000 was "catastrophic" rather than just suboptimal). Laplacian `coupling` is
zero-mean at rest, so this was not suspected for Laplacian — but during a stimulation pulse (the only
time g's gradient is actually exercised), `g * coupling` for a HIGH true g is exactly the kind of term
that could intermittently push `rE` past the clip for some nodes/timesteps, attenuating d(rE_bd)/dg
locally in a way that would look precisely like "gradient descent prefers a lower g than the truth
whenever the truth is high" — matching the observed pattern. This has not been checked yet (would
need to replay the already-fit teacher parameter sets through the simulator and log per-node/
per-step `rE` during the pulse for the 4 high-g teachers vs. the 3 that converged cleanly); it is a
specific, falsifiable hypothesis, not a certainty, but it is the most parsimonious explanation given
everything else in this study's history of this same clip causing this same class of symptom.

**Decision: the next concrete step is a short, cheap diagnostic of g's systematic bias — not Part N3
(scale up) and not the missing network-scale Laplace/calibration check, both of which were the other
candidates on the table.** Reasoning:
- Scaling up (N3.a/b/c) while a central, already-flagged, structurally-unexplained bias sits in the
  one parameter that controls the whole network's coupling strength risks compounding an unresolved
  problem with a new one (more nodes or more tiers), exactly the confound the plan's own N3.a/N3.b
  "don't combine" rule exists to avoid, just one level up.
- Building the network Laplace/calibration wrapper now would calibrate a credible interval around a
  point estimate already known to be systematically biased for a third of the teachers tested — the
  single-node study's own experience (the winner's-curse bias entry, 2026-11-24) says a calibration
  result obtained on top of a known, unexplained bias is not trustworthy and would need re-doing
  anyway once the bias is understood.
- The diagnostic itself is nearly free: two of the analyses above used only data already on disk; the
  remaining check (log `rE` against `U_BOUND` during replay of the 8 existing fits) requires no new
  training, only instrumented forward passes of parameter sets already fit — well inside the "many
  small runs" compute-budget rule, and a strict subset of an afternoon, not the multi-hour cost of a
  fresh N3 design or an 8-teacher x restarts Laplace calibration.
This is a judgment call the plan's own structure anticipated requiring ("something else you judge
more important"), not a stop-and-ask case: the N2 gate did not fail with no fallback (it passed, with
caveats), nothing here contradicts what a paper describes, and the choice of what to check next does
not itself change what was already concluded about a, k, c3*c4, or mu.

**If the U_BOUND-clip hypothesis is confirmed:** the fix is likely a higher clip bound or a softer
saturation function for the coupling term specifically (or capping teacher draws' g to a range that
provably stays under the clip during the stimulation protocols in use) — cheap to apply and re-test
on the same 8 teachers before deciding whether to re-open N2's verdict on g specifically.
**If it is NOT confirmed** (rE stays well under 500 even for the high-g teachers): the systematic
"low-g attractor" pattern is a genuine landscape/optimizer artifact independent of the clip, and the
next step would be a larger ensemble (10-15+ restarts, vs. N2's 5) targeted at exactly the 4 high-g
teachers only, to see whether more restarts find the true high-g basin at all or whether it is
unreachable from nominal-centered starts regardless of restart count (the latter would be a genuine,
reportable network-scale finding about g, not an optimizer tuning problem).
Either branch is cheap, decided by the same instrumented-replay run, and should be resolved before
committing compute to N3 or the network Laplace check.

## 2026-11-26 — Adversarial review of the N2 verdict: corrected, not an unqualified pass

Spawned a fresh review agent (no inherited framing) specifically to try to break the "FULL N2 GATE,
FINAL VERDICT" entry above, per the standing adversarial-self-review rule. It independently
re-derived every headline number from the raw JSON files and confirmed the arithmetic is correct and
the pre-registration is genuine (checked via git diff of the "Pass criteria" subsection across
commits, plus result-file mtimes corroborating the narrated order of attempts). But it found real
problems with how the result was characterized, not with the numbers themselves:

1. **A factually false "bonus finding" is retracted.** The verdict claimed network-level c1*c2
   (12.0%) is "better recovered than at any single-node operating point tested." This is
   contradicted by this project's own 2026-11-23 entry (3.1%, one teacher, RICH + 20 restarts) and
   2026-11-24 entry (7.5% median, 24 teachers) -- both already on record, both lower (better) than
   12.0%. Struck from the verdict; `docs/network_study_plan.txt` updated with the correction and the
   real numbers for comparison.
2. **A third, previously-unlisted gate requirement was silently uncovered.** "No uncontrolled
   oscillation" is a named N2 pass criterion (section "PASS CRITERIA SUMMARY"), but every stability
   check this session was run on TEACHER parameters before fitting, never on the FITTED student
   parameters afterward -- this criterion has not actually been evaluated, which is different from
   "evaluated and passed." Added as an explicit open item, not assumed benign.
3. **The 5-restart ensemble is demonstrably too small**, evidenced by the data itself, not just a
   compute-budget argument: per-teacher loss across the 5 restarts spans 1-6 orders of magnitude
   (e.g. teacher 0: 1.5e-8 to 1.8e-2), far from a converged cluster, for 7 of 8 teachers. The
   reported "best" restart per teacher, especially for the weakest teachers (t4/t6/t7) and for g and
   c1*c2 generally, should be read as provisional, not a ceiling on what the method can do.
4. **A second, unflagged ground-truth leak**: `--amp-scale-by-k` sets delivered stimulus amplitude
   from the teacher's OWN TRUE k -- the same category of leak the 2026-11-24 entry explicitly caught
   and fixed for restart-centering (nominal-centered, not truth-centered), but missed here. Doesn't
   invalidate k's own recovery, but means this exact protocol isn't yet something a real experiment
   (which doesn't know a patient's true k in advance) could reproduce as-is.
5. Minor: a "6/8 teachers, 21-65%" quote for g's bias conflated sign (true for 6/8) with magnitude
   range (true for only 5/8) -- corrected.

**Decision: corrected `docs/network_study_plan.txt`'s final-verdict section in place** (not
rewritten from scratch -- the three pre-registered criteria genuinely pass and that stands) to add
all of the above, retract the false claim, and restate the verdict as "partial pass: single-node-
identifiable parameters survive at network scale; network-coupling-strength (g) does not, and two
gate-adjacent checks (oscillation stability on fitted networks, adequate restart count) remain
undone" rather than a bare "PASS." This does not change the next step already decided in the
holistic-review entry above (diagnose g's bias next, not N3 or Laplace calibration) -- if anything
it reinforces it, since an undersized ensemble and an unflagged leak are both reasons to treat
today's g numbers as preliminary, not as a settled negative result either.

## 2026-11-26 — g's U_BOUND-clip hypothesis: confirmed quantitatively, fix is a genuine design choice (stopping to ask)

Built `scripts/diagnose_g_clip.py` (instrumented reimplementation of `diffsim.py`'s inner loop,
no new training -- replays each N2-gate teacher's own TRUE parameters through the real training
protocol) to test the Part N2.5 hypothesis. First run gave implausible numbers (rE in the hundreds
of thousands); **verified against real `ds.run()`'s actual output EEG before trusting it** (sane,
max 30µV, no NaN) rather than either assuming a bug or assuming the hypothesis — the huge numbers
turned out to be a real, very brief (~10-20ms) transient spike right after the pulse, present for
EVERY teacher regardless of true g, which the clip successfully keeps the forward simulation
bounded through even though the instrumented pre-clip value is enormous.

**The real signal is in the settled post-transient window (150-400ms), not the transient**, and it
is unambiguous: computed the clip's local gradient-survival factor (sech^2(rE/U_BOUND): 1.0 =
undamped, 0.0 = dead) there for all 8 teachers.

```
teacher  true_g   grad-survival   g rel.error
t0        523        0.835          +0.0%
t1        586        0.686          -5.1%
t6        750        0.604         -20.8%
t5        881        0.551         +20.6%
t2       1223        0.385         -33.5%
t3       1206        0.377         -48.4%
t7       1172        0.427         -58.9%
t4       1461        0.424         -65.4%
```

Spearman true_g vs. grad-survival: rho=-0.90 (p=0.002). Grad-survival vs. |g error|: rho=-0.79
(p=0.02). True_g vs. |g error| directly: rho=0.88 (p=0.004). **This confirms the hypothesis with
real quantitative force, not just a plausible story**: g mechanically scales the term the clip
attenuates, the clip measurably kills more of the gradient as true g rises, and that attenuation
measurably predicts the recovery error -- a complete, falsifiable, now-verified causal chain.

**Decision: do not pick a fix and re-run the multi-hour N2 gate on a guess -- stopping to ask
William.** This is a genuine design choice, not an obvious bugfix: raising `U_BOUND` would reduce
gradient death for high-g teachers' settled dynamics, but it would also shrink the safety margin
that specifically prevented a MORE severe failure this same investigation already found (N0.3:
non_diffusive coupling's catastrophic blow-up at the teacher's nominal g=1000, caused by this exact
clip saturating during early, far-from-truth fitting iterations, when parameters can be far more
extreme than any individual teacher's own true value ever is). Trading "g biased low at convergence"
for "training occasionally diverges early" is not obviously a better trade without testing it, and
testing it costs real compute (at minimum a few teachers re-fit, likely the full gate again to be
sure). Per CLAUDE.md's stop-and-ask condition ("a required design choice is not specified and
different choices could change the conclusion"), reporting this finding and asking for direction
on how to proceed (e.g. a global U_BOUND increase with a stability check first, a targeted fix only
on the coupling term rather than globally, or accepting this as a genuine reported limitation of
the current model/clip combination at high network-coupling strength) rather than choosing alone.

**William chose "raise U_BOUND, test stability first." Result: the stability check PASSED (no
NaN/Inf for candidates 2000/5000/10000 across all 8 teachers + nominal start) but the gradient-
survival check that followed DISCONFIRMS this as a fix.** Raising U_BOUND meaningfully helps the
teachers that were already decent (t0 grad-survival 0.84->0.99, t1 0.69->0.95, t5 0.55->0.71,
t6 0.60->0.60 at U_BOUND=10000) but barely moves the four worst teachers at all (t2/t3/t4/t7 stay
at 0.37-0.44 even at 20x the original bound). Pushed further to find out why: measured the
settled-window tail coupling magnitude relative to whatever U_BOUND is set to, across U_BOUND =
500 / 5,000 / 50,000 / 500,000, for the four worst teachers:

```
                    ratio of tail mean|g*coupling| to U_BOUND
teacher   U=500    U=5,000   U=50,000   U=500,000
t2        38.6x      4.6x       3.3x        3.2x
t3        19.9x      4.8x       3.7x        3.8x
t4        12.5x      4.0x       3.4x        3.0x
t7        12.5x      3.6x       3.2x        2.7x
```

**The ratio converges to a constant ~3-4x and stops shrinking, across three orders of magnitude of
U_BOUND.** This means these four teachers' network dynamics do not have a bounded, non-saturating
equilibrium that a higher clip would eventually reach -- raising U_BOUND just lets the system
settle into a proportionally larger steady state, always a few times over whatever the clip is set
to. **U_BOUND is not an optional safety margin for these parameter draws; it is the only thing
preventing the Laplacian-coupled network from diverging outright at high g.** Raising it is
therefore DISCONFIRMED as a fix, not merely insufficient -- it cannot work by construction, proven
by direct test rather than argued from the mechanism alone.

Decision: report this back to William rather than proceeding with a fix just shown not to work.
The two live options are now: (a) investigate the underlying instability itself (why does this
specific coupling formulation have no bounded equilibrium above some g threshold -- is it anatomy-
/connectivity-specific, or a property of the Laplacian coupling term in general at this parameter
scale), which is a genuinely open research question, not a quick diagnostic; or (b) accept and
document this as a real, now rigorously characterized finding: this coupling formulation cannot
reliably recover network-coupling-strength g once it exceeds roughly the range where t0/t1/t6 sit
(~500-750), and proceed to N3/Laplace calibration with that limitation explicitly scoped (e.g.
restrict future teacher draws' g to the range this method can actually recover, rather than
treating the whole g axis as in-scope).

## 2026-11-26 — Tested non-diffusive coupling as a fix for g: it doesn't help, and breaks mu

William asked whether non-diffusive coupling (bounded firing-rate transmission between nodes,
structurally immune to Laplacian's "no bounded equilibrium at high g" instability -- see the
previous entry) was worth pursuing, after I explained the physiological argument for it (real
inter-areal connections are rate-limited spikes, not raw potentials). Confirmed the structural
claim first (clean decay, no NaN/Inf, stable bounded EEG across g=50-300 under non_diffusive) before
spending retraining compute on it. Full numbers in `docs/network_study_plan.txt` Part N2.5's
"NON-DIFFUSIVE COUPLING AS AN ALTERNATIVE" block.

**Ran the full 5-restart ensemble gate with non_diffusive coupling (teacher=student, g=100, same 8
teachers, same held-out design as the Laplacian N2 gate). Result: g recovery is WORSE, not better
(median |error| 58.4% vs Laplacian's 27.1%, with a +1351% outlier), and mu -- Laplacian's cleanest
win -- is newly broken** (median |error| 59.5%; mu's "progress" is negative, i.e. moved AWAY from
truth, for 4 of 8 teachers, versus unanimous positive progress under Laplacian). `c1*c2` degrades
from a passing 12.0% to a failing 75.2%. Train/held-out RMSE (0.081/0.083) is comparable to
Laplacian's (0.078/0.068) -- this is not a case of the student failing to fit the data; it fits
about as well while landing on substantially wrong parameters, meaning the loss landscape itself is
more degenerate under non_diffusive coupling, not just harder to optimize.

**Likely mechanism, flagged as an open question rather than asserted as confirmed:** Laplacian
coupling has a self-cancelling term (`dg @ E`, always pulling a node back toward its neighbours'
average) that non_diffusive coupling has no analogue of (purely additive/positive, no restoring
term). Losing that structural feature plausibly entangles g's network-wide drive with mu's
conduction-delay shaping of that same drive -- which would explain both symptoms (g worse, mu newly
broken) as one new degeneracy rather than two separate problems. Not yet directly verified.

**Decision: do not adopt non-diffusive coupling as a replacement for Laplacian.** The physiologically
more plausible choice is not the more identifiable one here -- it trades a clean, well-localized,
now precisely characterized failure (g only, only above ~750-1000 true g) for a diffuse one across
multiple parameters. Keep both coupling modes in the codebase (already supported via
`coupling_mode=`), with Laplacian as the default; non_diffusive is a secondary option for specific
questions (e.g. the mismatched-coupling robustness test below), not a fix.

**Still running, not yet concluded:** a mismatched-coupling test (non_diffusive teacher -- the more
physiologically plausible process -- fit by a Laplacian student, i.e. what neurofe's real framework
actually assumes) to test whether neurofe's existing tooling stays trustworthy for the
coupling-independent parameters (a, b, c1-c4, mu, k) even if real brains don't actually follow
neurofe's own coupling assumption. Added `--student-coupling-mode` to `recover_clean.py` (teacher
and student can now use different coupling modes; `g` has no shared ground truth across modes and
is excluded from that comparison's pass/fail judgment) and a matching fix to
`recover_ensemble.py`'s filename reconstruction. Result to follow in a separate entry.

## 2026-11-27 — Mismatched-coupling robustness result: neurofe's Laplacian framework is NOT robust to this kind of model misspecification

Full numbers in `docs/network_study_plan.txt` Part N2.5's "MISMATCHED-COUPLING ROBUSTNESS TEST,
RESULT" block. Same 8 teachers, non_diffusive-generated data (g=100), fit by a Laplacian student
(`--student-coupling-mode laplacian`), 5-restart ensemble, same held-out design as both matched runs.

**The mismatched condition is the worst of all three on every measure that matters, by a wide
margin.** `c1*c2` is essentially destroyed (98.1% median error, one teacher at +3146%); `c3*c4`
degrades to 54.4% — worse than EITHER matched condition (4.2% Laplacian, 9.0% non_diffusive). Train
and held-out RMSE are roughly double either matched run's (0.170/0.180 vs ~0.08/~0.08 for both) —
meaning this isn't only a parameter-recovery problem, a Laplacian student genuinely cannot reproduce
non_diffusive-generated dynamics as well as a matched model can, at any parameter setting. The
student's fitted "effective Laplacian g" clusters very low (9-40, one outlier at 204) — far below
any matched-Laplacian teacher's true g (500-1500), consistent with the student compensating for the
mismatch by using near-zero coupling and absorbing the error into badly wrong local loop gains.

**This is the single most practically important finding of the whole N2.5 investigation.** If real
cortical coupling is closer to the bounded, rate-based mechanism (the more physiologically grounded
assumption — see this session's earlier discussion of TMS afterdischarges and rate-limited synaptic
transmission), applying neurofe's actual Laplacian-only framework to real TMS-EEG data would not
just fail to recover network-coupling-strength (already known from the matched-Laplacian result) —
it would produce substantially WRONG E/I-balance (loop-gain) estimates, the exact quantity this
entire study (single-node and network phases both) treats as the primary scientific target. This is
a limitation of neurofe's modeling assumption itself, not of this identifiability study's method.

**Decision: do not switch coupling modes** (both matched-non_diffusive and mismatched are worse than
matched-Laplacian on every measure) — **treat this as a documented, now-quantified caveat that must
travel with every future result this framework produces**: loop-gain recovery is reliable only to
the extent Laplacian coupling is itself a reasonable approximation of the true coupling mechanism,
which has not been validated against real brain connectivity data. This is a finding to carry into
`executive_summary.pdf`/`README.md`, not a blocker — proceed with Laplacian-based N3 work, which
this full three-way comparison continues to support as the best available choice, but never present
a recovered c1*c2/c3*c4 without this caveat attached.

**This closes the N2.5 coupling-mode investigation** (g-clip diagnosis -> U_BOUND disconfirmation ->
non-diffusive alternative tested and rejected -> mismatch robustness tested and found wanting).
Recommended next step: proceed to Part N3 (scale-up) with Laplacian coupling as the established
default, g's recovery explicitly scoped to the range already characterized as reliable (~500-750),
and this session's coupling-misspecification caveat carried forward into any future reporting of
loop-gain results.
## 2026-11-26 - CDC margins paper, S1 (theory) advanced

- **Correction to control_formulation.txt section 1.1 (not edited; the file is read-only
  for the paper workflow):** in node.py, neurofe/models/jansen_rit.py and core/diffsim.py,
  the single-node TMS input k*u and the tonic drive p are added *outside* the tanh rate
  bound: rE = U tanh(c2 S(c1 P)/U) + k u + p. The note says the input enters inside, which
  is wrong. In the network code, coupling and process noise do enter inside the tanh.
  kappa = 5e-4 ||lm|| k A / a.
- Stimuli with to_i > 0 (EI1000, part of RICH) also drive the I channel, so the
  small-signal response is a 1x2 transfer. The margins and the identifiability lemma
  (eta = (kappa, a, b, lamE, lamI) is generically identifiable from T(s); needs a != b,
  which is sharp) are unaffected. The S2 and S4 code must model the second input.
- At the three active study points m_F is between 1.9 and 4.5 (far from the fold) and
  m_M is between 0.09 and 0.59. **m_M is the primary margin for the paper.** H1 (CRB of
  m_F <= 10%) is kept unchanged but is noted as lenient; S4 will report the SE of m_M
  with equal prominence.
- At the E-dominant point, lamE = 2.5e-4 (a pole almost cancels the zero at -a): lamE is
  structurally identifiable but not in practice. This is consistent with the earlier
  "E-dominant collapse" result.
- Artifacts: syn_brain/paper/cdc_margins/theory/{theory.txt, check_symbolic.py};
  steps/S1/round1_{worker,review,decision}.txt.

## 2026-11-26 - CDC margins paper, S2 (numerical core) worker round 1

- **Stability by margins = m_F > 0 AND Nyquist winding Z = 0**, not "m_F > 0 and m_M > 0".
  m_M > 0 also holds at unstable equilibria (theory.txt F3), so the literal test disagrees
  with the eigenvalues at every grid point where the active state is unstable (92.4%
  agreement). code/margins.py reports a signed m_M (negative if Z != 0). With that, S2(b)
  agrees with the eigenvalues at 100% of the 3724 grid points (4436 equilibria). This is how
  plan.txt S2(b) is read; the threshold is not changed.
- **S2(c), "m_M -> 0", was made operational before running** as m_M < 1e-3 at the
  bisected boundary (segment tolerance 1e-10 of a cell). At a fold, the critical equilibria
  are the colliding pair, whatever their stability: 19 of the 56 folds create a saddle plus
  an unstable pair, and no stable state changes there. The first run used "min m_M over
  stable equilibria", which wrongly marked those 19 folds as failures. Explainer class edges
  that are not bifurcations (quiet|active by the v >= 2.5 threshold: 26 edges; active|Euler-only
  oscillation: 7 edges) are excluded and listed.
- The lower-p edge of the explainer's "bistable" region is a Hopf of the upper branch, not a
  fold. There m_F is 0.46-3.1 while m_M -> 0. This is more support for m_M as the primary
  margin.
- **node.py note for S4:** with SETTLE_MS_DEFAULT = 1500, the balanced point (m=1, p=150;
  damping 2.05 /s under Euler) is not fully settled. v is still 0.17 mV off the equilibrium
  at the pulse and keeps ringing, which adds about 2% to node.py's small-pulse error there.
  In EEG units this is about 0.02 uV at gain 250, below the 0.42 uV noise. S4 teachers near
  the Hopf set should start at the equilibrium or settle for longer.
- Artifacts: syn_brain/paper/cdc_margins/{code/margins.py, experiments/s2_validate.py,
  results/s2_*.json, figures/s2_*.png, steps/S2/round1_worker.txt}.

## 2026-11-26 - CDC margins paper, S2 decision (round 1): ADVANCE

- S2 (a), (b), (c) pass; checked independently by the reviewer. Thresholds unchanged.
- **Ruling on S2(b):** "m_M > 0" means the signed margin (m_F > 0 and Nyquist count Z = 0),
  as the S1 decision required. The literal unsigned reading (92.4%) stays on record. The
  paper must not claim that m_M > 0 alone certifies stability, and the 100% agreement is a
  code-consistency check, not a result.
- S2(c) accepted, with its pre-fixed operational threshold m_M < 1e-3 and the corrected
  critical-equilibrium metric (colliding pair at folds), which was logged as post hoc.
- **Top-2 risk for S7:** the real SP250/SP1000 pulses are strongly nonlinear (30-96% off
  the T(s) response), so the linear identifiability lemma does not by itself cover the
  actual protocols. S4 must state that it works in the nonlinear regime (and, if cheap,
  add a small-amplitude arm), and the paper must state the small-signal assumption.
- Housekeeping carried forward: caption fixes in s2 figures; file hashes in results _meta;
  quote the full Hopf f* range of 1.3-11.2 Hz.
- Artifact: syn_brain/paper/cdc_margins/steps/S2/round1_decision.txt.

## 2026-11-26 - CDC margins paper, S3 worker (round 1): nonlinear certificate

- Installed cvxpy 1.7.5 (with clarabel 0.11.1, scs 3.3.2, osqp 1.1.3) into .venv; solver CLARABEL.
- Design choices (one line each): (1) the certified-region box uses exact chord sectors of the
  nonlinearities on |dv| <= Rv, |dP| <= RP (two radii, since q2 = q3 = dP), not the symmetric relative
  sectors of theory 5.4(b), which give tiny regions where a slope is saturated (E-dominant sigma_E = 0.57);
  rho* itself is computed exactly as in 5.4(a). (2) Every LMI solution is re-verified in numpy after
  projecting multipliers to their cones; only verified solutions count. (3) Region objective = largest
  linearised 10 ms pulse certified, with an exponential-rate term (10% of the linear decay rate).
- The operational falsification test (fixed before the run) flagged 2 of 23,414 initial states (one
  equilibrium near the Hopf set, m_M = 0.011) only by "final scaled norm not below the initial one at 3 s";
  V was monotone and the 30 s follow-up converged (transient non-normal growth). Both readings are kept in
  results/s3_summary.json; no threshold was changed.
- Artifacts: syn_brain/paper/cdc_margins/{code/certificate.py, experiments/s3_certificate.py,
  results/s3_*.json, figures/s3_*.png, steps/S3/round1_worker.txt}.

## 2026-11-26 - Network coupling: non-diffusive becomes the primary model (William's decision)

- **Decision (William):** for physiological plausibility, the network work moves to non-diffusive
  (rate-based) coupling, g * sum_j w_ij * S(E_j(t - tau_ij)): long-range input is the excitatory
  firing of other regions, as in the original coupled JR columns, David & Friston and TVB.
  The Laplacian coupling (neurofe / PyTepFit default) is kept only as the "published pipeline"
  reference arm in the neuroscience paper (one comparison), not as the model for new claims.
- **Why:** (1) the Laplacian self term -g*d_i*E_i is a node-self-inhibition proportional to its
  own connectivity, with no anatomical counterpart; (2) it is a high-gain negative self-loop
  (DC gain g*d_i*A/a ~ 23-39) that is fragile to holds and delays; the team observed network
  instabilities with it; (3) non-diffusive coupling is a positive, bounded, monotone
  interconnection, which also suits the control-theory line (positive-systems / diagonal-
  stability certificates), see paper/control_formulation.txt.
- **Noted, not yet verified:** core/diffsim.py computes the whole coupling, including the
  instantaneous self term dg @ E, once per ms and holds it for 10 sub-steps; neurofe
  (models/jansen_rit.py:417) updates dg @ E every sub-step. A single-loop estimate puts the
  held self-loop's critical degree at d_i ~ 0.64 (1 ms hold) to 1.25 (0.5 ms), against actual
  degrees of median ~0.7, max 1.0-1.2 (10-200 nodes). This may explain part of the observed
  Laplacian instability in syn_brain runs; relevant only to the reference arm now.
- **Known risks of the switch (from N0/N1, entries above):** at the Laplacian-calibrated
  g = 1000 the non-diffusive input saturates (g*coupling 2000-5000); at g = 100 single-start
  fits stuck in a bad basin. Both predate the restart wrapper and amplitude calibration.
  Operating point now depends on node degree (mean drive g*d_i*S_bar).
- **Variant to pilot:** centred non-diffusive coupling g * sum_j w_ij * (S(E_j(t - tau_ij)) - S_bar)
  (S_bar = resting rate), optionally with row-normalised W (d_i = 1): zero mean input at rest
  (no saturation at large g, degree-independent operating point) without the Laplacian
  self-loop. Plain vs centred to be decided by the pilot below.
- **Next:** (1) pilot on 3 teachers: Fisher bounds + restart wrapper for plain non-diffusive
  (g ~ 100) and centred non-diffusive; stability screen of teachers; (2) choose the variant;
  (3) rerun the 8-subject network gate with restarts under the chosen coupling. The existing
  network gate results (Laplacian) remain valid as the reference arm.
- Single-node work (including the CDC margins paper, paper/cdc_margins/) is unaffected.

## 2026-11-26 - CDC margins S3 decision: ADVANCE; nonlinear certificate is local/small-signal

- **Decision:** S3 round 1 advances; all three pass criteria met. The 2 operational 3 s flags (transient
  non-normal norm growth, monotone V, converged at 30 s / 60 s) are ruled NOT false certificates under
  plan.txt's definition ("diverges or oscillates"); no threshold changed.
- **Scope for the paper:** the certified region covers pulse amplitudes ~2-37 vs 1000 for SP1000, so the
  nonlinear certificate is local and small-signal; rho* is reported as robustness to slope uncertainty,
  not as a certificate of the response to real TMS pulses. Region construction uses exact chord sectors
  on an explicit box (deviation from theory 5.4(b), to be documented in S6).
- Decision file: syn_brain/paper/cdc_margins/steps/S3/round1_decision.txt.

## 2026-11-26 - CDC margins S4 (worker, round 1): precision of margins; H1 and H2 met, Laplace tails too light

- **Design choices (fixed before results):** CRB from node.py's Euler simulator, 7 fitted log-parameters,
  sigma 0.42 uV, RICH = SP250+SP1000+SP4000+PP100+TR10+EI1000 (explainer definition, not the 4-condition set
  in laplace_calibration.py). Posterior check: 32 teachers (>= 12 required; 12 would give a calibrated method
  only ~61% chance of landing in the [80, 98]% band), teacher = RK4 at 0.01 ms (finer step AND different
  integrator, per CLAUDE.md) + 0.42 uV noise, 15 nominal-centred restarts x 300 Adam iterations, then an
  added Levenberg-Marquardt polish to the MAP before Laplace (Adam-only MAP results kept alongside).
- **Correction made before any coverage result:** the teacher filter first also required the 1.5 s settle
  to be within 1e-3 mV of the equilibrium; that removed exactly the near-Hopf (small m_M) teachers, so it
  was relaxed to 1 mV (stable equilibrium Z = 0, m_F > 0 is still required).
- **Results:** H1 PASS (CRB m_F 2.3% balanced, 5.2% I-dominant, RICH). H2 PASS (m_F 90% coverage 28/32 =
  87.5%). But the z-scores have heavy tails (sd 1.48; robust sd 0.87; one at 5.7). The misses are neither
  optimiser failures (LM started at the truth returns the same MAP) nor dt bias (< 0.3 SE). So the Laplace
  intervals are right for the bulk and too narrow in the tails. The paper should say so.
- Files: syn_brain/paper/cdc_margins/steps/S4/round1_worker.txt, results/s4_*.json.

## 2026-11-26 - CDC margins S4 decision (round 1): ITERATE; stationarity, Laplace step, likelihood

- **Decision:** S4 does not advance yet, which is also consistent with William's request to hold and
  review. H1 (CRB m_F 2.3% / 5.2%) and H2 (28/32) pass robustly under every variant the reviewer tried,
  so the verdict is not in question. But the numbers that S5 and S6 will quote need three fixes first.
- **Fix 1, settle transient:** the 1.5 s settle from zero leaves near-Hopf nodes ringing. This adds
  artificial information. At the balanced point the RICH CRB of m_M goes 14% -> 26% and c1 goes
  2.1% -> 6.9% once the node is stationary. Round 2 makes a stationary start (at the equilibrium, or a
  settle >= 8 s) primary. The 1.5 s numbers become a sensitivity column.
- **Fix 2, Laplace step:** the Laplace SEs are recomputed with finite-difference step h = 1e-4.
  Teacher #26's miss was an artefact of h = 1e-3.
- **Fix 3, likelihood:** SEs that account for baseline correction (correct likelihood or sandwich) are
  reported next to the naive iid SEs, which are about 6-15% too small.
- **Framing:** "margins are precise under a rich protocol and stay identifiable where saturation makes
  the raw gains non-identifiable". Not "margins precise, parameters not".
- Thresholds are unchanged. Decision file: syn_brain/paper/cdc_margins/steps/S4/round1_decision.txt.

## 2026-11-27 - Audit of the N2.5 coupling conclusions: most of the Laplacian "high-g instability" is a diffsim discretisation artifact

Reviewed the N2.5 entries above (g clip, U_BOUND, non-diffusive matched, mismatched) against a
discrepancy noted on 2026-11-26: core/diffsim.py computes the Laplacian coupling, INCLUDING the
instantaneous self term dg @ E (= -d_i E_i), once per 1 ms sample and holds it for the 10 Euler
sub-steps; neurofe (models/jansen_rit.py ~l.417) and core/simulator.py update dg @ E every 0.1 ms
sub-step. The self term is a high-gain negative loop (DC gain g*d_i*A/a ~ 20-40), and a 0.5-1 ms
hold on it puts a pole pair across the imaginary axis at ~50-100 Hz once g*d_i exceeds ~600-1300.

Test (scripts/diagnose_selfterm_hold.py, results/n2_5/selfterm_hold.json): the 8 N2-gate teachers'
TRUE parameters, training protocol, held (diffsim) vs per-sub-step (neurofe) self term, with
U_BOUND = 500 and 1e6 (no clip).
```
teacher  true g   held, no clip         per-sub-step, no clip   held U=500: tail g*coupl/U   sub-step U=500
t0        523     bounded (rms 5.9)     bounded (rms 0.5)        0.24                         0.16
t1        586     bounded (rms 15)      bounded (rms 0.7)        0.55                         0.13
t6        750     DIVERGES (rms 1127)   bounded (rms 1.0)        0.72                         0.18
t5        881     DIVERGES (rms 697)    bounded (rms 0.7)        0.83                         0.22
t7       1172     DIVERGES (rms 1362)   bounded (rms 17)         1.24                         0.46
t3       1206     DIVERGES (rms 1856)   DIVERGES (rms 826)       1.42                         0.67
t2       1223     DIVERGES (rms 1473)   bounded (rms 6.6)        1.46                         0.55
t4       1461     DIVERGES (rms 1521)   bounded (rms 0.4)        1.39                         0.22
```
(late-window rms of E-I in mV). Held-mode divergence oscillates at 56-72 Hz, as predicted for the
held self-loop. Teacher 3 also diverges with the per-sub-step self term and at a 10x finer step
(0.01 ms: rms 783), at ~60 Hz: a GENUINE instability (low a = 55/s, high g; delayed neighbour
terms), not a discretisation effect. Teacher 4 is bounded at 0.01 ms too (rms 0.11).

What this does to the N2.5 conclusions:
- "Laplacian coupling has no bounded equilibrium above g ~750-1000; U_BOUND is the only thing
  preventing divergence": NOT SOLID. True for diffsim's held implementation; false for neurofe's
  own semantics in 6 of the 7 teachers that diverged. Genuine instability: 1/8 (teacher 3).
- "g is biased low because the clip kills its gradient": the clip mechanism is right, but its
  root cause is the hold artifact (tail g*coupling/U 1.2-1.5 held vs 0.2-0.7 per-sub-step).
  The matched-Laplacian gate (teacher and student share the artifact, an inverse crime) was fit
  on artifact-contaminated dynamics for 6/8 teachers; its numbers (including the good a, mu,
  c3*c4) must be re-run with the corrected simulator before they are quoted as Laplacian results.
- "Non-diffusive is less identifiable than Laplacian": NOT SOLID as a coupling comparison. The
  non-diffusive arm is not affected by the artifact (no self term), but it is compared with an
  artifact-affected baseline, used one fixed g = 100 for all teachers, the plain (non-centred)
  form whose degree-dependent mean drive g*d_i*S_bar trades off against the operating point (an
  identifiability problem the centred variant removes, never tested), and 5 restarts that the
  adversarial review already showed are too few (loss spread 1-6 orders of magnitude).
- "A Laplacian student mis-estimates E/I on non-diffusive data": PROBABLY SOLID qualitatively.
  The fitted Laplacian g stayed at 9-40, far below where the artifact bites, and train/held-out
  RMSE doubled. But its implication is the opposite of the recorded decision: if the coupling
  form is wrong, the E/I estimates are wrong, so the coupling should be chosen on physiological
  grounds and then made identifiable, not chosen because it is easier to fit in a matched test.
- The 2026-11-27 decision "do not switch coupling modes" conflicts with William's 2026-11-26
  decision (non-diffusive primary, Laplacian as reference arm; entry above, recorded locally
  and not yet pushed when the remote session ran). It needs William's ruling.

Proposed next steps (not run): (1) fix core/diffsim.py so dg @ E is updated every sub-step, add
a regression test against core/simulator.py (which is checked against neurofe); (2) stability-
screen teachers (exact equilibria + delayed linearisation) and redraw unstable ones; (3) rerun
the comparison as FOUR arms on the same 8 teachers with 8-10 restarts: Laplacian (fixed),
non-diffusive plain with drawn g, non-diffusive centred, mismatched; (4) only then decide the
coupling. Nothing in core/ was changed by this audit.

## 2026-11-27 - N2.6a done; post-fix assessment reverses the N2.5 coupling verdict

Acting on the audit above. Verified it independently three ways before changing anything:
(1) read `neurofe/models/jansen_rit.py:417` and `core/simulator.py:134-142` -- both hold only the
delayed neighbour sum per ms and recompute `matmul(dg, E)` every sub-step, while `diffsim.py` held
both, and the hold is not in diffsim's documented list of five deliberate deviations; (2) re-ran
`diagnose_selfterm_hold.py` and reproduced every number (t6 1127->1.05, t5 697->0.73, t2 1473->6.6,
t4 1521->0.42, t3 1856->826 genuine); (3) it resolves a contradiction I had already hit and
rationalised away -- `core/stability.py` said all 8 rest states were linearly stable while the sims
diverged, and I explained that with "the pulse escapes the basin" instead of chasing it. The true
answer is that the analysis described the real system and the simulation did not. t3, the one
genuine instability, is delay-driven -- exactly the case stability.py documents itself as unable to
see. Everything reconciles.

**Fix (N2.6a):** `diffsim.py` recomputes the self term per sub-step, written as `-deg * E`
(bit-identical to `dg @ E` since dg is diagonal, ~3x cheaper, so the 10x-per-ms cost is
negligible). **Added `tests/test_diffsim.py`** pinning diffsim to `core/simulator.py` at rtol 1e-4.
Confirmed the test fails with the bug reintroduced (82% of samples mismatched, max rel. diff 0.36);
a looser magnitude guard did NOT catch it and was removed rather than kept as false assurance.
Full suite passes. **The missing test, not the one-line hold, is the root cause** -- simulator.py
was pinned to neurofe while nothing tested diffsim.py, the module that produced every network
number.

**Post-fix assessment (numbers in `docs/network_study_plan.txt`, "N2.6a DONE + POST-FIX
ASSESSMENT"). Both headline N2.5 conclusions are reversed:**

1. **The bug inflated apparent Laplacian identifiability**: CRB on the nominal teacher, 8 sites x 3
   amplitudes, buggy -> fixed: g 0.0033% -> 1.3% (~400x), c2 0.15% -> 7.7% (~50x), mu 0.003% ->
   0.11% (~37x), c1 2.5% -> 6.9%. The artifact's ~60 Hz resonance was a strong parameter-sensitive
   signal, so Fisher information was reading a numerical artifact. **The N1 headline "the existing
   Laplacian is already excellent at network scale" is withdrawn** -- that claim was the main
   support for my "don't switch couplings" argument.
2. **With correct semantics, non-diffusive is the MORE identifiable coupling** on the quantities
   that matter: c1 1.1% vs 6.9%, c2 1.9% vs 7.7%, c3 0.56% vs 1.2%, c4 1.7% vs 2.9%, g 0.68% vs
   1.3%. Laplacian wins only mu (0.11% vs 0.93%); a, b, k are a wash. Stability: Laplacian 7/8
   usable (t3 genuinely diverges), ND at g=100 8/8.

**Decision: my 2026-11-27 "do not switch coupling modes" is WITHDRAWN. William's 2026-11-26
decision (non-diffusive primary, Laplacian kept as the published-pipeline reference arm) stands as
the operative one**, and is now supported by identifiability evidence as well as the physiological
argument it was originally made on. Recording this rather than leaving two contradictory entries in
the log; flagged for William to confirm since it reverses a decision of mine, not his.

Also noted, against the plan's four-arm design: **ND at the teachers' DRAWN g is not a usable arm**
-- it is nominally stable but its late-window rms is ~0.000 for 6/8 teachers, i.e. saturated and
dynamically dead, which is the operating-point problem the centred variant is meant to solve. And
the four-arm N2.6c as written is ~45-50 h of compute (measured: one restart across 8 teachers is
~78 min at 8-way parallelism), over the standing ~8 h budget rule; a narrowed design is proposed in
the plan.

**Caveat carried forward:** CRB is local, and "CRB-good but backprop-bad" has been this study's most
repeated failure mode (teachers 3 and 6, the entire ensemble-wrapper investigation). This
assessment gates the training comparison; it does not settle it.

## 2026-11-27 - N3.0 done: centred coupling implemented; Fisher gate picks it, and rules out a self-referenced centring point

Implemented `coupling_mode="non_diffusive_centred"` (`g * sum_j w_ij * (S(E_j delayed) - S_bar)`)
with `S_bar = resting_rate()`, the isolated-node resting firing rate (0.240834 at nominal;
`diffsim.resting_state()` agrees with `core/stability.quiet_fixed_point()` to 6 decimals, asserted
in a test). Numbers in `docs/network_study_plan.txt`, "N3.0 DONE + FISHER GATE".

**N3.0 unit check passes exactly** -- resting EEG is invariant to g (spread 0.00e+00, vs 5.30e-01
for plain non-diffusive). It did NOT pass on the first attempt, and the reason is worth recording:
the state and delay buffer must start at the isolated-node rest. Starting from zeros leaves the
buffer below the centring point, the coupling opens negative, pushes E down, lowers S(E) further,
and runs away downward at large g -- i.e. the resting state depends on g, exactly what centring
exists to prevent. Fixed; the other two modes are unaffected.

**Fisher gate verdict: centred coupling at high g wins decisively** on the loop gains -- c1 0.067%
vs Laplacian 6.9% and plain-ND 1.1%; c2 0.023% vs 7.7%/1.9%; c3 0.01% vs 1.2%/0.56%; c4 0.26% vs
2.9%/1.7% -- and is best on b. It gives up a little on g (0.96% vs ND 0.68%) and mu (0.2% vs
Laplacian 0.11%), both still excellent.

**Where the win comes from, which changes how to read it:** at MATCHED g=100 centred is about the
same as plain ND. The advantage is not the centring term itself -- it is that centring *unlocks the
high-g regime*. Plain ND cannot run at g=1000 (its standing drive saturates the network) and the
Laplacian only reaches it through the self-feedback term that caused all of this week's trouble.
More coupling gain means more inter-node information constraining the loop gains, and centred is
the only one of the three that can use it.

**A self-referenced S_bar (recomputed from the current theta) is RULED OUT for fitting**, which is
the most important finding here. Centring each teacher on its own rest keeps all 8 teachers alive at
their drawn g (vs 3 of 8 going saturated-dead under frozen nominal S_bar), so it was the attractive
option -- but it makes S_bar a function of theta computed by a numpy fixed-point iteration autograd
cannot see through. Measured against a central finite difference of the full loss: frozen S_bar
matches autograd to 0.00% at h=1e-7 (exact), while self-referenced gives autograd +205.8 against a
true gradient of -0.0228 -- **wrong by 9.0e3 and wrong in sign**, stable across h=1e-7..1e-4.
Changing `a` moves both the dynamics and the centring point and the two nearly cancel, so the true
sensitivity is tiny and autograd sees only the dynamics half. **Training on this would have produced
exactly the "CRB-good-but-backprop-bad" signature this study has chased repeatedly, and would have
been very hard to attribute.** Checked the frozen case properly too: its apparent 6-9% gap at
h=1e-5 was finite-difference truncation (this loss is extremely curved in `a` -- FD error reaches
206% at h=1e-4), not a bug.

**Decision: S_bar must be a constant.** The operating point therefore has to be bought another way.
Recommended: frozen nominal S_bar plus a per-teacher g set by a cheap stability scan to the largest
value that keeps that teacher alive -- gradients stay exact and the high-g benefit is kept where
it is attainable. The alternatives are g=100 for everyone (safe, but discards the whole advantage)
or a frozen per-teacher S_bar derived from the teacher's true rest (gradients fine, all teachers
alive, but it hands the student a constant computed from ground truth -- the same class of leak the
adversarial review flagged in `--amp-scale-by-k`, and only acceptable if declared).

Next step, cheap and before any training: the per-teacher max-safe-g scan, then the training
comparison. Standing caveat unchanged -- CRB gates, it does not decide; every arm above still has
to be confirmed by actual recovery.

## 2026-11-27 - neurofe's coupling does not match the equations in the papers it implements (STOP-AND-ASK)

William asked what the literature actually specifies for JR network coupling. Read
`literature/Momi2023_eLife` (the JR TMS-EEG paper this study critiques), `Griffiths2022`
(the fitting-method paper) and `Momi2025`, against `neurofe/models/jansen_rit.py`. Full note:
`docs/coupling_in_the_literature.txt`.

**Momi 2023 eq. 11 specifies `conn_j(t) = S( sum_{k!=j} a_jk x_k1(t - m_jk) )`** -- the JR sigmoid
is the OUTERMOST operation, so the coupling is bounded in [0, e0] no matter the global gain or what
the neighbours are doing. `a_jk` is the connectome Laplacian rescaled by the matrix norm. Their
eq. 6 drives the excitatory population with `(He/tau_e)(p + conn_j)`, and their results section
reports fitting BOTH "the global gain" AND "the mean input firing rate" per subject.

**neurofe computes `g * ( sum_k w_jk E_k(delayed) - d_j E_j(t) )`** -- no outer sigmoid, and no
mean input p at all. So two substantive differences from the published equations (plus a third,
flagged as uncertain: the paper couples `x_k1`, which by its own eq. 5 is the *derivative* of the
excitatory PSP, where neurofe couples the PSP; that may be a notation slip in the paper).

**This matters because almost the entire N2.5/N2.6 investigation concerned a failure mode the
paper's own formulation would have prevented.** "No bounded equilibrium at high g", the U_BOUND
saturation, and the g bias are all consequences of an *unbounded* coupling term; with an outer
sigmoid, `g*conn` cannot exceed `g*e0` and the coupling pathway would never approach the 500-unit
clip. Relatedly, the "no mean drive, so every node sits in the quiet near-linear state" problem
that motivated this whole line of work (`docs/background_drive_note.txt`) is a neurofe-vs-paper
gap, not a property of the published model -- which has p and estimates it. And the bounded
rate-based couplings we built as a *fix* are structurally closer to the published specification
than neurofe's raw Laplacian is; they differ from it mainly in where the sigmoid sits (per source
for ours, on the summed input for theirs).

**Caveat on the strength of this claim:** `syn_brain/external/pytepfit` vendors only data, no
source, so this is a code-vs-PAPER comparison. It is entirely possible that PyTepFit's own code
also omits the sigmoid and that neurofe is a faithful port of the code rather than of the
equations. That distinction changes how we describe it and should be settled by fetching the
PyTepFit repository.

**Decision: stopping to ask, per CLAUDE.md condition 2** ("the existing framework's code
contradicts a paper description in a way that changes what we are testing"). The specific
question is what the planned Laplacian "published pipeline reference arm" should be a reference
*for*: neurofe's as-shipped coupling (what the team's code does and what Phase 1 failed with), or
the papers' sigmoid-wrapped coupling (what the publications claim). My recommendation is the
as-shipped form -- the critique target is the pipeline as used -- but labelled as such, with the
discrepancy reported as a finding in its own right. Also open: whether to add the mean input p,
which the published model has and ours does not. **Not starting the reference arm until this is
settled, because the answer determines what it measures.** Nothing in `core/` was changed by this
review; the centred-coupling arm launched at 09:41 is still running.

## 2026-11-27 - Centred-coupling training arm: the Fisher advantage does not transfer (CRB-good-but-backprop-bad, again)

8 teachers at their own gradient-viable g (100-400), 8 restarts, 300 iterations, corrected
simulator, lowest-training-loss selected. Full table in `docs/network_study_plan.txt`
("N2.6c CENTRED-COUPLING TRAINING ARM").

**Every parameter lands 10-41x above its Fisher bound.** Median |error| vs CRB at g=200:
a 1.2% (13x), b 11.3% (33x), g 22.2% (41x), c1 19.4% (15x), c2 20.0% (25x), c3 8.2% (16x),
c4 15.3% (10x), mu 19.1% (40x), k 1.1% (13x); c1*c2 21.3%, c3*c4 11.8%. Train/held-out rel.
RMSE 0.076 / 0.061.

**The centred coupling's predicted advantage does not materialise.** N2.6b selected it because
its CRB at an attainable operating point beat the Laplacian 5-10x on the loop gains (c1 1.3%,
c2 0.8%). Trained, it gives c1 19.4% and c2 20.0% -- 15-25x worse than predicted. **So the
Fisher-based ranking of coupling forms cannot be trusted to predict trained performance, which
undercuts the basis on which that selection was made.** This is the study's recurring theme
arriving at the one place it most matters.

Against the pre-registered criteria (median |error| <20% for k, a, c3*c4; mu positive progress):
a, k and c3*c4 pass. But mu's progress is negative for 3 of 8 teachers (-1.36, -26.76, -1.85) --
it moved away from truth. This is the same shape as the first Laplacian gate: the three named
headline numbers pass while the parameters the study actually cares about do not.

**Convergence remains the binding constraint.** Best-restart losses span 4.0e-5 to 1.2e-2; four
teachers reach <2e-3 and four stall around 1e-2, and those four dominate every median. Restart
spread is still enormous (t1: best 1.9e-3 vs median 2.3e-1 across its own 8 restarts, 120x), so
8 restarts may still be too few.

**Decision: do not start the Laplacian reference arm yet**, despite this result making a trained
comparison *more* necessary (couplings can no longer be ranked by CRB). The blocker is the
separate finding in `docs/coupling_in_the_literature.txt`: neurofe's coupling does not match the
equations in Momi 2023, so what the reference arm should implement is a question for William, not
a default. Running ~10.5 h before that is settled risks measuring the wrong thing.

## 2026-11-28 - Batched fitting: ~5.6x throughput for bit-equivalent results

The network runs were costing ~10.5 h each (8 teachers x 8 restarts x 300 iterations) and the
queue still holds the Laplacian reference arm, the mismatch re-run, tier S2, 20 nodes and the
network posterior. Profiled it rather than accepting the cost.

**The runs are dispatch-bound, not compute-bound.** Each Adam iteration forward-simulates 14,000
sequential Euler steps on a 12x10x1 tensor (960 bytes) and backprops through 6,000 of them. The
arithmetic per step is ~2,400 FLOPs (~0.2 us); PyTorch's per-op dispatch is ~5-20 us. Measured:
widening the batch from 12 to 96 conditions costs 8.10 s -> 11.49 s per iteration, i.e. **8x the
work for 1.4x the wall-clock (5.6x more throughput)**. Shortening the simulation barely helps by
comparison (1000 ms of warm-up removed: 8.12 s -> 6.00 s), because the differentiated portion
dominates. Running 8 separate processes on 8 cores also inflated per-iteration time from 8 s to
~15 s through memory-bandwidth contention.

**Change:** `core/diffsim.py` accepts per-row parameters (a 1-D tensor of length B becomes
(B,1,1)), including per-row `mu`, which makes the delay tensors (B,N,N); `core/fitting.fit` takes
`n_fits`, laying teachers out teacher-major, normalising each fit's loss separately and summing
before one backward. The fits share no parameters, so the gradient of the sum is each fit's own
gradient and Adam's per-element moments evolve independently -- batching is a pure speedup, not an
approximation. Verified: 3 fits x 12 iterations, separate 302.3 s vs batched 104.8 s (2.88x at
only 3 fits), with `max |z_separate - z_batched| = 6.1e-16`.

**One honest caveat, chased rather than papered over.** The batched forward is not bit-exact
against separate runs: a 0-dim parameter and a (B,1,1) one take different multiply kernels and
round differently. Before accepting it I checked it is round-off and not a bug: the gap is a
CONSTANT 3.55e-15 absolute from 1,100 to 20,000 Euler steps (a real error would grow with
integration length), and it is unchanged with `integer_delays=True` and with identical mu on every
row, so it is not the new delay indexing. The test asserts atol 1e-12 -- three orders above the
observed floor, and ~11 orders tighter than the self-term-hold bug that file exists to catch
(0.36 relative). Two new tests cover the batched run and the batched fit; all 10 pass.

Expected effect: the ~10.5 h arm becomes ~2 h. More importantly, restart count stops being a
budget decision -- the 2026-11-27 centred arm showed 8 restarts may still be too few (one teacher's
best restart was 120x better than its own median), and 20 restarts was previously unaffordable.

## 2026-11-28 - The late-window generalization failure is mostly the COST FUNCTION, not missing information

William's goal is clinical prediction, not publication, and a reviewer suggested the hold-out
failures might be an artifact of a cost function that cannot optimise the later response. Tested
it from the saved Jacobians -- no new simulation (`scripts/late_window_information.py`).

**The late window carries nearly all the loop-gain information, and the loss almost ignores it.**
CRB by window (10 nodes, 8 sites x 3 amplitudes, nominal teacher; the whole-window row reproduces
`identifiability.py`'s own output exactly, so the pipeline is self-consistent):

```
window              a       b       g      c1      c2      c3      c4      mu       k
whole (100-400)  0.09%   0.62%   1.3%    6.9%    7.7%    1.2%    2.9%   0.11%   0.09%
early (100-170)  0.15%    12%    4.7%     43%     24%     30%     59%   0.45%   0.09%
late  (170-400)  0.41%   0.69%   1.4%    7.4%    8.9%    1.3%    3.3%   0.12%   0.91%
```

The late window alone is nearly as informative as the whole recording for c1-c4; the early window
alone is 6-20x worse. But in a plain MSE loss the early window takes **92.9%** of the squared-error
budget and the late window **7.1%** -- 43x less per sample despite 3.3x more samples. **The loss is
dominated by the window carrying the least information and nearly ignores the one carrying the
most.**

**Analytic hold-out** (CRB propagated through the late-window Jacobian = the best any unbiased
estimator could do): fitting the whole window supports **0.70%** late-window prediction error
against 5-30% observed in trained models; fitting the early window only supports **10.98%** against
46-91% observed. So the generalization failure is substantially ESTIMATION, not information, and
the loss weighting is the prime suspect. The reviewer's hypothesis is supported.

Two honest caveats. The 5-30%/46-91% figures come from the single-node study while this analysis is
the 10-node network, so the comparison is indicative, not exact; the single-node version should be
done through its own pipeline. I attempted a quick single-node check by hand-loading
`results/single_node_tms/jacobian.npz` and got CRBs ~1000x smaller than the draft's vetted numbers
-- almost certainly a readout-gain/units error on my part -- so those numbers are NOT reported.

**Consequences, given the clinical goal.** Identifiability largely stops being the right tool:
sloppiness is fatal for interpretation and often harmless for prediction. Selection on validation
data and ensemble averaging, both previously rejected as "cheating" when measuring parameter
recovery, become correct standard practice for a predictor. Coupling form drops in priority,
because its importance rested on wrong-form-implies-wrong-E/I, which only matters if parameters are
interpreted.

**Decision: draft a generalization benchmark rather than continue the coupling comparison.** Design
in `docs/generalization_benchmark.txt`, pending William's approval of the objective. Recommends
held-out SITE as the primary metric (the clinical question, and where the published method fails on
real data at r = 0.08-0.18); races loss weighting x selection rule first, demotes coupling, and
requires an untrained baseline and a non-mechanistic interpolation baseline so the table is
interpretable at all. Also records the benchmark's own limit: in a matched teacher-student setup
the model form is right by construction, so this measures optimisation quality, and the decisive
clinical test is real data -- which this goal promotes from a late paper section to the main event.

## 2026-11-29 - Benchmark round 1: the cost-function hypothesis is disconfirmed because the failure it explains no longer exists

Raced plain MSE against a per-window-normalised loss: 8 teachers, Laplacian at each teacher's own
drawn g, corrected simulator, 4 sites x 3 amplitudes training, held-out = the 4 never-stimulated
sites, 4 restarts, best-of-4 by training loss. Full table in `docs/generalization_benchmark.txt`.

**Plain MSE already reaches the information floor.** Median held-out error 0.11% [0.08-5.46] and
median held-out LATE-window error 0.40% [0.25-10.0], against the analytic best-possible 0.70%.
There is nothing for a better loss to recover, and per_window is about **2x WORSE** on every
metric (held-out 0.23%, late 0.76%) -- up-weighting the low-amplitude late window costs fit on the
window carrying the signal and buys no information.

**So the hypothesis is disconfirmed here, though the mechanism was real and worth testing.** The
43x per-sample weighting against the late window is genuine; it simply is not binding in a
configuration that has no late-window failure. **Scope limit, stated plainly: the 5-30% and 46-91%
figures that motivated the hypothesis come from the SINGLE-NODE study and from network runs made
BEFORE the simulator fix. This round tested the corrected 10-node network, so the hypothesis
remains UNTESTED where the original observation lives.**

**The network generalization failure was mostly the simulator bug.** The same 8 teachers and split
under the pre-fix simulator gave train/held-out 0.133/0.102; corrected, 0.0011/0.0011 -- ~100x
better. That run also used `--amp-scale-by-k` and 8 restarts, so the fix is the leading but not
sole explanation; still, the self-term hold was making the optimisation far harder, not merely
biasing g. This is a strong retrospective validation of the 2026-11-27 audit.

**Prediction and parameters have fully separated** -- the cleanest demonstration in the study, now
at network scale with a correct simulator. Teacher 4: held-out 0.12% with c1*c2 off +29.3%.
Teacher 5: 0.08% with c1*c2 +21.6%. Teacher 7: 0.73% with c1*c2 -29.6% and c3*c4 +24.6%. Median
|c1*c2| error 10.4% against median held-out error 0.11%. **For the clinical goal this is good
news: the non-identifiability that destroys mechanistic interpretation costs almost nothing in
prediction.** For reading fitted loop gains as biology it is the opposite.

Two further results that save compute: **selection rule has no headroom** (lowest-training-loss and
the unachievable lowest-held-out oracle give nearly identical numbers), and **spread still matters**
(2 of 8 teachers fail -- t3 held-out 5.5% with g -28%, t2 1.8% with g -17% -- behind a 0.11%
median).

**Decision: cancel the remaining benchmark axes (selection, restarts, coupling-by-prediction).**
The benchmark has saturated: when the matched model predicts held-out sites to 0.1%, pipeline
comparisons measure noise against a ceiling. It did its job -- it showed the pipeline is not the
problem. The only informative directions left are those where the model is NOT exactly right:
misspecification (teacher != student) and real data. Under the clinical goal that makes the
real-data hold-out the main event, and this result strengthens it, because synthetic matched
conditions can no longer distinguish a good pipeline from a bad one.

---

## 2026-11-30 -- node1v2 study: the g failure is the optimiser, not identifiability

Branch `node1v2_study`. Plan `docs/node1v2_study_plan.txt`, report
`paper/node1v2/report.pdf`, figures `scripts/node1v2_figures.py`.

**Why restart at two nodes.** The network record had accumulated a chain of conclusions that were
later overturned, because the self-term hold bug was present for most of it. Rather than add
another layer of analysis on top of a contested base, this restarts at the smallest system in
which coupling exists at all. Every contested phenomenon -- coupling blow-up, g bias, the fake
instability -- involves coupling, so 1-vs-2 nodes isolates "what does ONE connection change?"
with nothing else moving. Real anatomy throughout (Schaefer parcels 0 and 199, true tract length
164.8 mm, true leadfield columns); the 1-node arm is the SAME parcel with the partner removed.

**Decision: keep the two "Euler step" issues permanently separate in all future writing.** They
were conflated and that is a main source of confusion in the record. Issue A (sample-and-hold of
the instantaneous coupling self term) was a bug in our differentiable simulator, now fixed and
reproducible on demand via the explicit `selfterm_hold=True` ablation flag -- so demonstrating it
never requires a second implementation of the simulator again. Issue B (explicit-Euler
anti-damping proportional to dt) is not a bug and, measured here, is not active at these settings
(dt 0.1 vs 0.01 ms agree to 1-3%).

**Why the bug survived weeks of experiments: the input clip hid it.** With the clip off the held
scheme is 26.7x the correct one at g=500; with the clip on, the largest difference anywhere in
the g sweep is 0.028 uV. It was invisible in the observable. The root cause was the absence of
any test for diffsim.py while simulator.py was pinned to neurofe; `tests/test_diffsim.py` now
closes that gap.

**One connection is worth a lot of identifiability.** CRB improves on EVERY shared parameter
(c2 9x, c3 13x, c4 10x) and takes g and mu from identically-zero Jacobian columns -- unmeasurable
in principle -- to 0.75% and 0.040%.

**THE RESULT: poor recovery of g is an OPTIMISATION failure, not an information limit.** Despite
that CRB, two-node fits land at 42% median error on g, and fitting two nodes is 233x harder than
fitting one (median final loss 4.7e-3 vs 2.0e-5) on noise-free data. Per subject the error on g
tracks the final training loss, and the single subject whose fit converged recovered g to 0.8%.
Noise-free, nine parameters, CRB 0.75% -- the information is there and Adam does not reach it.
**This reframes the network-scale record: results read as telling us what EEG can reveal about
coupling may be telling us about the optimiser instead.** Before any further identifiability
conclusion at scale, fix the optimiser -- initialisation, schedule, restarts, parameterisation.

**Held-out error tracks g, not the loop gains** (Spearman +0.89 for g; +0.09 for c1, +0.26 for
c2/c3; n=6, indicative only). This explains the 10-node finding recorded above that predictions
were accurate to 0.12% while c1*c2 was 29% off: the loop gains compensate for one another so
their error is nearly free in prediction, whereas an error in g shows up directly in the output.
Same split verdict as before -- benign for the clinical goal, fatal for mechanistic read-out.
Extrapolating 1.5x beyond the training amplitudes costs essentially nothing (10.5% -> 10.3%).

**Adversarial checks (CLAUDE.md requirement).** Risk 2 -- that the one converged subject merely
started near the answer, since all fits initialise at nominal -- is REFUTED in the opposite
direction: that subject started furthest from the truth of all six (true g 91% above nominal),
and starting distance is uncorrelated with final error (rho -0.14). Risk 1 (iteration budget) is
running as E3c with its decision rule fixed in advance.

**Decision: reduced design for E3c, per the compute-budget rule.** The first version ran 3000
iterations and compared endpoints: ~9 h at the measured 10.8 s/iteration, over budget, and an
endpoint cannot distinguish "still descending" from "stalled". `core.fitting.fit` records z every
iteration, so E3c instead runs 1000 iterations (~2.3 h) and keeps the trajectory; the answer is
read off the curve.

**Deliberately NOT done here**, to avoid reintroducing the confound this study exists to remove:
no new simulator, no coupling-form comparison. The coupling-form question from 2026-11-28
(neurofe's coupling does not match the equations of the papers it implements -- missing outer
sigmoid, missing mean input p; see `docs/coupling_in_the_literature.txt`) remains OPEN and still
needs William's ruling.

## 2026-12-01 -- node1v2 E3c read-out: the two-node fits have STALLED, not run out of iterations

Read from `results/node1v2/e3c_iters.npz` (6 subjects, 1000 Adam iterations, cosine schedule,
trajectory every 10 iterations), against the rule fixed in `scripts/node1v2_iters.py`: flat error
on g from 300 to 1000 means stalled.

**Stalled, so risk 1 is refuted and the "optimiser failure" claim stands.** Per-subject |error on g|
at iteration 100 / 300 / 1000: 2.9/2.0/12.0, 42.4/42.5/42.5, 68.7/69.2/69.1, 23.3/18.9/19.2,
59.2/60.8/61.2, 26.3/42.0/49.1 %. Four of six are frozen from iteration ~100; final losses
(0.9e-3 to 2.4e-2) match E3's 300-iteration losses. None of the five failed subjects converges.
Two subjects get WORSE with more iterations (s0 2->12 %, s5 26->49 %) while their loss is flat or
rising -- the optimiser wanders along a flat valley. Final median |error|: g 45.8 %, c2 63.1 %,
c1 29.3 %, against CRB g 0.75 %.

**Implication:** these are local minima / flat valleys reached from the nominal start, not a
budget problem. Fixes to try are the ones that change WHERE the search goes (multi-start from
prior draws, reparameterising g, a global/derivative-free or amortised estimator), not
"run longer".

## 2026-12-01 -- Optimiser fix step 1a launched: profile of the loss along g (rules fixed before results)

Plan: `docs/toolset_roadmap.txt` step 1. Script: `scripts/optfix_profile.py`, output
`results/optfix/profile_g.npz`. Same 6 teachers, anatomy, protocol, lr and 300 iterations as
node1v2 E3, noise-free and matched as in E3 (deliberately not inverse-crime-safe: this asks
about the SEARCH on E3's exact problem). g is held at 0.3-2.0x truth plus each subject's E3c
stall point; the other 8 parameters are fitted from two starts (nominal, as E3; and truth).
108 fits in one batch, ~35 s/iteration, ~3 h.

**Design choice:** the "truth" start was added so the profile is not itself limited by the
search being diagnosed; P(g) = the lower of the two starts.

**Rule revision before the real run, recorded because it is a threshold change.** The first
rules judged "is the minimum at the true g?", but noise-free + matched makes P(1.0x) = 0
exactly, so that test was passed by construction and the "our claim is wrong" outcome could
never fire -- found in a 2-iteration smoke test, before any real result. Replaced with a
noise-referenced threshold: a loss difference counts only if a likelihood-ratio test at the
E2/CRB noise level (sigma 0.42 uV) would detect it, THR = 3.84 sigma^2/(N ms(y)). Verdicts:
C (claim wrong) if 0.85x or 1.15x is under THR; A (separate valley -> multi-start/global
search) if there is a local minimum at the stall point; B (no barrier along g -> staged
fitting/conditioning) if P falls from the stall point to the truth; a 1.5x tolerance on
"rises" because each profile point is itself an imperfect fit. Majority of >= 4 of 6 decides.

## 2026-12-01 -- Step 1a result: the profile could not be measured, because Adam does not DESCEND -- it is neither trapped nor blocked

`results/optfix/profile_g.npz`, log `logs/optfix_profile_run.out` (10,423 s).

**Pre-registered verdict: SPLIT (A 3, B 1, A* 2, C 0).** Reported as such, but it should not be
acted on: the rules assumed each profile point is a converged conditional fit, and that
precondition failed. The profile is jagged far beyond any plausible landscape (subject 0: 2.6e-4
at 1.12x, 1.5e-2 at 1.15x -- 60x for 3% in g), and the two starts often disagree by 10-100x at
the same g. The A verdicts come from points where one start happened to land well.

**What 1a did establish, and it is more useful than the planned answer:**
1. **Adam makes the loss WORSE.** Truth-start fits at 0.85x/1.15x g: in 4 of 12 the lowest loss
   of the whole run is iteration 0; 9 of 12 end above their own best (subject 3 at 1.15x:
   6.2e-2 at iteration 1, 1.6e-1 at the end). E3c already showed this (subject 0's loss rose
   from iteration 300 to 1000). An optimiser that cannot descend from the best possible start
   is not caught in a basin -- its steps are wrong.
2. **The sloppy parameters run away.** From the truth with g only 15% off, c2 ends +1299%
   (subject 3) and +766% (subject 5), c1 -80%. Adam scales every parameter's step to roughly
   the same size regardless of curvature, so poorly-determined directions move as fast as
   well-determined ones; on this problem that throws the fit into distant, nonlinear regions.
3. **Not specific to g.** With g held at its TRUE value, the nominal-start fit of the other 8
   ends above the noise threshold for 5 of 6 subjects (up to 0.23 relative loss).
4. **Outcome C (claim wrong) not supported** -- every P at 0.85x/1.15x is 20-3000x above THR --
   but strictly P is an upper bound from imperfect fits, so this is supporting, not conclusive.

**Decision: replace the planned 1b (multi-start) / 1c (CMA-ES) order.** Restarting an optimiser
that does not descend buys little. The problem is a 9-parameter nonlinear least-squares fit with
strongly unequal curvature -- the textbook case for Gauss-Newton / Levenberg-Marquardt
(`scipy.optimize.least_squares`), which scales each step by the curvature. Its Jacobian costs
one BATCHED forward pass (10 perturbed parameter sets as rows), which the dispatch-bound
simulator makes nearly free. Next: (1b') race LM vs Adam lr 0.03 vs Adam lr 0.003 on E3's 6
subjects, g free, nominal start, plus the trivial fix of returning the best iterate rather than
the last; (1a') re-run the profile with LM as the inner fit, so the A/B question can actually be
answered. Gate (unchanged): >= 5 of 6 with |g error| <= 5% and loss <= 1e-4.

### 2026-11-30 (same day, later) -- E3c/E3d resolve it: identifiable but not findable

**E3c: not the iteration budget.** Median |err g| is flat at 42.4% -> 45.8% from iteration 300
to 1000, against a rule fixed beforehand that required a 2x drop to withdraw the claim. The
trajectory shows the mechanism: subject t0 reaches <1% on g by iteration ~60 and then drifts
steadily back out to 12% while its loss barely moves.

**Flaw in E3c, declared rather than buried.** The cosine LR schedule is tied to the total
iteration count, so the 300- and 1000-iteration runs are not nested -- at iteration 300 the
1000-run is at 16x the learning rate. The within-run trajectory test is valid; the cross-run
endpoint comparison is not. **That sensitivity is itself the finding: the recovered value of g
depends on the iteration budget chosen, through the schedule.** An estimate that moves when an
optimiser hyper-parameter moves is not being pinned down by the data.

**E3d: not the optimiser class either.** The Fisher IS the Gauss-Newton Hessian, and its
condition number is 2.4e6 for two nodes against 2.5e5 for one. A good CRB says the information
is present; it says nothing about how hard it is to extract. Preconditioned, bounded
trust-region least-squares takes g from 42.2% to 10.3% -- a 4x improvement, but the
pre-registered rule was 5% (fixable) / 20% (not), so this is **partial and is reported
unrounded** -- while making six of the other eight parameters worse.

**THE RESULT: no optimiser tried converges at all.** The targets are noise-free and the student
is the same equations as the teacher, so the global optimum sits at residual exactly 0 and is
reachable by construction (verified for all six subjects). Every method halts between 5e-4 and
1.4e-2. Two subjects terminated on scipy's own ftol/xtol criteria at residuals of 5.6e-3 and
7.9e-3 -- converged, to points that are provably not the optimum. Those are local minima.
And Adam fits the data ~28x BETTER than either trust-region arm while recovering g 4x WORSE, so
fit quality and parameter accuracy move in opposite directions across optimisers.

**Decision: the open question is the SEARCH, not the estimator.** The 0.75% CRB describes
curvature in a neighbourhood of the truth that no optimiser in this study ever enters. Not
iteration count (E3c), not optimiser class (E3d) -- what is left is initialisation, multi-start
and global methods. **The restart/ensemble machinery built earlier now looks like the main event
rather than a workaround, and it should be judged on whether it reaches residuals near zero,
which is a far sharper test than any parameter-error threshold.** This also means every earlier
"identifiability" conclusion in this project that rested on a converged-looking fit needs
rereading as a statement about search, not information.

**Process note.** E3d's own first run capped max_nfev at 60 and every subject hit the cap, so it
compared two unconverged runs -- the same flaw E3c had just corrected. Re-run at 400 with
termination status recorded. Separately, Adam's stored loss is normalised by fitting.py while
the trust-region mse is raw; comparing them directly would have been wrong, so Adam's raw
residual is recomputed in e3d_compare.npz.

### 2026-12-11 -- FINAL: the two-node system was pathological; scale reverses the pessimism

**The headline reversal.** Every negative conclusion in this line of work was measured at N=2.
Repeating it at N=10 -- same 16 teachers, same 9 GLOBAL parameters, draw_teacher bit-identical
at both scales so only the network changes -- improves every parameter and improves held-out
prediction 16x (18.74% -> 1.19%). **g, the parameter behind the entire
"CRB-good-but-backprop-bad" thread, goes from 44.7% to 1.6% median error.** The mechanism is the
one E2 established at a single connection: each extra node returns another delayed echo and
every echo adds information. We were studying the hardest case and mistaking it for the general
one. Any earlier conclusion in this project stated without an N qualifier should be re-read.

**Verdict (pre-registered).** WIN required >=2 params IDENTIFIED in the realistic arm AND that
arm GENERALIZING. On core_nominal at N=10, fresh cohort (seeds 200-215, used for no design
choice), ungated: a 1.5%/18.8%, mu 0.9%/4.2%, k 0.8%/10.8% -- three IDENTIFIED -- but held-out
17.3%, so **PARTIAL WIN**, reported unrounded.

**Declared design error in that plan.** It tied the verdict to core_nominal because core_oracle
is handed the truth. But the `full` arm (all 9 fitted freely from nominal) is handed nothing
either -- equally realistic, and better: at N=10 it identifies a and k ungated and GENERALIZES
at 1.19%; gated (15/16 accepted, so the gate does almost nothing) it identifies a, mu, k and
generalizes at 1.15%. Flagged rather than silently switching arms.

**Fit everything; interpret little.** Pinning the unidentifiable parameters at nominal gives the
same three identified parameters but destroys generalization (17% vs 1.2%), because it leaves an
irreducible misspecification floor. Free nuisance absorbs the mismatch even though its own
fitted values are meaningless.

**LOCALISATION -- the limit is the coil, not the model.** With one stimulation site, k is
STRUCTURALLY unmeasurable at all 9 unstimulated nodes (stimulus mask zero => identically zero
Jacobian column; no optimiser or prior can manufacture information that is absent), and the
a@3-vs-a@7 contrast is bounded at 18.8%. Stimulating THREE sites takes k@3, k@7 from inf to
0.194%, 0.298% and sharpens the a contrast 50x to 0.373%. The global bound improves only 3.3x
over the same 3x more recording, so this is illumination, not data volume. **A regional read-out
is reachable, but it is a multi-site PROTOCOL DESIGN problem, not a fitting problem -- and it is
testable before collecting anything by computing this bound for a proposed montage.**

**Corrections made to my own earlier claims this session** (all independently re-verified):
 - "fits are bimodal, converge to machine precision or fail" -- WRONG. core_full's losses are a
   smooth ~3-decade continuum; its best fit is 11 orders ABOVE machine precision. Only the
   oracle arm (handed the truth) has a genuine exact-convergence cluster.
 - "3-5 local minima along mu" -- WRONG, a pure grid artifact: 3 minima at 13 grid points, 4 at
   25, 77 at 201.
 - "the mechanism is echo misalignment" -- WRONG by ~60x. Minima spacing is 1.26 ms of delay;
   the evoked response period is 75 ms. The real cause: the delay history buffer is 1 ms and is
   read by LINEAR interpolation, which is kinked at every integer crossing, so sweeping mu drags
   the gradient across those kinks. Smoothed, the mu landscape has ZERO interior local minima --
   a single bowl with its minimum exactly at the truth. integer_delays=True removes the ripple
   but makes the loss piecewise constant (73/80 adjacent mu values bit-identical), i.e. no
   gradient. The fix is smoother (cubic) delay interpolation. This is a simulator-level defect
   in the same family as the 2026-11-27 sample-and-hold bug -- both from the 1 ms delay buffer.
 - GATE=1.5e-2 was NOT pre-registered as claimed: its value is the median final loss of the very
   confirmatory cohort it then selects on. It does survive its first out-of-sample test for
   parameter accuracy (fresh cohort: 3 identified), but it never fixes generalization at N=2,
   and in-sample gated numbers should not have been quoted as results.
 - The per-node CRB guard catches only EXACTLY zero sensitivity; columns at ~1e-13 of the
   largest are float64 round-off and pinv turns them into absurdly SMALL bounds (k@6 reads
   7e-07%, i.e. "perfectly determined"). Figures now apply the guard on a RELATIVE scale.

**mu-initialisation** (1-D scan before fitting, no truth used) lands 4.6x closer than nominal and
at N=2 converts 1 identified parameter into 3 (a, mu, k) ungated, held-out 18.7% -> 13.0%. At
N=10 it is roughly neutral -- it is a fix for the small-network pathology, not needed at scale.

**Still open, still William's call:** the coupling-form question (neurofe's coupling does not
match the equations of the papers it implements).

### 2026-12-11 -- COUPLING: measured both instead of choosing. Keep the Laplacian, for now.

Resolves the 2026-11-27 open question (neurofe's coupling does not match the equations of the
papers it implements). Plan + thresholds fixed before running: docs/coupling_comparison_plan.txt.

**Three prerequisites, each of which would have invalidated a blind choice.**
 1. Momi 2023 eq. 11 -- S(sum_{k!=j} w_jk E_k(t-tau)), sigmoid OUTERMOST, no self term -- was
    never implemented. It is NOT `non_diffusive` (sigmoid inside the sum): S(sum) != sum(S).
    Added as coupling_mode="momi"; the four pre-existing modes verified BIT-IDENTICAL.
 2. g is not the same physical quantity across forms (Laplacian coupling is a potential, momi's
    is a firing rate). At nominal g=1000 with the clip off, momi's coupling is pinned at exactly
    vmax=5.0000, ptp 0.0000 -- saturated to a DC drive that baseline correction removes, giving
    g a ~1e-11 gradient. A shared-g comparison would have "shown" the paper's model is unusable.
    Every form is calibrated to its own g*.
 3. My first g* criterion was wrong: an unconstrained argmax of sensitivity CHASES DIVERGENCE.
    It picked g*=3000 for the Laplacian (not finite with the clip off) and reported CRB(a)=0.001%
    as a result. g* is now the argmax over clip-off-stable operating points.

**C2, information available (N=10, each form at its own g*).** Laplacian g*=30, cond 2.4e3,
6/9 params with CRB<=10%. Momi g*=100, cond 1.0e4, **9/9**. Momi resolves c1-c4
(4.6/5.7/1.6/6.9%) where the Laplacian cannot (12.1/11.8%), because the Laplacian is LINEAR in E
so the c1*c2 / c3*c4 product degeneracy is exact there -- the one structural non-identifiability
in this project that no optimiser could have touched. A nonlinearity outside the sum breaks it.

**C3, what the fits deliver (teacher-form x student-form, 16 teachers).**
    lap->lap   3 identified (a,mu,k)  held-out  4.1%  loss 7.6e-05
    momi->momi 1 identified (k)       held-out 30.5%  loss 4.0e-03
    lap->momi  1 identified (k)       held-out 43.5%
    momi->lap  2 identified (a,k)     held-out 48.2%

**Verdicts, pre-registered.**
 1. ROBUST TO FORM (median<=10% AND worst<=25% in ALL FOUR cells): **only k** (4/4). a 2/4,
    mu 1/4, b and c1-c4 never. **k is the only parameter reportable without knowing the form.**
 2. PREDICTION SURVIVES MISSPECIFICATION (<=3x matched): FAILS if truth is Laplacian and you
    assume momi (4.1% -> 43.5%, 10.6x); passes the other way (1.6x), though partly because the
    matched momi cell is already poor.
 3. PREFERRED (must win both when right and when wrong): **the Laplacian** -- 3 vs 1 identified
    when correct, 2 vs 1 when it is the wrong assumption.

**The tension, and why the verdict is provisional.** C2 and C3 point opposite ways: momi has MORE
information (9/9 vs 6/9) and delivers FEWER answers (1 vs 3, 7x worse held-out). The explanation
is this project's recurring theme -- momi is 4x worse conditioned and its matched fits converge
52x worse (4.0e-3 vs 7.6e-5). The information is there and the search does not reach it, exactly
as found for g at N=2. So "momi is worse" may be a statement about our optimiser, not the
coupling. **Decision: keep the Laplacian as the working default (it wins every test as run), and
treat momi's form as the open opportunity to re-test as soon as the search problem is addressed.**
Choosing momi now on the strength of its bound would repeat this project's central mistake:
trusting a Cramer-Rao bound as though it were an achievable accuracy.

### 2026-12-11 -- LOCALISATION: identifiability follows the COIL, not the connectome

Montage tool (scripts/montage.py) + effective radius (scripts/effective_radius.py,
radius_summary.py). N=100, parameter a, Schaefer-200 sub-network, real leadfield.

**The structural shortcut that makes this cheap.** A region parameter is shared by its member
nodes, so by the chain rule its Jacobian column is the SUM of the member columns (verified to
1e-7 in pernode_crb.py). One per-node Jacobian per montage therefore scores EVERY candidate
partition for free. "How many regions?" is not a modelling choice -- it is a measurement, and it
is the same question as "where do we stimulate".

**Effective radius, 10 sites spanning SC degree 0.137-1.229 (9x).**
    peak sensitivity is at the STIMULATED parcel in 10/10 sites -- no exceptions
    nodes retaining >=10% of peak: min 1, median 1, max 3
So one coil position buys roughly ONE resolvable region. Not a neighbourhood -- the parcel under
the coil.

**The hub hypothesis is REFUTED, and inverted.** spearman(SC degree, best off-site sensitivity)
= -0.50; higher-degree sites are WORSE off-site, not better. Higher degree does spread the tiny
residual sensitivity slightly more evenly (more nodes above 1%, rho +0.31) but nothing ever
reaches the 10% bar.

**The decisive dissociation.** The apparent exception (site 27: a node at 69% of peak) is NOT
network propagation -- that node sits INSIDE the Gaussian stimulus spot and receives 22% of the
direct drive. Site 63 settles it with matched connectivity: node 71 (SC 0.023, 24% of direct
drive) reaches 17.6% of peak, while node 61 (SC 0.023 -- identical -- but ~0 direct drive)
reaches only 2.2%. Same connectivity, 8x less sensitivity, because it is outside the spot.
**Identifiability follows the stimulus field, essentially not the connectome.**

CONSEQUENCE FOR PROTOCOL DESIGN: montage selection is SPATIAL COVERAGE, not clever
connectivity-based hub targeting. Targeting ~10 regions means ~10 well-separated coil positions;
no partition can manufacture information a coil position does not deliver.

**Resolvability vs number of sites (N=100, regions resolvable at CRB<=10%, fisher partition):**
    1 site -> 2 regions      4 sites -> 8 regions (at 20-region granularity)
    2 sites -> 3 regions     8 sites -> 15 regions
Roughly 1-2 regions per site, consistent with the radius result, and NOT accelerating.

**The data-driven partition beats the anatomical one.** Clustering the confusability matrix
|corr(J_i, J_j)| -- nodes whose Jacobian columns are correlated are indistinguishable FROM THE
SENSORS -- gives median CRB 2.3% at a 2-region split where spatial clustering gives 134%.

**CAVEAT.** The radius is set by anatomy.site_weights' Gaussian spot (sigma = 10 mm). The
transferable claim is "the effective radius is the stimulus spot radius"; the specific 10 mm is
a modelling assumption and a different TMS field model would rescale it. Also still CRB, so it
bounds what is worth attempting, not what a fit will achieve.

### 2026-12-12 -- PER-REGION FITTING WORKS: 5/5 regions recovered to 0.1%

scripts/per_region_fit.py. N=50, 5 spatially-contiguous regions, 5 stimulation sites (one per
region, matching the ~1-region-per-site exchange rate the montage study measured). Fitted:
per-region `a` (5 values) + the 8 remaining GLOBAL parameters = 13. 8 teachers, 300 Adam
iterations, noise-free. Threshold fixed before running: a region is IDENTIFIED at median <=10%
AND worst <=25%; the arm succeeds only at >=2 regions identified.

    region (nodes, site)   regional arm        global-a control
    0 (10, 43)             0.1% / 0.2%  ID     8.3% / 17.0%  ID
    1 ( 9, 33)             0.0% / 0.2%  ID    13.5% / 69.5%  -
    2 (17, 20)             0.0% / 0.2%  ID    17.1% / 27.9%  -
    3 ( 9, 21)             0.1% / 0.2%  ID    10.7% / 39.8%  -
    4 ( 5, 35)             0.1% / 0.2%  ID    16.7% / 25.8%  -
    regions IDENTIFIED      5/5 SUCCESS        1/5 FAIL
    final loss median      6.90e-06           3.34e-02   (4800x worse)

**This is the first unambiguous SUCCESS in the project.** Every region recovers to 0.0-0.1%
median with 0.2% WORST across all 8 subjects -- no straggler, which is the failure mode that
killed every earlier gate (medians passing while a third of subjects failed).

**The control is load-bearing.** If the data carried no regional information a single global `a`
would have fitted fine; instead it is 4800x worse. So the regional structure is real and
detectable, not an artifact of giving the fit more parameters.

**Region SIZE does not matter; having a coil on it does.** Region 4 (5 nodes) recovers as well
as region 2 (17 nodes). That is the effective-radius result -- identifiability follows the
stimulus field -- confirmed by FITTING rather than by a Cramer-Rao bound, which is the step this
project has repeatedly found to be the one that fails.

**CAVEATS, and they are not small.** This is the best possible case: noise-free, student = the
same equations as the teacher (an inverse crime by CLAUDE.md's definition), and one dedicated
coil per region. It establishes that per-region `a` is identifiable AND findable when each
region is directly stimulated -- the open question -- but NOT that it survives measurement noise,
model misspecification, or fewer coil positions than regions. Those are the next tests, and the
coupling crossover (2026-12-11) already showed misspecification is where results die.

**Process note.** Two self-inflicted delays worth remembering: a `pkill -f <pattern>` killed my
own timing tests because the bash wrapper's command line contains the heredoc source, and a
wait-loop's `pgrep` matched a stale wrapper that never exits, so completed results sat unread.
Match process patterns tightly.

### 2026-12-12 -- MISSPECIFICATION: ranking survives, intervention prediction inverts

Plan + thresholds fixed beforehand: docs/misspecification_plan.txt. Teacher
non_diffusive_centred (the most physically defensible form we can simulate: per-source bounded
firing rate, non-negative as glutamatergic projections are, no artificial self term), student
laplacian (what neurofe ships and what every earlier result used).

**THE REFRAME.** Every earlier gate demanded ACCURACY. Under misspecification that is close to
hopeless and is also stricter than clinical use needs: a biomarker does not have to be unbiased,
it has to TRACK. So three quantities are now reported separately -- accuracy, signed bias, and
Spearman(fitted, true) across subjects. Tracking is the clinically load-bearing one and this
project had never measured it.

**M1, global parameters (N=10, 16 teachers).**
    par   med|e|   worst    bias     rho      verdict
    a       6.6%   50.9%   -6.3%   +0.96   TRACKS REPORTABLE
    k       1.6%   42.3%   +1.3%   +0.87   TRACKS REPORTABLE
    b,c1,c2,c3,c4,mu: rho +0.58 down to -0.28  -> useless
    USABLE AS BIOMARKER 2/8: a, k. Held-out 76.3% mismatched vs 23.0% matched = 3.3x, so
    PREDICTION SURVIVES *FAILS* against the <=3x bar (narrowly; reported unrounded).
Tracking is nearly untouched by the mismatch (a 0.99->0.96, k 0.89->0.87) while accuracy
doubles in error and prediction collapses. **a and k survive because their information comes
from the LOCAL directly-driven response, not from the coupling term.** Everything that depends
on network dynamics is destroyed. That is a principled rule, not an empirical list.

**M2, regional (N=50, 5 regions, 5 sites).** 0/5 regions IDENTIFIED by accuracy (medians
9.0-14.2%), but the bias is a near-uniform offset (-5.7 to -14.2%) and TRACKING is median
rho +0.95 (min +0.50, pooled +0.89) -> USABLE AS A REGIONAL BIOMARKER. So localisation survives
misspecification in the ranking sense even though no value can be stated.

**THE EXCEPTION, AND IT IS SERIOUS: intervention prediction INVERTS.**
scripts/resection_v2.py. (v1, scripts/virtual_resection.py, was underpowered -- all effects
<=0.09%, so its "NOT USEFUL" verdict was noise-on-noise and is DISCARDED. v2 measures the
echo-window response that only the network produces, and carries a sanity gate: resecting the
stimulated node's strongest partner must move the teacher by >=5% before any ranking is claimed.
It moved it by 7%, so the gate passed and effects are 10-15%.)
    teacher (physical):  8/9 resections DECREASE network activity
    student (laplacian): 9/9 INCREASE it
    sign agreement 1/9, correlation of effects -0.17, Spearman +0.18, top-1 agreement 2/16
**A Laplacian model does not merely under-predict surgical effects -- it predicts the OPPOSITE
DIRECTION.** Mechanism, verified algebraically: the Laplacian coupling is identically
sum_k w_jk (E_k - E_j), i.e. purely DIFFUSIVE -- it transmits only DIFFERENCES (at perfect
synchrony it is 4.4e-16, exactly zero). It therefore acts as a restoring force, and cutting a
connection removes DAMPING, so activity rises. A non-diffusive coupling transmits an absolute
firing rate, so cutting it removes DRIVE and activity falls.

**THE SYNTHESIS (answers William's F=ma question).** A wrong model is useful exactly where the
task's invariant survives. Ranking tolerates a shared bias; counterfactuals do not, because they
depend on the DERIVATIVE wrt the intervention, which is where the diffusive structure bites.
And the sting: **the property that makes the Laplacian the best form for system identification
is the same property that makes it wrong for surgical prediction.** Diffusive coupling is
self-cancelling -> well-conditioned (2.4e3 vs 1.0e4) and easy to fit -> and nearly blind to
disconnection. One cannot be had without the other.

**HOW TO VERIFY ANY OF THIS AGAINST REAL DATA** (no ground truth needed for 1, 3, 4):
 1. TEST-RETEST. We predict a and k are reliable across sessions and g, c1-c4, b, mu are not.
    Fit the same subject twice, ICC per parameter. If g is reliable in real data, we are wrong.
    Cheapest and most diagnostic.
 2. STIMULUS-INTENSITY SCALING -- the only case with genuine ground truth. k is the stimulus
    gain, so fitted k MUST scale with TMS intensity. Real recovery error, measurable on real data.
 3. THE LOSS GATE. Does final training loss predict test-retest agreement?
 4. CROSS-SITE PREDICTION. Fit at one coil position, predict another.
 5. THE RESECTION SIGN TEST -- decisive for the surgery work. Our prediction is specific and
    falsifiable: a Laplacian model should predict the WRONG DIRECTION of post-surgical change.
    If it predicts the right direction on real outcomes, then either cortical coupling is closer
    to diffusive than argued here, or the observable differs from ours. Either way informative.

**CAVEAT.** Every teacher here is one of our own four forms, so this measures the cost of being
wrong WITHIN a space we invented. Nothing here closes the gap to a real cortex. Diffusive
coupling is also genuinely apt for some physics (electrotonic spread, propagation of
perturbations); it is specifically tonic drive and synchronous pathology where it fails.

### 2026-12-12 -- REAL DATA: cortex does not look diffusive. The Laplacian's key assumption fails.

Davide Momi's "Milan CCEPs" (scripts/Import_data_Dave.ipynb, sub-01 downloaded from the Drive
link in that notebook). First contact between this project and real data.

**WHAT THE DATASET IS.** Cortico-cortical evoked potentials: DIRECT intracranial electrical
stimulation in epilepsy patients, not TMS. 36 subjects. For sub-01: 7 runs, each a DIFFERENT
stimulation site, with SIMULTANEOUS sEEG (139 bipolar contacts, all with 3-D coordinates) and
scalp EEG (185 channels), 1 kHz, -300..+700 ms, ~40 trials per run. The stimulated contact is
unambiguous in every run -- largest early response ~1900-2100 uV against a ~33 uV median (~58x).

**WHAT DAVIDE IS DOING.** Canonical peak latencies, SVD of the evoked response into spatial
eigenmodes, trial-wise topography similarity, and AUC split into 10-50 ms vs 50-250 ms. With the
Momi 2025 title ("stimulation mapping excitability recurrence gradients") that is: EARLY = local
excitability, LATE = network recurrence, mapped across cortex. That early/late split is exactly
our local-vs-network decomposition -- we found a and k ride the direct local response and survive
misspecification, while everything coupling-dependent rides the late component and does not.

**WHY THIS DATASET FITS OUR GAPS.** (i) sEEG is near-ground-truth REGIONAL activity, the one
thing we never had -- we could only validate at sensors. (ii) 7 stimulation sites in one subject
satisfies the ~1-region-per-site montage constraint by construction. (iii) Stimulus amplitude is
known and controlled -> the k-scaling test, our only validation with genuine ground truth.
(iv) Surgical cohort -> the resection sign test. (v) CCEP stimulation is focal with an exactly
known site, so the ki mask is nearly a delta rather than our 10 mm Gaussian spot -- localisation
should be BETTER than our estimates, which were partly pessimistic because of that spot.

**THE TEST WE RAN, AND IT IS THE DECISIVE ONE** (scripts/ccep_state_dependence.py).
CCEP measures the input-output relation between two sites, which IS the coupling term. The forms
diverge on how the response at j depends on j's OWN pre-stimulus state:
    diffusive (Laplacian)  response ~ (E_i - E_j)  -> higher pre-stim at j => SMALLER response
    non-diffusive          response ~ S(E_i)       -> no dependence
Pooled over 89 responding contacts across all 7 stimulation sites:
    rho(own pre-stim state at j, response at j)        +0.177
    rho(OTHER contacts' state, response at j)          +0.024     <- global gain confound: absent
    PARTIAL rho(own state | other contacts)            +0.144, positive in 73%, p = 2.7e-07
Confounds handled: regression to the mean (predictor from -300..-200 ms, baseline -50..0 ms, so
independent noise); global trial gain (partial correlation against the other contacts); static
between-contact differences (every correlation is within-contact across trials).

**RESULT: the diffusive prediction is CONTRADICTED IN SIGN.** Cortex shows a state-dependent
GAIN at the receiving site -- a more active target responds MORE -- which is what the receiving
node's own sigmoid does, and the opposite of what a difference-transmitting coupling does.

**WHAT THIS MEANS FOR THE PROJECT.** The Laplacian's defining structural assumption does not
hold in real cortex, at least on this measure. That promotes the resection sign-flip from "an
artifact of our choice of synthetic teacher" to a live concern for any Laplacian-based surgical
prediction. It also means Zheng's stability rationale buys a real numerical benefit at a real
physical cost, and the trade is now measurable rather than arguable.

**CAVEATS.** Single subject. "State" is the pre-stimulus standard deviation, a proxy for the
model's E_j, not the same quantity. CCEP is electrical and focal, not TMS. The bipolar sEEG
montage is itself a spatial derivative. Next: repeat across the other 35 subjects before any of
this is load-bearing, and test the mean (not just the variability) as the state measure.
<!-- merge 2026-12-13: two parallel tracks joined here. The block above continues the
     teacher-student thread (it opens "Acting on the audit above"); the block below is the
     control-tools / subcortex track developed in parallel. Both kept in full. -->
## 2026-11-27 - CDC margins paper archived (William)

William stopped the CDC paper workflow: too narrow for current needs. Main focus stays the
teacher-student system-identification study (cortex / sub-cortex); control work continues as
tools for it. Status, results and a ranked list of the problems it generated (value for the
teacher-student study) are in paper/cdc_margins/ARCHIVE_status_and_problems.txt. The S4
round-2 questions (Q1-Q10) are moot unless the paper is restarted.

## 2026-11-27 - Control tools for the teacher-student study (replacing the CDC paper track)

Implemented syn_brain/control_tools/ + scripts/run_control_tools.py + tests/test_control_tools.py;
plan in docs/control_tools_plan.txt. Tools: T1 simulator check vs neurofe semantics (regression
test fails until diffsim's self-term fix), T2 teacher screen (delay-independent small-gain
certificate + clip-off simulation, rejected teachers re-run at 0.01 ms), T3 identifiable
coordinates, T4 system-ID-centred screened restart starts, T5 D-optimal design + observable
amplitude titration, T6 single-node CRB with tonic drive free, T7 closed-loop identifiability.
recover_clean.py gained --amp-scale and --init-json (default behaviour unchanged).
New local findings while building T2: with neurofe's semantics and the clip off, teacher 4 grows
slowly at 108 Hz under the 0.1 ms Euler step but is stable at 0.01 ms (an Euler-step artifact
neurofe's own step shares); teacher 3 is unstable at both (genuine). The Laplacian teachers are
not certified by the small-gain test (index 1.6-2.9 at 55-110 Hz); the centred rate coupling at
g = 100 is (0.2-0.6). T4 is a hypothesis to A/B test against random restarts.

## 2026-11-27 - Public fMRI for validating the sub-cortex (LCF / CRRP) re-development

LCF and CRRP (literature/) validate on HCP S1200 (4 x 1200 TRs, TR 0.72 s, Seitzman sub-cortical
parcels). HCP needs a ConnectomeDB account and data-use terms, so we use open ABIDE-preprocessed
(C-PAC, band-pass, no GSR) typical controls from the longest-run sites: UM_1 (~300 vols, TR 2 s),
USM (~240), PITT (~196, TR 1.5 s). subcortex/real_fmri.py now also extracts the 61 non-cortical
Seitzman ROIs (THA 12, BG 16, CB 27, hippocampus 4, amygdala 2; 4 mm spheres, the CRRP routes)
and 14 Harvard-Oxford nuclei, cached per subject (results/subcortex/real/subjects/). Caveat fixed
in advance: ABIDE runs are ~10-20x shorter than HCP, so split-half FC reliability is the ceiling
every E7 score must be read against; a negative E7 result is weaker evidence than an HCP one.
Also fixed: study.py defined E7 after the __main__ guard, so `study E7` raised KeyError.

## 2026-11-28 - Raw ABIDE volumes deleted; parcellated series committed; E1/E3 deferred

William asked to free the laptop: the 15 GB of raw ABIDE volumes were deleted and the E1/E3
run was stopped (no results). Exception to the results/ ignore rule: the 29 MB parcellated
file results/subcortex/real/abide_schaefer200.npz is force-added to git, because regenerating
it means re-downloading 15 GB. E7 results (102 controls) and next steps are in
docs/subcortex_status.txt. E1/E3 to be run on a server.

### 2026-12-13 -- REPLICATED on 36 subjects: cortex is not diffusive

Pre-registration: docs/ccep_replication_prereg.txt, written before the download finished and
before any subject beyond sub-01 was examined -- deliberately, because sub-01 had already shown
us the answer we wanted. Decision rule fixed in advance: significantly positive across subjects
= diffusive contradicted; significantly negative = RETRACT; not significant = inconclusive.

**We did not have to ask anyone for the data.** It is open: OSF WSGZP (doi 10.17605/OSF.IO/
WSGZP), the release behind Momi 2025 -- 323 stimulation sessions, 36 subjects, simultaneous
sEEG and 185-ch scalp hd-EEG in BIDS, with stimulating-contact locations in three coordinate
spaces, digitised scalp positions and per-subject MRI. This voids the "ask Davide for anatomy"
recommendation written the same morning in paper/sub01_assessment. Their code
(github.com/Davi1990/Momi_et_al_2024) further confirms our anatomy pipeline already matches
theirs: sc = log1p(sc)/norm(log1p(sc)) is exactly anatomy.normalise_sc, and the Schaefer
coordinates come from the public CBIG repo.

**PRIMARY OUTCOME, unit of analysis = SUBJECT (n=36):**
    state measure        median rho   subjects > 0   Wilcoxon p
    pre-stimulus s.d.      +0.056       34/36 (94%)   6.9e-08
    mean |amplitude|       +0.165       36/36 (100%)  2.9e-11
    8-30 Hz power          +0.063       34/36 (94%)   9.4e-08
Diffusive predicts NEGATIVE. Observed POSITIVE on all three measures.
**VERDICT: CONTRADICTED. sub-01 replicates.** The two negative subjects are marginal and thin
(sub-09: 5 contacts, -0.091; sub-32: -0.022).

**THE EFFECT IS ~3x SMALLER THAN SUB-01 SUGGESTED.** sub-01 gave +0.175 on the s.d. measure
against a cohort median of +0.056 -- it was one of the stronger subjects, not a typical one.
Direction and significance survive; the magnitude does not. Anyone quoting +0.17 from the
single-subject result would be overstating it. Only mean_abs held up (+0.155 -> +0.165).

**THE PSEUDO-REPLICATION CORRECTION, made visible.** Pooling all 2946 contacts gives
p = 6.7e-253; the honest subject-level p is 2.9e-11. Still overwhelming, but 240 orders of
magnitude less absurd. That gap IS the pseudo-replication. Both are reported, the pooled one
labelled as such.

**A CONTAMINATION BUG CAUGHT MID-RUN.** The first pass found 646 sessions against the paper's
323: the glob was matching the 323 scalp-EEG epoch files alongside the intracranial ones. On
scalp, "stimulated contact = argmax of the early response" is meaningless and the responder
threshold behaves differently, so that run mixed modalities. Restricted to ieeg/ the session
count matches the paper exactly and the result holds (+0.053 -> +0.056). The conclusion did not
change, but it could have. Also fixed earlier in the same session: a download loop that printed
DONE without verifying sizes (z05 truncated at 3.35/4.29 GB) and silently skipped the final
manifest line (the 2.7 GB .zip part was never fetched) because "\n".join leaves no trailing
newline and `while read` drops an unterminated last line.

**RECORDED ADAPTATION** (the pre-registration permits a loader change only): the release ships
.npy + .tsv rather than .fif. Times reconstructed from zero_time and sampling_frequency;
channels flagged `bad` by the release (14% of 44485) excluded. Validated by reproducing sub-01
from the new source: +0.175/+0.155/+0.181 against the .fif's +0.143/+0.170/+0.149.

**BONUS THE RELEASE HANDED US.** The .json sidecars carry the stimulation parameters --
"Stimulation of R'6-7 5ma 0.5ms 0.5hz ..." -- so stimulation current is known per run
(5 mA x241, 3 mA x63, 1 mA x13, 0.1/0.5/4 mA). That makes the k-scaling test -- our only
validation with genuine ground truth, since input gain MUST scale with stimulation amplitude --
runnable without asking anyone.

**WHAT THIS CHANGES.** The claim is no longer "one epilepsy patient looked non-diffusive" but
34-36 of 36 subjects across 323 sessions and three independent state measures, with the global
trial-gain confound partialled out throughout. That is enough to take to collaborators as a
finding rather than a concern. The remaining caveats stand: every subject is an epilepsy patient
with electrodes placed where seizures are suspected; "state" is a pre-stimulus proxy, not the
model's E_j; and this is focal electrical stimulation, not TMS.

### 2026-12-14 -- k-SCALING TEST: FAIL, and it is a failure of OUR PIPELINE, not a fact about cortex

Pre-registration: docs/k_scaling_prereg.txt, thresholds fixed before any fitting. This was the
only test available to us with GENUINE GROUND TRUTH -- the model's input gain k multiplies the
stimulus, so tripling the delivered current must triple k. Every other real-data result in this
project is a model-free correlation; this was the first check that the FITTING PIPELINE recovers
something known independently to be true.

**DESIGN.** 19 subject+site pairs in the OSF release were stimulated at more than one current
(40 runs; 17 usable). Absolute k is confounded with an unknown contact/tissue gain, but that
gain is a property of the implant and is identical across runs of the same site minutes apart,
so the RATIO k(hi)/k(lo) is identifiable even though k is not. Each site fitted jointly:
a, b, c1-c4 shared across its currents, k free per current. Single node, so no connectome or
leadfield is needed -- which matters, because the release does not provide them.
beta = log(k_hi/k_lo) / log(I_hi/I_lo); beta=1 proportional, 0 unrelated.

**RESULT: median beta = +0.285 over 17 sites, Wilcoxon p = 0.854, 53% of sites positive.**
Pre-registered verdict: FAIL (PASS needed median >= 0.5 and p < 0.05).

**BUT THE FIT NEVER CONVERGED, AND THAT DETERMINES THE INTERPRETATION.** Mean row loss went
26.8 -> 23.0 over 300 iterations, a 14% reduction that plateaued and wobbled non-monotonically.
Fitted k values span three orders of magnitude and are non-monotonic in current WITHIN a site
(sub-02 N4-5: k = 63.6, 584.8, 9.4 at 1, 3, 5 mA; sub-15 X'7-8: 86.8 -> 0.40). Those are not
estimates of anything. So the honest conclusion is NOT "k is unidentifiable from CCEP" -- a
non-converged fit says nothing about identifiability -- but "our pipeline could not fit
intracranial CCEP data well enough to run the test". The pre-registration anticipated this
reading, which is why FAIL was defined as "a serious finding about the pipeline".

**THE DIAGNOSTIC IS THE VALUABLE PART, AND IT IS THIS PROJECT'S OWN RESULT ON REAL DATA.**
At nominal parameters the single-node model is ANTI-correlated with real CCEP waveforms: it
peaks ~25 ms after the pulse where a CCEP peaks ~92 ms, correlation -0.27. A grid over (a, b)
shows the model CAN represent the waveform -- at a=23 against a nominal 101, correlation +0.81.
Adding a per-site data-driven initialisation (grid over a, b, plus a free polarity, since the
sign of a bipolar depth recording depends on which contact is listed first) raised the shape
match to **median |corr| 0.87 across sites, min 0.62, max 0.98**. The model is expressive
enough; the optimiser simply does not travel the log-offset of -1.47 to reach it. That is
"identifiable but not findable" -- the central finding of the two-node study -- appearing for
the first time on REAL DATA, and it is the third independent confirmation that the binding
constraint in this project is the SEARCH.

**WHERE WE FAILED OUR OWN STANDARD.** docs/reportability (S2) says: gate individual fits and
report the gate. Applied here, all 17 sites would be rejected as non-converged and the correct
output is "no usable fits", not "beta = 0.285". We computed and reported a number from ungated
fits -- precisely the failure mode the framework exists to prevent. Recorded so the next attempt
does not repeat it.

**WHAT A VALID RE-RUN NEEDS** (not yet done; would be a separate, separately-labelled attempt):
bounded parameters -- k ranging over 0.4 to 585 is diagnostic of an unconstrained search; a
convergence gate applied BEFORE any beta is computed; and amplitude handling that prevents a few
exploding rows from dominating the summed loss.

**RECORDED DEVIATION.** The pre-registration fixed the data, windows, outcome and thresholds but
said nothing about optimiser initialisation. The data-driven init was added AFTER the first
attempt failed to converge, and is recorded here rather than absorbed silently. It changed no
threshold and no decision rule.

### 2026-12-14 -- k-SCALING ATTEMPT 2: the pipeline now fits CCEP, but the data cannot settle the test

Three fixes to the attempt-1 failures, all made BEFORE re-running, with the beta thresholds
left untouched so the two attempts are comparable on the outcome measure:
  FIX 1 bounded parameters, z = B*tanh(u): shared a,b,c1-c4 within 0.2x..5x nominal, k within
        1/50..50x. Attempt 1's k range of 0.40 to 585 was the signature of an unconstrained
        search, not of an estimate.
  FIX 2 per-row RELATIVE loss, mean((sim-y)^2)/mean(y^2), so no single badly-scaled row can
        dominate the summed objective. Amplitude information survives because sim and y are
        each normalised once PER SITE, never per row -- the between-current ratio, which is
        exactly what k controls, is preserved.
  FIX 3 convergence gate applied BEFORE beta is computed. A site is accepted only if EVERY row
        reaches relative loss <= 0.5; fewer than 3 survivors returns "NO USABLE FITS", which is
        explicitly NOT a verdict on the scaling hypothesis. This is our own reportability S2,
        which attempt 1 violated by reporting a beta from 17 ungated fits.
Also batched the initialisation grid: 28 minutes -> 23 seconds, identical result (median
|corr| 0.87). The Euler loop is dispatch-bound, so the whole 84-point grid costs about one
simulation -- the same optimisation that made the teacher-student work affordable.

**THE FIXES WORKED.** Mean row loss 1.93 -> 0.59, and 9 of 17 sites passed the gate with
relative loss 0.02-0.37. Attempt 1 produced no fits that would have passed at all.

**RESULT: median beta = +1.995 over the 9 gated sites, 78% positive, Wilcoxon p = 0.129.**
Pre-registered rule needs median >= 0.5 AND p < 0.05. The median passes; the p does not.
VERDICT: FAIL -- but for a completely different reason from attempt 1. That was a broken
pipeline emitting noise (median beta 0.285, p 0.854). This is a working pipeline that cannot
reach significance with 9 sites, beta ranging -5.41 to +7.27.

**WHY THE VARIANCE IS STRUCTURAL, NOT FIXABLE BY MORE ITERATIONS.** Almost every site contrasts
3 mA against 5 mA, so log(1.67) = 0.51 sits in the denominator of beta and roughly doubles any
error in the fitted k-ratio. The dataset does not have the current dynamic range this test
needs; both sites spanning 1/3/5 mA were rejected by the gate.

**HOW MUCH TO READ INTO THE DIRECTION: not much.** 78% positive with median beta ~2.0 is
suggestive of real positive scaling, possibly super-proportional, but these are 9 sites SELECTED
BY A GATE, with enormous spread and p = 0.13. Reading a conclusion into it would repeat the
attempt-1 mistake in a subtler form, and we are explicitly not doing that.

**NET POSITION ON REAL DATA.** The pipeline can fit intracranial CCEP once initialised from the
data (9/17 sites, relative loss <= 0.37), and k moves in the right direction with current, but
this dataset cannot establish the scaling relationship. That is a limitation of the available
current contrasts -- not of cortex, and no longer of the pipeline. A decisive version needs
sites stimulated across a wide current range; 1 vs 5 mA gives log(5) = 1.61, three times the
leverage of 3 vs 5.

### 2026-12-15 -- NEXT DIRECTION CHOSEN (William): cohort reliability study; pre-registration written

**The decision.** Reviewed all open threads (design tool, search/optimiser fix, momi re-test,
subcortical nodes, k-scaling continuation). William approved: scale the attempt-2 pipeline to the
full OSF cohort and test whether fitted a and k behave like MEASUREMENTS on real data --
split-half reliable, more stable than b/c1-c4, recoverable from simultaneous scalp EEG, with the
convergence gate predicting measurement quality. Rationale: it is the cheapest decisive test on
our own verification list (2026-12-12), it was unblocked two days ago by attempt 2, it needs no
new data or permission, and it produces the real-data anchoring the design tool's attainability
column needs -- so it strengthens, rather than competes with, the design-tool track.

**Pre-registration: docs/cohort_reliability_prereg.txt**, written before any cohort fitting.
Decisions baked in there, with reasons:
 - Same-current test-retest is IMPOSSIBLE in this release: census (run before any fitting) shows
   only 3 of 298 sites repeat a current, vs 19 repeating with different currents. Primary
   reliability is therefore SPLIT-HALF (even/odd trials, both halves gated), with cross-run
   agreement as a secondary leg on the 22 repeat-run sites.
 - The k-direction result on the multi-current sites was already SEEN (attempt 2: 78% positive,
   median beta +2.0), so it cannot be pre-registered as confirmatory. O3 is instead built on
   something genuinely unseen: INDEPENDENT per-run fits (attempt 2 shared a,b,c1-c4 across runs
   by construction) and the prediction that tissue parameters are more run-stable than k.
 - The data-driven init can manufacture split-half agreement (both halves see almost the same
   waveform). O2 pre-registers the control arms: init-only agreement (the floor) and shared-init
   fits. If the grid alone is as reliable as the fit, that is the reported conclusion.
 - New leg with no synthetic precedent: CROSS-MODALITY (O4) -- depth vs simultaneous scalp fits
   of the same stimulation events, the direct test of whether the local parameters survive the
   noninvasive modality, which is what the PD/Hu programme actually needs.
 - SNR confound, at-bound fits, and gated-selection bias are declared in advance with
   pre-registered checks, so they cannot be invoked selectively after results.

**Data location FLAG.** The 26 GB cohort lives in
/home/william/.claude/jobs/39c652e9/tmp/osf_ccep/ -- a temporary jobs directory. It should be
moved to a stable path before the run (analysis-neutral; the prereg records the same flag).

### 2026-12-15 -- D1: cubic delay interpolation does NOT fix the mu ripple; the 2026-12-11 mechanism attribution is REFUTED

Overnight autonomous run (William offline; standing instruction: study A primary, track D
parallel, chosen for "what can our tools do and can't do"). Criteria fixed before running
(scripts/optfix_mu_interp.py): P-A >=10x fewer interior minima along mu with cubic (C1,
Catmull-Rom) buffer interpolation; P-B argmin at truth.

**Result: FAIL, decisively and informatively.** On the node1v2 two-node system (6 teachers,
201-point mu grids): linear interpolation gives a median of 48 interior local minima; cubic
gives 48. Matched teacher/student interpolation (diagnostic rerun, recorded as such): still 48,
with median prominence 0.15 RELATIVE LOSS -- these are deep, real minima, not float noise --
and the global minimum exactly at the truth in 6/6 (cubic, matched).

**What this refutes and what it teaches.** The 2026-12-11 claim "the real cause is the 1 ms
delay buffer read by LINEAR interpolation ... the fix is smoother (cubic) delay interpolation"
is wrong in its second half: the ripple survives C1 interpolation unchanged. The surviving
hypothesis is the buffer's TEMPORAL quantisation: hE is written once per ms and the delayed
input is applied held-per-ms (step_ms computes Ed once per ms), so sweeping mu changes which
1 ms-quantised sample stream the system is driven by -- a periodicity no read-interpolation can
smooth. A real fix would need a sub-ms delay buffer (DELAYS_MAX x10 memory) or sub-step
coupling updates (~10x compute). Neither is justified tonight: the practical mitigation that
already works is the mu-scan initialisation (within-basin placement) + restarts.

**Code state.** diffsim.run gained delay_interp="cubic" (default "linear", all 9 diffsim tests
pass unchanged); core/fitting.fit gained optional tanh bounds and delay_interp passthrough
(defaults preserve historical behaviour; fitting tests pass). The cubic option is kept,
documented as NOT a fix for the mu ripple.

**For the pitfalls paper (P3):** "we attributed a landscape pathology to interpolation order,
built the fix, and the fix changed nothing -- the measured periodicity matched the buffer's
sampling rate, which the interpolation never touched." Few fields publish these; ours should.

### 2026-12-15 -- E-SCOUT: the open CCEP release reaches SUBCORTEX -- hippocampus at scale, and 5 sessions STIMULATE subcortical sites

The release ships per-subject electrode coordinates in MNI152NLin2009aSym (extracted from the
OSF zips with size verification: scripts/fetch_osf_metadata.sh; labelling:
scripts/subcortical_contacts.py against fsaverage aseg, scout-grade, 2 mm tolerance,
MNI152/305 offset accepted as within localisation error).

**RESULT (34/36 subjects had MNI electrode files; 6314 contacts):**
    385 subcortical contacts in 30 subjects:
      hippocampus 314 (L 188 / R 126), amygdala 62, putamen 9. No thalamus, no pallidum.
    249 of 323 sessions RECORD from >=1 subcortical contact  -> cortex->subcortex coupling
      measurable at scale, with a known cortical input.
    5 sessions STIMULATE a subcortical pair (hippocampus x2, amygdala x2, putamen x1)
      -> subcortex->cortex transfer with a KNOWN subcortical input, in hand today.

**WHAT THIS CHANGES.** The Hu briefing's "single largest gap" (no subcortical nodes, nothing
to validate them on) now has a data path that requires asking no one. Two honest framings:
 (i) For the PD programme specifically, the reach is LIMBIC, not nigro-striatal: 9 putamen
     contacts and no thalamus. The PD-critical structures remain out of reach here.
 (ii) For the AD axis of William's stated goal (PD/AD early detection), hippocampus IS the
     primary structure, and this dataset offers hundreds of hippocampal contacts recorded
     during known cortical stimulation plus 2 sessions of direct hippocampal stimulation.
     Cortico-hippocampal coupling with known input is a concrete, immediately runnable study.

**CAVEATS.** Epilepsy implants target mesial temporal structures because that is where
seizures are suspected -- the sampled hippocampi are not healthy tissue. Labels are
atlas-in-MNI, not subject-space segmentations. Bipolar pairs labelled by pair coordinates.

### 2026-12-15 -- STUDY A COMPLETE: the pipeline fits 92% of real sessions; `a` behaves like a measurement; k does not; NOTHING crosses modality

Pre-registration docs/cohort_reliability_prereg.txt executed as written: 1859 fits (310 depth
full / 620 own-init halves / 620 shared-init halves / 309 scalp), 5 batched chunks, 3.7 h.
All thresholds as pre-registered; one analysis-code bugfix before any results existed
(NO_USABLE_COHORT vs REFUTED, recorded in git).

**O0 GATE CENSUS -- the pipeline fits real data at scale.** Depth 284/310 (92%), scalp
282/309 (91%), median relative loss 0.077 / 0.090. The k-scaling pilot's 9/17 was NOT the
ceiling; with per-session responder selection and data-driven init, intracranial AND scalp
CCEP sessions fit almost universally.

**O1 SPLIT-HALF: formally REFUTED, actually "everything is moderately reliable".**
(28 subjects with >=5 dual-gated sessions; RELIABLE = median rho>=0.6 AND p<.05)
    a +0.732 RELIABLE   b +0.711 RELIABLE   c3 +0.634 RELIABLE
    c4 +0.571  c1 +0.524  k +0.586 (p 8.8e-06 but under the 0.6 bar)  c2 +0.397
P1 (a AND k reliable) FAILS on k by 0.014 of rho; P2 (none of b,c1-c4 reliable) FAILS on b
and c3. **Declared reasoning error in the prereg, recorded rather than reframed:** P1/P2 were
transplanted from the NETWORK misspecification results, where b,c1-c4 die because their
information rides the coupling. These are SINGLE-NODE fits: every parameter is local here, so
there was no principled basis for P2. The informative reading is the ordering (a first) and
k's weakness, not the pass/fail labels.

**O2 CIRCULARITY -- the init grid carries most of a's reliability.** init-only (la, no
fitting): rho +0.683 vs fitted +0.732. So ~93% of a's split-half agreement is already in the
84-point waveform-shape grid; the 400-iteration fit adds the rest. Shared-init halves agree at
+0.915, i.e. the optimiser is strongly start-dependent (converges consistently GIVEN a start).
Stated as pre-committed: for a, the grid is close to being the measurement; Adam refines it.

**AT-BOUND CAVEAT (adversarial check, done tonight before reporting).** `a` sits within 1% of
its LOWER bound (0.2x nominal = 20.2/s) in 48.9% of gated fits -- real CCEP wants a ~< 20/s,
so the attempt-2 box is mis-centred for real data (it should centre on the data-driven init,
not on nominal). Control run: excluding every session where either half touches the bound
leaves 9 subjects and median rho +0.700 (p 3.9e-03) -- **a's reliability is not a censoring
artifact**, but the bound needs re-centring in any follow-up, and halves agree on the
at-bound state in 84.6% of sessions (concordant censoring exists; it did not drive the result).

**O3 CROSS-RUN (13 gated different-current pairs): `a` is run-stable, k is noise.**
    med |log ratio| across runs: a 0.107 (~11%) < c2 0.249 < c3 0.312 < c4 0.319 < c1 0.550
    < b 0.787 << k 1.264 (~3.5x swings). P3 (each shared param more stable than k): PASSES
    for a, c1-c4 (p<=0.003); b misses (p 0.146).
    k moves WITH current in only 54% of pairs -- a coin flip. Combined with attempt 2
    (median beta +2.0 but p 0.13) the honest net position: fitted k on real CCEP does not
    behave as a stimulus gain; nothing currently supports k as a real-data biomarker.

**O4 CROSS-MODALITY: ZERO, for every parameter.** 262 dual-gated sessions, 28 subjects:
median per-subject rho(depth, scalp) = +0.000 (a), +0.108 (b), all |rho|<=0.12, no p below
0.15. Scalp fits converge (91%) and fit well, yet share NOTHING with the depth fits of the
same stimulation events. The naive noninvasive transfer -- fit the strongest scalp channel
with a single node -- measures something unrelated to what the depth fit measures. Any
TMS-EEG or nightly-EEG ambition for these parameters must either model the scalp mixture
(leadfield, multichannel) or demonstrate validity independently. This is the single most
decision-relevant negative of the night, and 262 well-fitted session pairs make it precise.
    (Limitation: scalp split-half reliability was not pre-registered and not fitted, so
    "scalp is internally reliable but different" vs "scalp fits are noise" is OPEN.)

**O5 GATE VALIDITY: PASS for both a and k** (rho +0.214 p 0.013; +0.261 p 8e-04): final loss
predicts split-half discrepancy. First real-data validation that the convergence gate measures
measurement quality, not just waveform fit. The reportability framework's S2 gate earns its
keep on real data.

**SNR control (pre-registered secondary):** partialling each session's response r.m.s. does
not reduce reliability (a +0.757, k +0.631 partial vs +0.732/+0.586 raw) -- the reliability is
not an amplitude/SNR proxy.

**NET.** On real intracranial data: fitted `a` is split-half reliable (+0.73), run-stable
(11%), SNR-robust, gate-predicted, and survives the at-bound control -- the first parameter in
this project to meet measurement standards on real data. `k` fails the same standards. No
parameter survives the depth->scalp modality change under this pipeline.

### 2026-12-15 -- D2: the fix stack largely RESCUES the momi coupling -- verdict IMPROVED, one parameter short of RESTORED

Pre-stated verdicts in scripts/momi_findability.py; protocol identical to the C3 momi->momi
cell (N=10, 16 teachers, 9 free params, g*=100, 300 iters) plus the real-data fix stack:
bounds +-log5, 13-point mu-scan init, 4 restarts with winner-by-final-loss.

**RESULT vs the 2026-12-11 baseline (1 identified, held-out 30.5%, loss 4.0e-03):**
    a  med 0.3% worst 13.3%  IDENTIFIED      k  med 0.1% worst 20.5%  IDENTIFIED
    mu med 0.4% (worst 77.7%)   c3 med 6.9% (worst 391%)   b med 8.3% (worst 85%)
    held-out median 6.23%  (5x better; RESTORED bar of <=8% PASSES)
    final loss median 1.15e-04 (35x better)
    VERDICT: IMPROVED (2 identified; RESTORED needed 3)
Restart winners were spread over all 4 starts (0,1,2,3 all appear) -- the restarts do real
work; the stragglers blocking mu/c3/b from IDENTIFIED are the familiar per-teacher worst-case
mode, which more restarts would plausibly convert (R=4 was the pre-stated budget; not raised
after seeing results). Noted: the mu-scan median |z_mu0|=0.69 sits at the scan's lower edge,
so for many teachers the scan picked the boundary -- a wider scan is a cheap improvement.

**WHAT THIS CHANGES.** The coupling trade no longer looks like "information-rich but
unfittable": with the same tricks that fixed real-data fitting, momi->momi reaches held-out
6.2%, within 1.5x of the Laplacian's matched 4.1%, and resolves a and k to sub-1% medians.
The 2026-12-11 "keep the Laplacian for fitting" default is now genuinely challengeable, and
the stakes are the resection sign inversion: the physically-defensible form is nearly as
fittable as the convenient one. NEXT (not run tonight): the full C3 crossover re-run with the
fix stack in every cell -- if momi still wins information and now ties on fittability, the
working default should flip.

**For the toolset question (William's standard 1):** three independent demonstrations tonight
that the binding constraint is the SEARCH and that the search is fixable by initialisation +
bounds + restarts -- not by smoother gradients (D1's refutation) and not by more iterations.

### 2026-12-15 -- S0 OF THE SUBCORTEX PATH: the cortico-hippocampal edge is NON-DIFFUSIVE too, and hippocampus is highly reachable

Pre-registration docs/hippocampal_edge_prereg.txt executed as written (frozen ccep_replicate
processing, receivers restricted to scout-labelled hippocampal contacts, the 5
subcortical-stimulation sessions excluded from the primary).

**PRIMARY: median per-subject partial rho +0.075, 15/20 subjects positive, p = 4.8e-04.**
Verdict by the pre-registered rule: NON-DIFFUSIVE GAIN AT THE CORTICO-HIPPOCAMPAL EDGE --
the same sign as cortex (+0.174, 36/36). No hybrid coupling is indicated; whatever form the
coupling decision study selects tonight applies to the cortico-subcortical edge as well.
Noted descriptively: the hippocampal effect is ~2.3x weaker than the cortical one -- could be
sclerotic tissue, deeper noise floor, or a genuinely weaker state dependence; not adjudicated.

**REACHABILITY -- the feasibility number for the whole programme: 72%** (146/203
cortical-stimulation sessions with hippocampal contacts have >= 1 hippocampal responder), and
the responding hippocampal contacts are as loud as cortical responders (amplitude ratio 0.96
-- NOT attenuated). Cortico-hippocampal transfer is not a weak second-order effect in this
data; it is a first-class signal. The S2 gate condition (>= 20%) is passed by 3.6x.

**Amygdala (2 subjects) and putamen (1) underpowered, as the prereg anticipated.** The five
reverse-edge (subcortical stimulation) sessions are catalogued: hippocampus x2 (sub-08,
sub-34), amygdala x2, putamen x1 -- reserved for S3 as prediction checks, never fitted.

**What this changes.** S1 (synthetic observability of a hidden hippocampal node) can proceed
with a single coupling form and an empirically-backed expectation that the edge carries
usable signal. For the Hu briefing: "is the subcortical state observable from cortical
measurements?" now has a measured precondition -- the edge is strong, bidirectionally sampled,
and behaves like the cortical coupling.

### 2026-12-15 -- MODALITY WALL ATTEMPT 1: wholesale gate failure (0/309), prime suspect the radial-orientation assumption

Pre-registered run executed as written. M0: 0 of 309 multichannel scalp fits reached the 0.5
gate; losses plateaued at ~1.36, i.e. cosine alignment ~0.32 between simulated and observed
multichannel patterns. By the pre-registered M0 rule the verdict is NO USABLE FITS -- a
statement about the search/model, NOT about scalp physics. M1-M4 are all NO USABLE COHORT.

**Diagnosis (recorded with the attempt-2 addendum, written before any attempt-2 fitting).**
The fit had to reproduce topography AND waveform jointly through a sphere leadfield with
FIXED RADIAL dipole orientations. Real sources are not radial dipoles at parcel centroids;
orientation errors regionally flip channel polarities, and no dynamical parameter can repair
a sign-scrambled topography -- the single-channel depth fits never faced this, which is why
study A gated at 92% while this gated at 0%. A ~0.32 alignment ceiling is consistent with
that mechanism. One analysis-code crash on the zero-gated edge case was fixed after results
(empty-index handling only; no threshold touched).

**ATTEMPT 2 (addendum in docs/modality_wall_prereg.txt): one change** -- per-node dipole
orientation becomes a closed-form nuisance via variable projection (the leadfield keeps all 3
gain columns per source; given the simulated node time courses, per-node orientation vectors
are solved by linear least squares inside every iteration, and the loss is evaluated in its
closed form y.y - 2 o.Aty + o'AtA o, so the nonlinear search still sees only the 9 dynamical
parameters). Declared consequence: the orientation gains absorb per-node amplitudes, so k and
relative node gains become shape-identified only; a is the target and is shape-borne. Declared
risk: ~30 linear nuisance DOF per session raises overfitting pressure, so M3 (split-half) is
the load-bearing control -- high gate rate + low split-half reliability will be read as
overfitting, in those words.

### 2026-12-15 -- THE MU RIPPLE IS INTRINSIC: buffer quantisation refuted too; four mechanisms eliminated in one day

William's directive: add a buffer-rate option and figure the ripple out; no obligation to
neurofe semantics -- the goal is understanding the backprop framework itself.

**The tool.** diffsim.run(buffer_rate=N): N delay-buffer updates per ms (storage AND hold).
Rate 1 is bit-identical to the legacy 1 ms buffer (verified; 12 tests pass); rates 2/5/10
self-consistent (rel. diffs 1.7e-4 -> 6.3e-5); the signal-level quantisation error of the 1 ms
buffer is only ~3.4e-4 relative -- the buffer never corrupted the simulated physics.

**P-BUF1/P-BUF2 (pre-stated): FAIL -- MECHANISM REFUTED.** The ripple is invariant to buffer
rate in count (~45-52), spacing (1.7/1.9/2.6 ms of delay per seed -- teacher-dependent, which
no fixed lattice produces) and prominence, even at rate 10 where buffer step = integration
step.

**Follow-up scans the same evening (all forward-only, logged):**
 - No chaos: a 1e-9 mu perturbation yields ~6e-8 relative output change (bounded ~60x
   amplification).
 - The landscape is SMOOTH at every zoom level (201-pt scans at +-0.5% and +-0.04%: single
   bowl, zero interior minima). The coarse scan's "deep minima" conflated local ripple with
   global landscape variation: the LOCAL barrier height is ~0.04 relative loss (a 1.20-1.30x
   window shows 3 minima of prominence 4.4e-2), which is what scan-init + restarts already
   traverse. a and b landscapes are clean single bowls even at +-50%.
 - Simple time-delay-estimation ambiguity also fails: the measured 1.7-2.6 ms periods
   correspond to 400-600 Hz, and the waveform spectrum has nothing above ~60 Hz.

**NET POSITION.** The mu ripple is a property of the CONTINUOUS delayed-feedback model, not of
any implementation choice: eliminated tonight by direct experiment -- (1) linear-interpolation
kinks (cubic, D1), (2) buffer temporal quantisation (buffer_rate), (3) numerical chaos
(divergence test), (4) echo-autocorrelation ambiguity (spectrum). Surviving candidate, stated
for a future session, testable by varying tract length and a: RESONANCE-COMB interaction --
sweeping the loop delay slides the delayed-feedback system's resonance comb across its
intrinsic-frequency harmonics (~57 Hz and up), modulating the evoked waveform with exactly the
observed fine period. PRACTICAL CONSEQUENCE, unchanged but now grounded: no simulator upgrade
removes the ripple; delay fitting needs basin placement (the mu-scan init) + restarts, which
exist and work. buffer_rate stays as an integration-accuracy knob (default 1).

**For the pitfalls paper (P3):** a complete arc in one day -- two plausible "fixes" built,
tested, and refuted; the artifact reattributed from implementation to the estimation problem
itself. Few cleaner demonstrations exist of why mechanism claims need the direct experiment.

### 2026-12-15 -- COUPLING DECISION: KEEP LAPLACIAN as the system-ID vehicle; the characterisation William asked for

All four fix-stack cells now exist (L and the two mismatched cells run tonight; M = D2):
    L  lap->lap    4 identified (a, b, mu, k)   held-out  2.21%   loss 3.4e-05
    M  momi->momi  2 identified (a, k)          held-out  6.23%   loss 1.15e-04
    LM lap->momi   2 identified (a, k)          held-out 48.13%
    ML momi->lap   2 identified (a, k)          held-out 38.48%
Pre-registered rule: S1 fittability parity FAILS (2 vs 4 identified; 6.23% > 1.5 x 2.21%);
S2 no-extra-fragility PASSES (48.1 <= 1.5 x 38.5). **VERDICT: KEEP LAPLACIAN** -- and per the
reframe addendum this is an input to the characterisation, not the end of the story.

**THE CHARACTERISATION (what each form is FOR):**
 1. The fix stack lifted BOTH forms (L: 3->4 identified, 4.1->2.2% held-out; M: 1->2,
    30.5->6.2%) but did NOT close the conditioning gap: the Laplacian remains the better
    SEARCH vehicle by every fitting measure. Its advantage is structural (linearity in E,
    condition number 2.4e3 vs 1.0e4), not an artifact the stack could fix.
 2. Misspecification costs are symmetric and SEVERE both ways (38-48% held-out): no form is a
    safe wrong assumption. For FORWARD/intervention use, form correctness dominates -- and
    real cortex says non-diffusive (36/36 subjects; hippocampal edge likewise). So the roles
    split naturally: LAPLACIAN = the fitting vehicle; MOMI(-like) = the physical/forward model
    for any counterfactual or stimulation-planning question.
 3. **a and k are identified in ALL FOUR cells** -- the local parameters survive even a wrong
    coupling form at the fitting level, the synthetic mirror of study A's real-data result.
    The biomarker track is form-robust; the network parameters (g, c1-c4) are not, in any cell.
 4. Momi's theoretical asset (breaking the c1*c2/c3*c4 degeneracy; 9/9 CRB) still does not
    cash out in fits (c1-c4 identified in no cell). Information without findability, again.
**OPEN (runs tonight):** the hybrid arm -- laplacian warm start -> momi refine -- tests whether
the vehicle can hand over to the physical form at near-parity ("both"). Thresholds in the
reframe addendum.

### 2026-12-15 -- evening fill-ins while S1 runs: scalp split-half launched; H3 bridge measured (exploratory)

**Scalp single-channel split-half** (scripts/scalp_splithalf.py, running): the control study A
and the modality-wall prereg both declared missing. RELIABLE threshold identical to O1.
Settles "reliable-but-different" vs "noise" for the O4 result, independent of MW attempt 2.

**H3 bridge, EXPLORATORY (declared; partially circular -- same waveforms):** across 284 gated
depth sessions / 29 subjects, per-subject Spearman of fitted parameters vs Momi-2025-style
AUC decomposition at the fitted contact:
    a vs early AUC (10-50 ms)        +0.175  p 9.5e-03
    a vs late/early ratio            -0.317  p 6.6e-04
    k vs late/early ratio            +0.254  p 4.1e-07
Physically coherent: faster excitatory kinetics (higher a) <-> relatively less late/recurrent
energy. The model-based parameters and the model-free early/late gradient framing describe the
same axis of the waveform -- the natural bridge for any joint work with the dataset's authors.

### 2026-12-15 -- S1 OBSERVABILITY: the observer question answered -- INFORMATION-LIMITED from cortex alone; day wrap at server migration

Pre-registration docs/s1_observability_prereg.txt executed as written. GATE S1-A PASSES
(direct regime: a_hip 0.60% median / 5.96% worst, IDENTIFIED), so the verdicts stand:

    regime    CRB(a_hip)   fitted a_hip (med/worst)   label
    direct       2.91%        0.60% /   5.96%  ID     OBSERVABLE
    cortical    20.65%       10.57% /  80.39%  --     INFORMATION-LIMITED  <- PRIMARY
    scalp        1.15%*       5.43% / 124.67%  --     SEARCH-LIMITED
    (* white-noise CRB flatters 185 channels; stated caveat)

**THE ANSWER TO THE HU QUESTION, quantified:** with a single cortical stimulation site, the
hidden hippocampal excitability is NOT recoverable from cortical contacts alone -- and the
limit is INFORMATION (CRB 20.7% > the 10% bar), which no optimiser, prior, or iteration budget
can fix. A contact inside the structure carries ~7x the information and makes recovery easy
(0.6%). a_ctx is IDENTIFIED at 0.02-0.06% in every regime: adding a hidden structure does not
damage the cortical measurement. Pre-declared follow-up for the negative: the DESIGN-TOOL
question -- which multi-site montage makes a_hip observable from cortex-only sensors (the
montage law says more sites illuminate more; this is its first subcortical application).
**Consequence for S2:** the 249 real sessions WITH hippocampal contacts are regime (i) --
OBSERVABLE -- so S2 (real-data hippocampal-a recovery with held-out contact prediction) is
well-posed exactly as designed.

**DAY WRAP (server migration).** Stopped cleanly: scalp split-half (chunk 0, resumes from
zero), MW attempt 2, hybrid arm, edge-channels -- all queued in scripts/pending_runs.sh with
frozen preregs; docs/MIGRATION.md has the copy/rebuild matrix (the 26 GB dataset and ~0.7 GB
results/ are NOT in git), environment steps, and known old-machine paths. Verdicts delivered
today: study A (a is a measurement; k is not; modality wall measured), MW attempt 1 NO USABLE
FITS + attempt-2 fix validated in smoke, coupling KEEP-LAPLACIAN + role-split
characterisation, mu-ripple INTRINSIC (4 mechanisms eliminated), S0 hippocampal edge
non-diffusive + 72% reachability, S1 above, H3 bridge (a maps onto the early/late axis),
edge-EEG axis opened (P9).
