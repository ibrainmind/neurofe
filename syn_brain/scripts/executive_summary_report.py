"""Executive summary of the whole syn_brain effort: what we have, what we found, what next, product view.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.executive_summary_report
Output: syn_brain/reports/executive_summary.pdf  (text only; no results files needed)
"""

from __future__ import annotations

from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import KeepTogether, PageBreak

from syn_brain.core.paths import SYN_ROOT
from syn_brain.core.report_style import (BOX, CAP, TITLE, VERDICT_BAD, VERDICT_OK, P, build, bullets, table)
from syn_brain.core.report_style import H1 as _H1, H2 as _H2

H1 = ParagraphStyle("h1k", parent=_H1, keepWithNext=1)
H2 = ParagraphStyle("h2k", parent=_H2, keepWithNext=1)
OUT = SYN_ROOT / "reports" / "executive_summary.pdf"
DATE = "12 December 2026 (v6)"


def T(rows, widths, cap, font=7.4, head=None):
    return KeepTogether(([head] if head is not None else []) + [table(rows, widths, font=font), P(cap, CAP)])


def content():
    s = [P("syn_brain: where we are", TITLE),
         P(f"Executive summary of the synthetic-brain identifiability work · {DATE} · "
           "<b>Status:</b> single-node study closed (recipe + calibrated posterior). Simulator fixed and pinned "
           "by test. Network line restarted at two nodes, scaled to ten, and now to a 50-node <b>regional</b> fit: "
           "the first unambiguous success in the project (5/5 regions recovered to 0.1%, noise-free). Coupling "
           "question resolved by measurement (Laplacian kept, Momi's form the open opportunity). Branch "
           "<code>node1v2_study</code>, last commit 2ca7f8a.", CAP)]

    # ------------------------------------------------------------------ since v5
    s.append(P("Since the last summary (27 Nov, v5)", H2))
    s += bullets([
        "<b>The simulator bug was fixed and the two network headlines it supported were withdrawn</b> (the "
        "Laplacian is no longer 'already excellent'; the high-g instability was mostly ours). "
        "<code>tests/test_diffsim.py</code> now pins the differentiable simulator to the reference.",
        "<b>Three 'next steps' from v5 were run and closed:</b> the centred-coupling training arm (Fisher advantage "
        "does not transfer), the loss-weighting hypothesis for the late-window failure (disconfirmed: the matched "
        "network already predicts held-out sites to 0.11%), and batched fitting (5.6× throughput).",
        "<b>The network line was restarted from two nodes</b> (node1v2 study, own LaTeX report in "
        "<code>paper/node1v2/report.pdf</code>): at N = 2 the problem is identifiable but not findable; at N = 10 "
        "the same teachers recover g to 1.6% and predict held-out amplitudes to 1.2%. The two-node system was "
        "the pathological case, not the general one.",
        "<b>Coupling:</b> Momi 2023's actual equation was implemented and compared against neurofe's Laplacian on "
        "bounds and on crossover fits. Laplacian wins every fit as run; Momi's form has more information but our "
        "search cannot reach it.",
        "<b>Localisation:</b> one coil position makes roughly one region identifiable, and the identifiable region "
        "follows the stimulus spot, not the connectome. A per-region fit built on that rule recovered all five "
        "regions to 0.1% (12 Dec).",
    ])

    # ------------------------------------------------------------------ verdicts
    s.append(P("Verdicts", H1))
    s.append(P(
        "<b>Single node (closed, unchanged):</b> neurofe's backprop fitting, as published, recovers only the "
        "stimulation gain k and the excitatory time constant a from a single pulse at rest; A, B and vmax can never "
        "be identified (exact symmetries); fitted models do not predict the late window (46–91% error with a "
        "perfect model). With the rich-protocol recipe and a Laplace posterior, loop strengths are measurable in "
        "well-behaved active states (median 7.5% / 4.0%, 96% coverage).", BOX))
    s.append(P(
        "<b>Is poor recovery of the coupling g an information limit?</b> → <b>No. At two nodes it is a search "
        "failure; at ten nodes it disappears.</b> N = 2: CRB 0.75%, Adam 42–46% error, stalled from iteration ~100, "
        "and no optimiser tried (Adam, Levenberg–Marquardt, trust-region) reaches the zero-residual optimum that "
        "exists by construction. N = 10, same 16 teachers: g 1.6% median, held-out prediction 18.7% → 1.2%. Every "
        "earlier conclusion stated without an N should be re-read.", VERDICT_OK))
    s.append(P(
        "<b>What can a 10-node fit honestly claim?</b> → <b>a, mu and k to ~1%, and held-out prediction to "
        "~1.2%, when all nine parameters are fitted freely.</b> PARTIAL WIN by the pre-registered rule (three "
        "parameters identified in the nominated arm, which does not generalize; the free-fit arm does, and was "
        "not the nominated arm, flagged rather than switched). Pinning the unidentifiable parameters at nominal "
        "destroys generalization (17% vs 1.2%): <b>fit everything, interpret little.</b>", VERDICT_OK))
    s.append(P(
        "<b>Which coupling form?</b> → <b>Keep the Laplacian as the working default; Momi's form is the open "
        "opportunity.</b> Momi 2023's equation (sigmoid outside the sum, no self term) was never implemented "
        "before 11 Dec. On bounds it is better (9/9 parameters at CRB ≤ 10% vs 6/9; it breaks the c1·c2 / c3·c4 "
        "product degeneracy that is exact for the linear Laplacian). On fits it is worse (1 vs 3 parameters "
        "identified, held-out 30% vs 4%, fits converge 52× worse). <b>Only k is robust to assuming the wrong "
        "form.</b> Choosing Momi on its bound would repeat this project's central mistake.", BOX))
    s.append(P(
        "<b>Can EEG localise a parameter to a region?</b> → <b>Yes, under the coil.</b> One site makes ~1 region "
        "resolvable (median 1, max 3 nodes above 10% of peak sensitivity, 10/10 sites). The hub hypothesis is "
        "refuted and inverted (ρ −0.50). Matched-connectivity nodes inside vs outside the stimulus spot differ 8× "
        "in sensitivity: <b>identifiability follows the stimulus field, not the connectome.</b> Montage design is "
        "spatial coverage, ~1–2 regions per site.", VERDICT_OK))
    s.append(P(
        "<b>New, 12 Dec — does a per-region fit actually reach that?</b> → <b>Yes: 5/5 regions, median error "
        "0.0–0.1%, worst subject 0.2%, no straggler.</b> N = 50, 5 contiguous regions, one coil per region, "
        "per-region a + 8 globals, 8 teachers. The global-a control on the same data is 4800× worse in loss and "
        "identifies 1/5 regions, so the regional structure is real, not extra parameters. A 5-node region recovers "
        "as well as a 17-node one: size does not matter, having a coil on it does. <b>This is the first time in "
        "the project that a fit reached what a bound promised.</b> Caveats: noise-free, student = teacher "
        "equations (an inverse crime), one dedicated coil per region.", VERDICT_OK))
    s.append(P("Decisions needed from William", H2))
    s += bullets([
        "<b>Coupling ruling, final.</b> The log holds three positions (26 Nov, William: non-diffusive primary; "
        "27 Nov: a remote 'keep Laplacian' was withdrawn and William's reinstated; 11 Dec: Laplacian kept on "
        "measured evidence, Momi's form to re-test once the search improves). "
        "Recommendation: confirm the 11 Dec position so the regional work proceeds on the Laplacian without a "
        "standing contradiction in the log.",
        "<b>Order of the three per-region stress tests</b> (section 6): measurement noise, inverse crime removed, "
        "fewer coils than regions. Recommendation: noise first (hours), then the realistic teacher, then the "
        "coil-count test, each against the same fixed thresholds.",
        "<b>Roadmap step 1 (fix the optimiser at two nodes)</b> did not meet its gate and was overtaken: scale "
        "removed the failure. Recommendation: close step 1 as 'not needed at N ≥ 10', keep multi-start as the "
        "lever for Momi's form, and move to step 2 (reproduce Ye's protocols synthetically, break the model one "
        "way at a time).",
        "CDC margins paper: unchanged since v5, still paused at S4 on Q1–Q10.",
    ])
    s.append(PageBreak())

    # ------------------------------------------------------------------ inventory
    s.append(P("1  What we have", H1))
    s.append(T([["Area", "What it is", "Where"],
                ["Simulators", "Network JR teacher identical to neurofe's forward pass; differentiable network "
                               "simulator, now pinned to it by test (rtol 1e-4), with five coupling modes incl. "
                               "Momi 2023's, batched per-row parameters, per-node parameters, and an explicit "
                               "<code>selfterm_hold</code> ablation flag; single-node simulator with virtual TMS",
                 "core/simulator.py, core/diffsim.py, core/node.py, tests/test_diffsim.py"],
                ["Analysis", "Fisher / Cramér–Rao incl. per-node and per-region bounds (region bound = sum of member "
                             "columns); montage scoring and effective-radius tools; profile likelihood; exact fixed "
                             "points; Laplace posterior; stability checks",
                 "scripts/node1v2_study.py, pernode_crb.py, montage.py, effective_radius.py, laplace_calibration.py"],
                ["Fitting", "Batched Adam fits (teacher-major, 5.6× throughput); per-region fit; LM / trust-region "
                            "arms; mu-initialisation scan",
                 "core/fitting.py, scripts/per_region_fit.py, core_study.py, node1v2_lm.py, mu_init.py"],
                ["Reports (PDF)", "Reports and plans; see Table 2", "reports/, paper/node1v2/"],
                ["Plans, notes", "Study plans with pre-registered thresholds; decision log (append-only); literature "
                                 "check of the coupling equations; tool roadmap",
                 "docs/*.txt, reports/DECISIONS.md"],
                ["Data", "PyTepFit leadfield, Schaefer-200 connectome, distances; method papers",
                 "external/pytepfit/, literature/"]],
               [0.12, 0.58, 0.30], "Table 1. Inventory. Results and logs are not in git; the node1v2, coupling, "
                                  "localisation and per-region results live on the machine that ran them."))
    s.append(T([["Report", "Question it answers", "Headline"],
                ["single_node_tms_study.pdf", "What can backprop recover from one node at rest?",
                 "Only k and a; raw parameterisation is a separate failure"],
                ["bifurcation_followup.pdf", "Does the active state fix it?", "p = 150 partly; p = 120 multi-modal"],
                ["single_node_conclusions.pdf", "Final single-node verdict, fixes, posterior",
                 "Recipe + Laplace posterior: accurate and calibrated at p = 150"],
                ["ei_balance_bifurcation_map.pdf", "How do E/I balance and drive shape identifiability?",
                 "Single pulse useless when E dominates; rich protocol restores bounds"],
                ["jr_parameters_explainer.pdf", "What does each parameter mean, which are identifiable?",
                 "Equations, classes, bifurcations, linearised loop gains"],
                ["paper/node1v2/report.pdf", "One node vs two; scale; coupling; localisation (LaTeX, 10 figures)",
                 "N = 2 pathological; N = 10 recovers a, mu, k; coil sets the resolvable region"],
                ["paper_draft.pdf (v0.4)", "The paper, for team comment", "Network section rewritten 12 Dec"],
                ["pd_connectivity_study_plan.pdf", "Can node connections carry PD-type mechanisms? (plan)",
                 "Staged plan with MRI priors"],
                ["closed_loop_framework.pdf", "What problem do control tools let us solve?",
                 "Measure the loop, not its parts; margins, input design, certificates"],
                ["executive_summary.pdf", "This document", "—"]],
               [0.28, 0.38, 0.34], "Table 2. Reports. The per-region result (12 Dec) is in DECISIONS.md and "
                                  "the paper draft; it has no standalone report yet.", font=7.1))
    s.append(PageBreak())

    # ------------------------------------------------------------------ timeline
    s.append(P("2  Everything tested so far, in order", H1))
    s.append(T([["Step", "What was tested", "Result"],
                ["Phase 1 (10 nodes)", "neurofe's procedure on a clean 10-node teacher",
                 "Fail: only k; mu has zero gradient"],
                ["E1–E12 (single node)", "Rest and active states; 12+ stimulation conditions; hold-outs",
                 "Only k, a at rest; p = 150 partly works; hold-out 46–91% error"],
                ["E/I map; fixes; posterior", "Drive × E/I balance; restarts; Laplace, 24 subjects",
                 "E-dominant: no single-pulse information; recipe 7.5% / 4.0%, 96% coverage"],
                ["N0–N2.5 (pre-fix)", "10-node gate, 8 subjects; g clip diagnosis; coupling arms",
                 "Numbers withdrawn: 6/8 subjects' dynamics were a simulator artifact"],
                ["Audit + fix N2.6a (27 Nov)", "Self-term held 1 ms vs per sub-step; regression test",
                 "Fixed; CRB g 0.003% → 1.3% (the 'excellent Laplacian' was the bug); test fails with bug reintroduced"],
                ["N3.0 centred coupling (27 Nov)", "Rate coupling minus resting rate; Fisher gate",
                 "Best bounds; self-referenced centring point ruled out (autograd gradient wrong in sign, 9e3×)"],
                ["Centred training arm (27 Nov)", "8 subjects × 8 restarts at gradient-viable g",
                 "Every parameter 10–41× above its bound; Fisher ranking of couplings does not predict fits"],
                ["Literature check (27 Nov)", "neurofe's coupling vs Momi 2023 eq. 11",
                 "Does not match: no outer sigmoid, no mean input p → stop-and-ask"],
                ["Batched fitting (28 Nov)", "Many fits in one forward pass", "5.6× throughput, bit-equivalent (6e-16)"],
                ["Late-window information (28 Nov)", "CRB by window; loss budget by window",
                 "Late window carries the loop-gain information; plain MSE gives it 7% of the loss"],
                ["Benchmark round 1 (29 Nov)", "Plain MSE vs per-window loss, held-out sites, corrected sim",
                 "Plain MSE already at the floor (held-out 0.11%); the network generalization failure was mostly the "
                 "bug; prediction and parameters fully separated (0.12% vs c1·c2 29%); benchmark saturated"],
                ["node1v2 E1–E4 (30 Nov)", "One node vs two, real anatomy; CRB; Adam fits",
                 "One connection sharpens every shared parameter; g CRB 0.75% but 42% error → search, not information"],
                ["E3c/E3d, optfix 1a (1 Dec)", "1000 iterations; LM and trust-region; g profile",
                 "Stalled; no optimiser converges; Adam does not descend; identifiable but not findable at N = 2"],
                ["<b>Identifiable core P1–P5 (11 Dec)</b>", "16 fresh teachers; full / oracle / nominal arms; N = 2 and 10",
                 "<b>N = 10 reverses N = 2: g 44.7% → 1.6%, held-out 18.7% → 1.2%; a, mu, k identified; "
                 "PARTIAL WIN by rule</b>"],
                ["<b>Coupling C1–C3 (11 Dec)</b>", "Momi's form implemented; each form at its own g*; crossover fits",
                 "<b>Momi 9/9 on bounds, 1/4 on fits; only k robust to the wrong form; keep Laplacian</b>"],
                ["<b>Localisation (11 Dec)</b>", "Montage scoring, N = 100; effective radius at 10 sites",
                 "<b>~1 region per coil; follows the stimulus spot (8× dissociation), not the connectome</b>"],
                ["<b>Per-region fit (12 Dec)</b>", "N = 50, 5 regions, 5 coils, per-region a + 8 globals",
                 "<b>5/5 regions at 0.1%, worst 0.2%; global-a control 4800× worse</b>"]],
               [0.2, 0.33, 0.47], "Table 3. Studies and tests, chronologically (details in reports/DECISIONS.md).",
               font=6.8))

    s.append(T(head=P("Scale and coupling, the two tables that changed the picture", H2),
               rows=[["Median |error|, 16 teachers, all 9 fitted", "a", "b", "g", "c1", "c2", "c3", "c4", "mu", "k",
                      "held-out"],
                     ["N = 2", "2.4%", "33.2%", "<b>44.7%</b>", "43.5%", "56.0%", "12.3%", "27.9%", "2.2%", "2.3%",
                      "18.74%"],
                     ["N = 10", "0.1%", "2.5%", "<b>1.6%</b>", "9.8%", "11.6%", "7.9%", "8.2%", "0.1%", "0.0%",
                      "<b>1.19%</b>"]],
               widths=[0.26, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.11],
               cap="Table 4a. Same teachers, same global parameters, only the network changes (Laplacian, corrected "
                   "simulator, noise-free). Every parameter improves; IDENTIFIED (median ≤ 10% and worst ≤ 25%) "
                   "at N = 10: a, k ungated; a, mu, k under the quality gate.", font=6.9))
    s.append(T(rows=[["Teacher → student (N = 10, 16 teachers)", "Identified", "Held-out", "Final loss"],
                     ["Laplacian → Laplacian", "3 (a, mu, k)", "4.1%", "7.6e-05"],
                     ["Momi → Momi", "1 (k)", "30.5%", "4.0e-03"],
                     ["Laplacian → Momi", "1 (k)", "43.5%", "—"],
                     ["Momi → Laplacian", "2 (a, k)", "48.2%", "—"]],
               widths=[0.4, 0.2, 0.2, 0.2],
               cap="Table 4b. Coupling crossover, each form at its own calibrated g* (g is a potential in one form "
                   "and a firing rate in the other, so a shared g is meaningless). Bounds say Momi's form carries "
                   "more information (9/9 vs 6/9 parameters at CRB ≤ 10%); fits say the opposite, because it is "
                   "4× worse conditioned and the search does not reach it.", font=7.0))

    # ------------------------------------------------------------------ scorecard
    s.append(P("3  The scorecard", H1))
    s.append(T([["Parameter", "Meaning", "Single pulse, rest", "Active, rich + recipe",
                 "Network N = 10, all 9 fitted", "Robust to wrong coupling form", "Regional (N = 50, 5 coils)"],
                ["k", "stimulation gain", "IDENTIFIABLE", "IDENTIFIABLE", "IDENTIFIED (0.0%)", "<b>YES (4/4)</b>",
                 "structurally zero away from a coil"],
                ["a", "excitatory time constant", "IDENTIFIABLE", "IDENTIFIABLE", "IDENTIFIED (0.1%)", "2/4",
                 "<b>5/5 regions, 0.1%</b>"],
                ["mu", "conduction velocity", "—", "—", "IDENTIFIED gated (0.1%)", "1/4", "global"],
                ["b", "inhibitory time constant", "WEAKLY", "IDENTIFIABLE", "median 2.5%, worst fails", "never",
                 "not tested"],
                ["c3·c4", "inhibitory loop", "NOT", "IDENTIFIABLE (4.0%)", "c3 7.9%, c4 8.2%; worst fails", "never",
                 "not tested"],
                ["c1·c2", "excitatory loop", "NOT", "IDENTIFIABLE (7.5%)", "c1 9.8%, c2 11.6%; worst fails", "never",
                 "not tested"],
                ["g", "network coupling", "—", "—", "1.6% median (44.7% at N = 2)", "form-specific quantity",
                 "global"],
                ["A, B, vmax", "PSP sizes, max rate", "NOT (symmetry)", "NOT", "not (fixed)", "—", "—"],
                ["coupling form", "Laplacian vs Momi", "—", "—", "Laplacian wins fits; Momi wins bounds", "—", "—"]],
               [0.11, 0.15, 0.12, 0.14, 0.18, 0.14, 0.16],
               "Table 5. Identifiability by setting. Network and regional columns are matched, noise-free teachers "
               "with the corrected simulator; 'worst fails' means the median passes but at least one of 16 "
               "subjects exceeds 25%.", font=6.7))
    s.append(PageBreak())

    # ------------------------------------------------------------------ what it means
    s.append(P("4  What it means", H1))
    s += bullets([
        "<b>Scale helps, and we had been studying the hardest case.</b> Each extra node returns another delayed "
        "echo and every echo adds information; at N = 10 the search failure that dominated N = 2 is gone. The "
        "project's 'CRB-good-but-backprop-bad' theme was largely a small-network pathology plus one simulator bug.",
        "<b>Prediction and parameters are separate claims, always.</b> Held-out error tracks g (ρ +0.89) and not "
        "the loop gains; a fit can predict to 0.1% with c1·c2 29% off. Good for the clinical goal, fatal for reading "
        "loop gains as biology. Fit everything; interpret only what the per-setting scorecard supports.",
        "<b>Localisation is a protocol-design problem, not a fitting problem.</b> The identifiable region is the "
        "parcel under the coil; tiling the targets tiles the identifiable map. A proposed montage can be scored "
        "before any data is collected (one per-node Jacobian scores every partition), and the per-region fit shows "
        "the bound is reachable when every region has a coil.",
        "<b>Bounds gate, fits decide.</b> Twice this month a Fisher ranking (centred coupling, Momi's form) failed to "
        "predict trained performance. The per-region result is the first time the fit matched the bound, and it "
        "earns that status only because its control arm failed.",
        "<b>Only k survives a wrong coupling form.</b> Any regional read-out of a, mu or the loop gains is "
        "conditional on the coupling assumption until the misspecification tests in section 6 are run.",
        "<b>Implementation details are part of the model.</b> The self-term hold and the 1 ms linearly-interpolated "
        "delay buffer (which ripples the mu landscape) are both simulator-level defects; one is fixed and tested, "
        "the other is a known next fix.",
    ])

    # ------------------------------------------------------------------ review
    s.append(P("5  Review of the latest commit (2ca7f8a, per-region fit)", H1))
    s += bullets([
        "<b>The claim matches the code.</b> <code>scripts/per_region_fit.py</code> does what the log says: 5 "
        "contiguous regions from the true tract-distance matrix, one site per region, per-region a via a region "
        "mask, 8 globals, thresholds fixed in the docstring before running, and a global-a control on identical "
        "data. The success criterion (≥ 2 regions) was met 5/5 with margin.",
        "<b>The control is the right control, and it carries the result.</b> The identification criterion alone is "
        "weak here: the teachers' regional spread is ±50%, so a single global a lands at 8–17% error and nearly "
        "passes the 10% bar (region 0 does, by luck of the draw). The 4800× loss gap is what shows the regional "
        "information is real. The log says this; the paper should lead with it.",
        "<b>Caveats are stated and are the right ones:</b> noise-free, inverse crime, one coil per region, nominal "
        "start, 300 iterations, no restarts. Convergence to 7e-6 makes restarts moot in this case.",
        "<b>Minor.</b> Sites are chosen as the highest within-region connectivity parcel, although the localisation "
        "study found hubness does not help; harmless, but a random member would be the cleaner demonstration. "
        "The run does not save its config and git hash next to the result (CLAUDE.md reproducibility rule); the "
        "seeds are fixed in code, so it is reproducible, just not self-describing.",
        "<b>Process note worth keeping:</b> two self-inflicted delays from loose process-matching patterns are "
        "recorded in the log.",
    ])

    # ------------------------------------------------------------------ next steps
    s.append(T(head=P("6  Next steps", H1), rows=[["#", "Step", "Why", "Effort", "Gate / output"],
                ["1", "Per-region fit under measurement noise (0.42 µV, realistic trial count), same design and "
                      "thresholds", "The 12 Dec result is noise-free", "hours", "≥ 2 regions IDENTIFIED; control "
                                                                               "still fails"],
                ["2", "Per-region fit with the inverse crime removed: teacher at ≤ dt/10 with a different integrator",
                 "CLAUDE.md standing rule; never yet done at network scale", "~1 day", "Same thresholds"],
                ["3", "Fewer coils than regions (3 sites, 5 regions) and a montage-predicted vs fitted comparison",
                 "Tests the ~1-region-per-site exchange rate by fitting", "~1 day", "Fitted resolvability matches "
                                                                                     "the bound's prediction"],
                ["4", "Regional misspecification crossover: Momi teacher, Laplacian student, per-region a",
                 "Only k survived the global crossover; regional a is untested", "~1 day", "Reportable regional "
                                                                                           "parameters under the wrong form"],
                ["5", "Cubic delay interpolation in core/diffsim.py, pinned by test", "Removes the mu landscape "
                                                                                      "ripple (1.26 ms spacing)", "hours",
                 "Zero interior minima along mu; test vs simulator.py"],
                ["6", "Re-test Momi's form with multi-start / best-iterate at N = 10", "It has the information; the "
                                                                                       "search does not reach it",
                 "~1 day", "C3 cells rerun; decision revisited"],
                ["7", "Roadmap step 2: Ye's two protocols on synthetic data, then one misspecification at a time",
                 "Locate which mismatch reproduces the real-data signature", "2–3 weeks", "Which mismatch; what to fix"],
                ["8", "Roadmap step 3: validation, trust report and multi-start into neurofe's fit API",
                 "Every user gets the checks by default", "~2 weeks", "Tests + worked example"],
                ["9", "Real TMS-EEG / CCEP with Ye (leave-one-site-out, split-half ceiling)", "The decisive test",
                 "1–2 weeks", "Real-data hold-out"]],
               widths=[0.04, 0.36, 0.26, 0.1, 0.24],
               cap="Table 6. Steps 1–4 are the regional stress tests and come first; 5 is cheap and unblocks 6; "
                   "7–9 are the roadmap. 20–200 nodes only after 1–3.", font=6.8))

    # ------------------------------------------------------------------ CDC paper
    s.append(P("7  CDC margins paper (control line), status", H1))
    s += bullets([
        "Unchanged since v5: S1–S3 done (fold and modulus margins are identifiable invariants of the small-signal "
        "response; Popov certificates track the margin, small-signal only); S4 passed H1/H2 but margins are not "
        "uniquely precise; paused on Q1–Q10. The reframing stands: hyperexcitability shows up as nearness to a "
        "state switch, not as a small local margin.",
    ])

    # ------------------------------------------------------------------ product
    s.append(P("8  Product-driven view", H1))
    s += bullets([
        "<b>Not productizable:</b> per-patient digital twins; claims about specific synapses; per-edge maps.",
        "<b>Candidate A — a TMS-EEG excitability profile, now with a regional map:</b> per-region excitatory time "
        "constant a under each stimulated site, with k as the one form-robust quantity. Requirements: multi-site "
        "montage designed for coverage (scored by the montage tool before the session), per-subject intensity "
        "calibration, all parameters fitted and only the scorecard subset reported, intervals from a network "
        "posterior (still to build).",
        "<b>Readout design:</b> report loop-level and regional quantities with intervals and the protocol that "
        "makes them identifiable; never report a parameter the crossover test shows is form-dependent without "
        "stating the assumed coupling.",
    ])

    # ------------------------------------------------------------------ housekeeping
    s.append(P("9  Open issues and housekeeping", H1))
    s += bullets([
        "All network, node1v2, coupling, localisation and per-region results are matched, noise-free teachers; "
        "CLAUDE.md asks for a finer-step, different-integrator teacher with noise (step 2 above).",
        "The effective-radius claim depends on the 10 mm Gaussian stimulus spot in anatomy.site_weights; a "
        "different TMS field model rescales it. The transferable claim is 'radius = spot radius'.",
        "GATE = 1.5e-2 in the core study was not pre-registered (it is the median loss of the cohort it selects on); "
        "in-sample gated numbers are not quoted as results.",
        "Results directories for the December runs are not in git; the executive numbers come from DECISIONS.md.",
        "Network Laplace posterior still does not exist, so the gate's coverage criterion cannot be evaluated.",
    ])
    s.append(P("How this summary could be wrong", H2))
    s += bullets([
        "The per-region success is one configuration (N = 50, 5 regions, 5 coils, 8 teachers, noise-free, matched). "
        "The coupling crossover already showed misspecification is where results die, and that test has not been "
        "run regionally.",
        "'Scale reverses the pessimism' is measured at N = 10 with one teacher spread (±50%) and global parameters; "
        "whether it continues to N = 50–200 with per-region parameters beyond a is not yet measured.",
        "The Momi-vs-Laplacian fit comparison may be a statement about our optimiser; the decision is explicitly "
        "provisional on step 6.",
        "The single-node calibration covers 24 well-behaved subjects at one operating point. Product views are "
        "opinions, not measurements.",
    ])
    return s


def main():
    build(content(), OUT, "syn_brain executive summary", f"syn_brain · executive summary · {DATE}")


if __name__ == "__main__":
    main()
