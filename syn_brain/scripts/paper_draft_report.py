"""Build reports/paper_draft.pdf -- the full paper draft, for circulation and comment.

Renders syn_brain/paper/draft_v0.txt brought up to date with the 2026-11-27 simulator audit,
the node1v2 scale study, the coupling comparison, the localisation study and the per-region fit
(all December 2026). The text lives here (as in the other scripts/*_report.py) so that the
circulated PDF has a single source; draft_v0.txt now points at this script.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.paper_draft_report
"""

from __future__ import annotations

import datetime

from syn_brain.core.paths import SYN_ROOT
from syn_brain.core.report_style import (BOX, CAP, H1, H2, SMALL, TITLE, VERDICT_BAD, VERDICT_OK,
                                         P, build, bullets, table)

PDF = SYN_ROOT / "reports" / "paper_draft.pdf"
TODAY = "2026-12-12"


def s_title(s):
    s.append(P("What can connectome-based neural mass models identify from "
               "stimulation-evoked EEG?", TITLE))
    s.append(P("A synthetic teacher&ndash;student analysis of gradient-based Jansen&ndash;Rit fitting",
               H2))
    s.append(P(f"Draft v0.4 &middot; {TODAY} &middot; internal, for team comment &middot; "
               "authorship and framing still to be agreed (section 8)", CAP))

    s.append(P(
        "<b>Status of this draft.</b> Sections 2.1&ndash;2.7 (single node) are complete and "
        "stable. Section 2.8 (network) was <b>rewritten on 2026-12-12</b>: the simulator audit of "
        "2026-11-27 is kept as a result, the network line was restarted from two nodes with a "
        "corrected and test-pinned simulator, scaled to ten nodes, the coupling question was "
        "settled by measurement rather than by choice, and a per-region fit at 50 nodes is the "
        "first result in the study where a gradient fit reaches what the Fisher bound promised. "
        "Every network number in this draft comes from the corrected simulator. Sections 2.9 "
        "(real data) and 2.10 (network uncertainty) are not started. All network results are "
        "matched, noise-free teachers (see 3.7).", BOX))


def s_abstract(s):
    s.append(P("Abstract", H1))
    s.append(P(
        "Connectome-based neural mass models fitted to stimulation-evoked EEG are increasingly "
        "used to draw mechanistic conclusions &mdash; that late TMS-evoked components arise from "
        "recurrent network feedback, or that inhibitory parameters scale cortical excitability. "
        "These conclusions rest on the fitted parameters meaning something. We tested that "
        "directly. A synthetic <i>teacher</i> Jansen&ndash;Rit (JR) model with known parameters "
        "generated EEG responses to virtual stimulation, and a <i>student</i> of identical form "
        "was fitted with the gradient-based (PyTorch, Adam) procedure used in recent work. "
        "Because the truth is known, every fitted value can be checked, and method failure can "
        "be separated from model misspecification."))
    s.append(P(
        "Combining Fisher-information bounds, profile likelihoods and over 400 trained models, "
        "we find that only two parameters &mdash; the stimulation gain and the excitatory "
        "synaptic rate &mdash; are reliably identified. Three more are fixed by exact scaling "
        "symmetries and are conventions rather than measurable quantities. The excitatory and "
        "inhibitory loop strengths are identifiable only as products, only with multi-condition "
        "stimulation, and only when the column operates near firing threshold: at rest a JR "
        "column behaves as a near-linear filter in which these loops are invisible. Fits that "
        "reproduce their training data almost perfectly fail to predict held-out time windows "
        "(46&ndash;91% late-window error with a perfect model and no noise), reproducing the "
        "generalization failures seen on real TMS-EEG and intracranial data <i>without any model "
        "misspecification</i>. Identifiability depends strongly on brain state: excitation-dominant "
        "columns saturate their excitatory loop, and the quiet-to-active transition is bistable. "
        "Richer stimulation not only tightens the bounds but makes the loss surface "
        "discriminative, so the best-fitting model is also the most accurate; with that recipe "
        "and a Laplace posterior, loop strengths are recovered with calibrated uncertainty "
        "(median error 4&ndash;8%, 96% coverage of 90% intervals across 24 synthetic subjects)."))
    s.append(P(
        "At network scale three results reframe the single-node pessimism. First, the published "
        "pipeline's failures are largely failures of the <i>fitting procedure</i> &mdash; raw-valued "
        "parameters, integer-cast delays, single-condition stimulation and single fits &mdash; and "
        "of a simulator discrepancy that a matched teacher&ndash;student test cannot see; with "
        "those fixed, a ten-node network predicts held-out stimulation to ~1% and recovers the "
        "stimulation gain, the excitatory rate and the conduction velocity to ~1%, while the loop "
        "gains remain unidentified and must be fitted anyway (pinning them destroys prediction). "
        "Second, the two-node system is <i>identifiable but not findable</i>: the coupling gain has "
        "a 0.75% bound and no optimiser reaches it; at ten nodes the same teachers recover it to "
        "1.6%, because every additional node returns another delayed echo. Third, the inter-regional "
        "coupling form is an identifiability choice that cannot be read off the fit residual: the "
        "published Laplacian and the paper's own sigmoid-wrapped form were compared at their own "
        "operating points, and only the stimulation gain is robust to assuming the wrong one. "
        "Finally, the identifiable region of a parameter map is the cortex under the coil: one "
        "stimulation site resolves about one region, independent of connectivity, and a 50-node "
        "fit with one site per region recovers all five regional excitatory rates to 0.1%. "
        "Localisation is a stimulation-protocol design problem, and it can be scored before data "
        "are collected.",))
    s.append(P("[TODO] all network results are noise-free and matched; revise once the regional "
               "stress tests (noise, inverse crime removed, fewer coils than regions) are run.", CAP))


def s_intro(s):
    s.append(P("1&nbsp;&nbsp;Introduction", H1))
    s.append(P("1.1&nbsp;&nbsp;Context", H2))
    s.extend(bullets([
        "Whole-brain neural mass models (NMMs) on a diffusion-MRI connectome are a standard tool "
        "for interpreting TMS-EEG and intracranial (CCEP) stimulation responses "
        "[Momi 2023; Momi 2025; David &amp; Friston 2003].",
        "Gradient-based fitting through automatic differentiation made subject-specific fitting "
        "fast and scalable [Griffiths 2022].",
        "Published conclusions increasingly rest on fitted values and on in-silico manipulation "
        "of fitted models (&ldquo;virtual lesions&rdquo;): late TEP components (&gt;100 ms) "
        "attributed to recurrent network feedback [Momi 2023]; an excitability gradient across "
        "the cortical hierarchy attributed to differential recurrence [Momi 2025].",
    ]))
    s.append(P("1.2&nbsp;&nbsp;The problem", H2))
    s.extend(bullets([
        "A model that reproduces data well may do so with many different parameter sets "
        "(non-identifiability, &ldquo;sloppiness&rdquo;) [Gutenkunst 2007; Raue 2009].",
        "Validation in this literature is mostly reproduction of the <i>training</i> data "
        "(Pearson correlation, PCI); held-out tests are rare. Where they have been run on real "
        "data, fitted models failed: TMS-EEG temporal hold-out r = 0.054 (vs 0.87 in-window); "
        "CCEP temporal hold-out r = 0.258 (vs 0.81); held-out stimulation site r = 0.08&ndash;0.18 "
        "(vs 0.73&ndash;0.78 in-sample). [TODO: cite Ye's analysis; confirm numbers and datasets]",
        "On real data, three explanations cannot be told apart: non-identifiability, optimization "
        "failure, or model misspecification. That is what the synthetic design separates.",
    ]))
    s.append(P("1.3&nbsp;&nbsp;Approach", H2))
    s.append(P(
        "Synthetic teacher&ndash;student design: the truth is known, so method failures can be "
        "separated from misspecification. We start with the smallest unit &mdash; a single JR "
        "column with a real leadfield read-out, where everything can be analysed exactly &mdash; "
        "then move to a 10-node network with the cleaned-up fitting."))


def s_single_node(s):
    s.append(P("2&nbsp;&nbsp;Results", H1))

    s.append(P("2.1&nbsp;&nbsp;A teacher&ndash;student framework&nbsp;&nbsp;[FIG 1]", H2))
    s.extend(bullets([
        "<b>Teacher:</b> JR column (neurofe's equations, nominal parameters), Euler 0.1 ms, read "
        "out through a real 62-channel leadfield column (PyTepFit anatomy); EEG in microvolts. "
        "The simulator matches neurofe's forward pass to 5e-15 &micro;V.",
        "<b>Student:</b> identical form, fitted by Adam through the simulator, from random starts "
        "(&plusmn;50%).",
        "<b>Virtual TMS:</b> 12 conditions (amplitudes 250&ndash;4000; 2/10/30 ms pulses; paired "
        "pulses at 30 and 100 ms; 10 Hz train; injection into excitatory and inhibitory "
        "populations; tonic background drive). Protocols combine conditions (single pulse; "
        "DOSE = 3 amplitudes; RICH = 6 conditions including E+I injection).",
        "<b>Noise:</b> noise-free (best case) and 0.42 &micro;V, the baseline noise of real "
        "trial-averaged TMS-EEG.",
    ]))

    s.append(P("2.2&nbsp;&nbsp;At rest, a JR column is a near-linear filter&nbsp;&nbsp;[FIG 2]", H2))
    s.append(P(
        "With no background input the pyramidal membrane potential rests at E &minus; I = "
        "&minus;1.9 mV, far below threshold (v0 = 6 mV); the sigmoid slope is 0.03 of a possible "
        "0.70. Consequently the P1 amplitude (15.1 &micro;V) is set by k&middot;A alone "
        "(elasticity +0.99 / +1.02); P1 latency (15 ms) by the excitatory rate a alone "
        "(&minus;0.64); the dose ratio is 0.99 and the paired-pulse ratio 1.00 (responses scale "
        "and superpose); and the whole E&ndash;I loop leaves only a 0.61 &micro;V late dip, "
        "comparable to the real noise floor."))
    s.append(P(
        "The linearisation explains why: V(s) = A k H<sub>a</sub>(s) U(s) / "
        "(1 &minus; A S' H<sub>a</sub>(s)[L<sub>E</sub> H<sub>a</sub>(s) &minus; "
        "L<sub>I</sub> H<sub>b</sub>(s)]), with L<sub>E</sub> = A c1 c2 S'<sub>E</sub> and "
        "L<sub>I</sub> = B c3 c4 S'<sub>I</sub>. The data constrain only A&middot;k, a, b and the "
        "loop gains &mdash; each multiplied by sigmoid slopes that are tiny at rest."))

    s.append(P("2.3&nbsp;&nbsp;Exact symmetries and sloppy directions&nbsp;&nbsp;[FIG 3]", H2))
    s.append(P(
        "Two near-exact symmetries leave the EEG unchanged (&lt;1.5 &micro;V out of 60 &micro;V "
        "for scale factors 0.7&ndash;1.5; the residual comes only from the tanh input bounds): "
        "(A, B)&times;&lambda; with (c1&hellip;c4, k)/&lambda; (&ldquo;bigger synapses&rdquo; = "
        "&ldquo;more synapses&rdquo;), and vmax&times;&lambda; with (A, B)/&lambda; and "
        "k&times;&lambda;. <b>A, B and vmax are therefore conventions, not measurable "
        "quantities.</b>"))
    s.append(table([
        ["Protocol", "k", "a", "b", "c1", "c2", "c3", "c4"],
        ["Single neurofe-style pulse", "0.89%", "2.5%", "14%", "56%", "112%", "129%", "252%"],
        ["RICH (6 conditions)", "&mdash;", "&mdash;", "0.15%", "7.5%", "11%", "25%", "51%"],
    ], [0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12]))
    s.append(P("Cram&eacute;r&ndash;Rao bounds at 0.42 &micro;V noise. Fisher eigenvalues span "
               "5&ndash;6 orders of magnitude (sloppy). Products (c1&middot;c2, c3&middot;c4) are "
               "far better constrained than ratios.", CAP))

    s.append(P("2.4&nbsp;&nbsp;Backpropagation recovers stiff parameters and leaves the rest where "
               "it started&nbsp;&nbsp;[FIG 4]", H2))
    s.append(P(
        "Across 402 single-node models (E1&ndash;E8), median <i>progress</i> toward the truth "
        "(1 = reached, 0 = unmoved) was: k 0.99, a 0.95, b 0.76, c3 0.61, c4 0.16, c1 &minus;0.04, "
        "c2 &minus;0.68 &mdash; c2 moves <i>away</i> from the truth, absorbing residual error. "
        "Final relative loss ~2e-5, far below the noise-equivalent threshold: the optimizer finds "
        "an EEG indistinguishable from the teacher's, with the wrong circuit."))
    s.append(P(
        "<b>The parameterisation alone explains much of the published failure.</b> Adam on raw "
        "values (lr 0.05, as published) moves every parameter by ~0.05 per step &mdash; 0.05% of "
        "a or c1 but 0.5% of k. On identical data and starts, log-scaled parameters reach ~250&times; "
        "lower final loss; error on a is 9.5% vs 0.6%, on k 2.5% vs 0.07%. This by itself accounts "
        "for &ldquo;k recovered, everything else stuck&rdquo; in network fits.", BOX))

    s.append(P("2.5&nbsp;&nbsp;Good fits do not generalize, even with a perfect "
               "model&nbsp;&nbsp;[FIG 5]", H2))
    s.append(table([
        ["Prediction target", "Error"],
        ["Held-out stimuli, whole window", "0.5&ndash;5% (dominated by P1, set by k and a)"],
        ["Late window (&gt;60 ms), training stimuli", "5&ndash;30%"],
        ["Temporal hold-out (fit 0&ndash;60 ms), single pulse", "5.2% &rarr; 91%"],
        ["Temporal hold-out, DOSE / RICH", "95% / 28%"],
        ["Active state (p = 150): temporal hold-out", "46%"],
        ["Active state: held-out amplitude", "24%"],
    ], [0.52, 0.48]))
    s.append(P("Noise-free, perfect model. Median Pearson stays 0.81&ndash;0.94 because the late "
               "<i>shape</i> survives while its amplitude is wrong (worst start r = 0.02): "
               "Pearson alone substantially overstates the fit.", CAP))
    s.append(P(
        "Which parameter errors matter? Per-model parameter error correlates with generalization "
        "error for the identifiable quantities (a &rho; = 0.78, c3&middot;c4 0.71, b 0.65, "
        "c1&middot;c2 0.51, k 0.47) but not for individual c1 (&rho; = &minus;0.14) &mdash; "
        "exactly as the linear theory predicts, since c1 enters only through c1&middot;c2. "
        "<b>The real-data generalization failures of section 1.2 are what this method produces "
        "with no misspecification at all.</b>"))

    s.append(P("2.6&nbsp;&nbsp;Brain state determines identifiability&nbsp;&nbsp;[FIG 6]", H2))
    s.append(P(
        "Background drive p (mean afferent input, absent in diffusively coupled networks): above "
        "p &asymp; 115 the resting state jumps to an active, alpha-resonant branch "
        "(E &minus; I &asymp; v0, slope 0.70) and the single-pulse bound on c3 falls from 129% to "
        "4.7%. Sweeping an E/I balance multiplier m against p on a 15&times;19 grid:"))
    s.append(table([
        ["Region", "c1&middot;c2, single pulse &rarr; RICH", "c3&middot;c4, single pulse &rarr; RICH"],
        ["Balanced", "24% &rarr; 9%", "22% &rarr; 5%"],
        ["E-dominant", "2807% &rarr; 19%", "3329% &rarr; 10%"],
        ["I-dominant", "110% &rarr; 15%", "36% &rarr; 4%"],
    ], [0.24, 0.38, 0.38]))
    s.append(P("Median Cram&eacute;r&ndash;Rao bounds by region. The E-dominant failure has a "
               "clean mechanism: the excitatory interneurons saturate (sigmoid slope 0.000 vs "
               "0.106 balanced, 0.300 I-dominant), so c1&middot;c2 cannot affect the output at "
               "all.", CAP))
    s.extend(bullets([
        "<b>Bistability and hysteresis.</b> At balance, quiet and active states coexist for "
        "p &isin; [36.5, 114.6): a column switched on stays active down to p &asymp; 40&ndash;50 "
        "while a fresh start at the same drive is quiet. A student with slightly wrong parameters "
        "can sit on the other branch; near the fold, fits are multi-modal (at p = 120, "
        "c3&middot;c4 error 52&ndash;59% against a 17% bound, and warm-starting through the "
        "transition makes fits bimodal rather than better).",
        "<b>Integrator effects near the Hopf boundary.</b> At m = 1, p = 270 the equations are "
        "weakly stable, but neurofe's 0.1 ms Euler step sustains a 1.2 mV oscillation that decays "
        "with a 10&times; finer step; genuine limit cycles (m = 0.8) are unchanged. "
        "<i>Discretisation can manufacture dynamics.</i> This recurs decisively at network scale "
        "(section 2.8).",
        "<b>Across subjects</b> (4 teachers &plusmn;30%, p = 150): c3&middot;c4 7&ndash;28%, "
        "c1&middot;c2 13&ndash;95%.",
    ]))

    s.append(P("2.7&nbsp;&nbsp;Richer stimulation makes the loss surface "
               "discriminative&nbsp;&nbsp;[FIG 7]", H2))
    s.append(P(
        "In the hardest case (E-dominant, 20 restarts), with a single pulse the final loss does "
        "<i>not</i> predict c1&middot;c2 accuracy (Spearman &rho; = +0.09, p = 0.70) &mdash; the "
        "single best-fitting model had 64% error. With RICH, loss predicts accuracy "
        "(&rho; = +0.83, p &lt; 0.001) and the lowest-loss start is the most accurate (3.1%). "
        "<b>Richer stimulation does not merely tighten bounds; it makes &ldquo;which fit looks "
        "best&rdquo; a trustworthy question.</b> Hard box bounds on c1&ndash;c4, by contrast, "
        "roughly double the error (26.2% &rarr; 63.6%) despite containing the truth."))
    s.append(P(
        "<b>Calibrated uncertainty.</b> Laplace posterior (MAP + Fisher covariance) across 24 "
        "synthetic subjects (all 7 parameters perturbed &plusmn;30%, screened for a stable active "
        "state at p = 150), RICH protocol, 15 restarts begun from <i>population-nominal</i> values "
        "&mdash; blind to each subject's truth &mdash; lowest loss selected: median |error| "
        "c1&middot;c2 7.5%, c3&middot;c4 4.0%; 90% interval coverage 96% (23/24) for both. "
        "A small systematic bias remains (&minus;5.9%, p = 0.014; &minus;3.3%, p = 0.023; 18/24 "
        "estimates too low), most likely a winner's curse from selecting the best of many "
        "restarts.", VERDICT_OK))
    s.append(P("[TODO] test whether the bias grows with restart count and whether selecting on a "
               "held-out condition removes it; extend calibration to E-dominant and "
               "near-transition states.", CAP))


def s_network(s):
    s.append(P("2.8&nbsp;&nbsp;Network scale&nbsp;&nbsp;[FIG 8&ndash;10]", H2))

    s.append(P("The simulator audit, kept as a result", H2))
    s.append(P(
        "<code>core/diffsim.py</code>, the differentiable simulator used for all network work, "
        "computed the Laplacian coupling &mdash; <i>including</i> its instantaneous self term "
        "&minus;g&middot;d<sub>i</sub>&middot;E<sub>i</sub> &mdash; once per 1 ms sample and held "
        "it across the ten 0.1 ms Euler sub-steps; neurofe and <code>core/simulator.py</code> "
        "recompute it every sub-step. The self term is a high-gain negative feedback loop, so "
        "holding it turns it into a delayed one: 6 of 8 gate teachers diverged at 56&ndash;72 Hz "
        "under the held version, 1 of 8 under neurofe's semantics (teacher 3, genuine). The "
        "artifact's resonance was a strong, parameter-sensitive signal, so the pre-fix Fisher "
        "bounds (g 0.003%) were reading numerics: corrected, g 1.3%, c2 7.7%. The pre-fix network "
        "gate (a 0.3%, k 0.7%, g 27%) and the pre-fix coupling comparison are withdrawn. The input "
        "clip hid the bug (largest observable difference 0.028 &micro;V with the clip on; 26.7&times; "
        "with it off). <code>tests/test_diffsim.py</code> now pins diffsim to the reference "
        "simulator at rtol 1e-4 and fails with the bug reintroduced; an explicit "
        "<code>selfterm_hold</code> flag reproduces it on demand.", VERDICT_BAD))
    s.append(P(
        "<b>This belongs in the paper as a result, not an erratum.</b> A sample-and-hold of a "
        "high-gain term inside an otherwise standard integrator manufactured a g-dependent "
        "instability that looked exactly like a property of the model, and a matched "
        "teacher&ndash;student test cannot see it because both sides share the error. Pin any "
        "differentiable re-implementation to a reference implementation by test. A second, "
        "milder defect of the same family remains: the 1 ms delay buffer is read by linear "
        "interpolation, which ripples the loss along &mu; with 1.26 ms spacing (no interior minima "
        "once smoothed); cubic interpolation is the planned fix.", BOX))

    s.append(P("What one connection does, and why two nodes are the hardest case", H2))
    s.append(P(
        "Rather than add analysis on top of a contested record, the network line was restarted "
        "at the smallest system in which coupling exists: Schaefer parcels 0 and 199 (true tract "
        "164.8 mm, true leadfield columns), with the one-node arm the same parcel alone. One "
        "connection sharpens the bound on <i>every</i> shared parameter (c2 9&times;, c3 13&times;, "
        "c4 10&times;) and takes g and &mu; from identically zero Jacobian columns to 0.75% and "
        "0.040%. Yet Adam lands at 42&ndash;46% on g, stalls from iteration ~100 (1000-iteration "
        "trajectories), and no optimiser tried &mdash; Adam at two learning rates, "
        "Levenberg&ndash;Marquardt, preconditioned trust-region &mdash; reaches the zero-residual "
        "optimum that exists by construction (noise-free, matched); two subjects terminate on "
        "scipy's own criteria at provably non-optimal points. From the <i>true</i> parameters with "
        "g 15% off, Adam raises the loss in 9 of 12 fits and sends c2 to +1300%. The two-node "
        "problem is <b>identifiable but not findable</b>, and the estimate of g moves with the "
        "learning-rate schedule, which is itself the finding."))
    s.append(table([
        ["Median |error|, 16 teachers, all 9 fitted", "a", "b", "g", "c1", "c2", "c3", "c4", "&mu;", "k",
         "held-out"],
        ["N = 2", "2.4%", "33.2%", "<b>44.7%</b>", "43.5%", "56.0%", "12.3%", "27.9%", "2.2%", "2.3%", "18.74%"],
        ["N = 10", "0.1%", "2.5%", "<b>1.6%</b>", "9.8%", "11.6%", "7.9%", "8.2%", "0.1%", "0.0%", "<b>1.19%</b>"],
    ], [0.26, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.11], font=6.9))
    s.append(P(
        "Same sixteen teachers (<code>draw_teacher</code> bit-identical at both scales), same nine "
        "global parameters, Laplacian coupling, corrected simulator, noise-free; only the network "
        "changes. Every parameter improves and held-out prediction improves 16&times;. The "
        "mechanism is the one the two-node bound showed: each extra node returns another delayed "
        "echo and every echo adds information. We had been studying the hardest case and "
        "mistaking it for the general one. [FIG 8]", CAP))

    s.append(P("The identifiable core, against a pre-registered rule", H2))
    s.append(P(
        "The rule (fixed 2026-11-30, fresh cohort seeds 200&ndash;215 used for no design choice): "
        "a parameter is IDENTIFIED iff median |error| &le; 10% and worst subject &le; 25%; WIN iff "
        "&ge; 2 parameters identified in the realistic arm <i>and</i> that arm generalizes (held-out "
        "&le; 5%). At N = 10 the nominated arm (core {a, &mu;, k} fitted, nuisance pinned at nominal) "
        "identifies a 1.5% / 18.8%, &mu; 0.9% / 4.2%, k 0.8% / 10.8% but predicts held-out "
        "amplitudes at 17.3%: <b>PARTIAL WIN</b>, reported unrounded. The arm the plan did not "
        "nominate &mdash; all nine fitted freely from nominal, handed nothing &mdash; identifies a and "
        "k ungated (a, &mu;, k under a quality gate that accepts 15/16 fits) and generalizes at "
        "1.19%. Pinning the unidentifiable parameters leaves an irreducible misspecification floor; "
        "free nuisance parameters absorb it even though their fitted values are meaningless. "
        "<b>Fit everything; interpret little.</b> A one-dimensional &mu; scan before fitting (no "
        "truth used) is a fix for the small-network pathology and roughly neutral at N = 10.", BOX))

    s.append(P("Which coupling? Measured instead of chosen", H2))
    s.append(P(
        "neurofe ships g&middot;(&Sigma;<sub>k</sub> w<sub>jk</sub>E<sub>k</sub>(t&minus;&tau;) "
        "&minus; d<sub>j</sub>E<sub>j</sub>(t)): linear in E, unbounded, with a self term that has no "
        "anatomical counterpart. Momi 2023 eq. 11 specifies g&middot;S(&Sigma;<sub>k&ne;j</sub> "
        "w<sub>jk</sub>E<sub>k</sub>(t&minus;&tau;)): sigmoid outermost, bounded in [0, v<sub>max</sub>], "
        "no self term, and a mean input p that neurofe omits. That form had never been implemented "
        "(it is not the rate-based form with the sigmoid inside the sum: S(&Sigma;) &ne; &Sigma;S). "
        "It was added on 2026-12-11 with the four pre-existing modes verified bit-identical. Two "
        "facts dictate the design: g is a potential in one form and a firing rate in the other, so "
        "a shared g is meaningless (at neurofe's nominal g = 1000 with the clip off, Momi's coupling "
        "is pinned at exactly v<sub>max</sub> with a ~1e-11 gradient); and an unconstrained argmax "
        "of sensitivity chases divergence, so each form's g* is the most sensitive <i>clip-off "
        "stable</i> operating point (Laplacian g* = 30, Momi g* = 100)."))
    s.append(table([
        ["Teacher &rarr; student (N = 10, 16 teachers, own g*)", "Identified", "Held-out", "Final loss"],
        ["Laplacian &rarr; Laplacian", "3 (a, &mu;, k)", "4.1%", "7.6e-05"],
        ["Momi &rarr; Momi", "1 (k)", "30.5%", "4.0e-03"],
        ["Laplacian &rarr; Momi", "1 (k)", "43.5%", "&mdash;"],
        ["Momi &rarr; Laplacian", "2 (a, k)", "48.2%", "&mdash;"],
    ], [0.42, 0.2, 0.18, 0.2]))
    s.append(P(
        "Information: Momi's form resolves 9/9 parameters at CRB &le; 10% against the Laplacian's 6/9, "
        "because the Laplacian is linear in E so the c1&middot;c2 / c3&middot;c4 product degeneracy is "
        "exact there &mdash; the one structural non-identifiability in this study that no optimiser "
        "could touch; a nonlinearity outside the sum breaks it. Fits: the opposite. Pre-registered "
        "verdicts: <b>only k is robust to the wrong form</b> (4/4 cells; a 2/4, &mu; 1/4, b and "
        "c1&ndash;c4 never); prediction fails under misspecification if the truth is Laplacian and "
        "Momi is assumed (10.6&times;); the Laplacian is preferred because it wins both when it is "
        "right (3 vs 1) and when it is wrong (2 vs 1). The verdict is provisional: Momi's matched "
        "fits converge 52&times; worse and it is 4&times; worse conditioned, so 'Momi is worse' may "
        "be a statement about our search. Choosing it on its bound would repeat this study's "
        "central mistake. [FIG 10]", CAP))

    s.append(P("Localisation: identifiability follows the coil, not the connectome", H2))
    s.append(P(
        "The nine parameters above are global. Whether EEG can place a parameter in a region is a "
        "Cram&eacute;r&ndash;Rao question answerable before fitting, and a structural shortcut makes it "
        "cheap: a region parameter is shared by its members, so its Jacobian column is the sum of "
        "the member columns (verified to 1e-7), and one per-node Jacobian per montage scores every "
        "candidate partition. 'How many regions?' is a measurement, and it is the same question as "
        "'where do we stimulate'."))
    s.append(table([
        ["Per-node CRB, N = 10", "1 site (node 0)", "3 sites (0, 3, 7)"],
        ["a @ node 3", "3.38%", "<b>0.199%</b>"],
        ["a @ node 7", "18.5%", "<b>0.315%</b>"],
        ["contrast (a@3 &minus; a@7)", "18.8%", "<b>0.373%</b>"],
        ["k @ nodes 3, 7", "&infin;, &infin;", "<b>0.194%, 0.298%</b>"],
        ["global a (for scale)", "0.493%", "0.149%"],
    ], [0.4, 0.3, 0.3]))
    s.append(P(
        "With one coil, k is structurally unmeasurable at every unstimulated node (zero stimulus mask, "
        "identically zero Jacobian column): no optimiser, prior or recording length can manufacture "
        "it. Three sites take k@3, k@7 from &infin; to 0.2&ndash;0.3% and sharpen the a contrast "
        "50&times;, while the global bound improves only 3.3&times; over the same threefold recording: "
        "illumination, not data volume. [FIG 9]", CAP))
    s.append(P(
        "<b>Effective radius</b> (N = 100, parameter a, 10 sites spanning a 9&times; range of SC degree): "
        "peak sensitivity is at the stimulated parcel in 10/10 sites; nodes retaining &ge; 10% of "
        "peak: min 1, median 1, max 3. The hub hypothesis is refuted and inverted (Spearman of SC "
        "degree vs best off-site sensitivity &minus;0.50). The decisive dissociation: two nodes with "
        "identical connectivity to a site (SC 0.023) differ 8&times; in sensitivity according to "
        "whether they lie inside the Gaussian stimulus spot. Resolvable regions at CRB &le; 10% "
        "grow at ~1&ndash;2 per site (1 &rarr; 2, 2 &rarr; 3, 4 &rarr; 8, 8 &rarr; 15) and do not "
        "accelerate; a data-driven partition from Jacobian confusability beats the anatomical one "
        "(2.3% vs 134% at a two-region split). Caveat: the radius is set by the 10 mm Gaussian spot "
        "in <code>anatomy.site_weights</code>; the transferable claim is 'radius = spot radius'."))

    s.append(P("Per-region fitting reaches the bound", H2))
    s.append(table([
        ["Region (nodes, site)", "Regional arm: median / worst", "", "Global-a control: median / worst", ""],
        ["0 (10, 43)", "0.1% / 0.2%", "ID", "8.3% / 17.0%", "ID"],
        ["1 (9, 33)", "0.0% / 0.2%", "ID", "13.5% / 69.5%", "&mdash;"],
        ["2 (17, 20)", "0.0% / 0.2%", "ID", "17.1% / 27.9%", "&mdash;"],
        ["3 (9, 21)", "0.1% / 0.2%", "ID", "10.7% / 39.8%", "&mdash;"],
        ["4 (5, 35)", "0.1% / 0.2%", "ID", "16.7% / 25.8%", "&mdash;"],
        ["regions IDENTIFIED", "<b>5/5 SUCCESS</b>", "", "1/5 FAIL", ""],
        ["final loss, median", "6.90e-06", "", "3.34e-02 (4800&times; worse)", ""],
    ], [0.24, 0.26, 0.08, 0.32, 0.1]))
    s.append(P(
        "N = 50, five spatially contiguous regions from the true tract-distance matrix, one site per "
        "region (the exchange rate the montage study measured), per-region a plus the 8 remaining "
        "global parameters = 13, 8 teachers with &plusmn;50% regional spread, 300 Adam iterations, "
        "noise-free, thresholds fixed before running (median &le; 10% and worst &le; 25%; success at "
        "&ge; 2 regions). Every region recovers with no straggler &mdash; the failure mode that killed "
        "every earlier gate. The control carries the result: the teachers' regional spread is wide "
        "enough that a single global a lands at 8&ndash;17% and nearly passes the bar (region 0 does, "
        "by luck of the draw); the 4800&times; loss gap shows the regional information is real. "
        "A 5-node region recovers as well as a 17-node one: size does not matter, having a coil on "
        "it does. This confirms the effective-radius result by <i>fitting</i> rather than by a bound, "
        "the step this study has repeatedly found to fail. It is the best possible case (noise-free, "
        "inverse crime, one coil per region) and establishes identifiable <i>and</i> findable when "
        "each region is directly stimulated, not survival under noise, misspecification or fewer "
        "coils than regions.", CAP))

    s.append(P("2.8b&nbsp;&nbsp;Does teacher&ndash;student learning generalize?", H2))
    s.append(table([
        ["Generalize to&hellip;", "Single node", "Network (corrected simulator)"],
        ["Other amplitudes / pulse shapes (whole response)",
         "yes: 0.5&ndash;5% at rest; up to 24% active",
         "N = 10: 1.19% (all 9 fitted); 17% with nuisance pinned; 18.7% at N = 2"],
        ["Other stimulation sites (whole response)", "&mdash;",
         "yes: 0.11% median, 8 teachers, 4 held-out sites (2 of 8 teachers at 2&ndash;5%)"],
        ["The late response (&gt;~60 ms)",
         "<b>no</b>: 5&ndash;30% even on training stimuli; 46&ndash;91% trained on the early "
         "window only", "0.40% held-out late window vs 0.70% analytic floor; the pre-fix failure "
                        "was mostly the simulator bug"],
        ["Under the wrong coupling form", "&mdash;",
         "<b>no</b> if the truth is Laplacian and Momi is assumed (4.1% &rarr; 43.5%)"],
        ["Another brain state", "<b>no</b>: 15&ndash;30% (late window)", "not tested"],
    ], [0.28, 0.32, 0.4]))
    s.append(P(
        "Reading: prediction and parameters have fully separated. Held-out error tracks g "
        "(Spearman +0.89) and not the loop gains (+0.09 to +0.26); a fit can predict held-out sites to "
        "0.12% with c1&middot;c2 29% off. The loop gains compensate for one another, so their error "
        "is nearly free in prediction, whereas an error in g shows up directly. Benign for a "
        "predictor, fatal for reading loop gains as biology. The late-window cost-function "
        "hypothesis (the late window carries the loop-gain information yet receives 7% of a plain "
        "MSE loss) was real but not binding: plain MSE already reaches the information floor, and "
        "a per-window loss is 2&times; worse.", CAP))

    s.append(P("2.9&nbsp;&nbsp;Real data&nbsp;&nbsp;[TODO]", H2))
    s.append(P(
        "Ye's temporal and cross-site hold-out on the public TMS-EEG dataset (and CCEP), run with "
        "the published procedure <i>and</i> with the cleaned-up fitting. This is the decisive "
        "test: the matched synthetic benchmark has saturated (held-out sites to 0.1%), so synthetic "
        "matched conditions can no longer distinguish a good pipeline from a bad one; only "
        "misspecification (teacher &ne; student) and real data remain informative."))

    s.append(P("2.10&nbsp;&nbsp;Uncertainty-aware estimation&nbsp;&nbsp;[partly TODO]", H2))
    s.append(P(
        "The Laplace posterior is validated at the single node (section 2.7). Porting it to the "
        "network is outstanding, and is a pre-registered criterion of the network gate that cannot "
        "currently be evaluated. Simulation-based inference is a candidate for the non-Gaussian "
        "posteriors near transitions."))


def s_discussion(s):
    s.append(P("3&nbsp;&nbsp;Discussion", H1))

    s.append(P("3.1&nbsp;&nbsp;What TMS-EEG can and cannot tell a JR model", H2))
    s.append(table([
        ["", "Parameters"],
        ["<b>Reliable</b>", "how strongly cortex responds (k&middot;A); how fast excitatory "
         "synapses act (a); inhibitory kinetics (b) with the right protocol"],
        ["<b>Conditional</b>", "loop strengths &mdash; only as products, only in an active state, "
         "only with multi-condition stimulation; then recoverable with calibrated uncertainty in "
         "well-behaved states, but not when excitation dominates"],
        ["<b>In networks</b>", "at ten nodes, a, &mu; and k to ~1% and held-out prediction to ~1% "
         "when all nine parameters are fitted; g to 1.6% (44.7% at two nodes); loop gains 8&ndash;12% "
         "median with failing worst cases; only k survives a wrong coupling form"],
        ["<b>Regionally</b>", "the excitatory rate a under each stimulated site (5/5 regions to 0.1% "
         "with one coil per region, noise-free); k is structurally absent away from a coil; the "
         "resolvable map is the stimulated map"],
        ["<b>Never</b>", "synapse strength vs number (A, B vs c's); maximum firing rate; the "
         "c1-vs-c2 split"],
    ], [0.17, 0.83]))

    s.append(P("3.2&nbsp;&nbsp;The published failures are mostly fixable", H2))
    s.append(P(
        "Raw parameterisation (~250&times; worse loss), integer delays (no gradient for &mu;), "
        "single-condition stimulation and single fits explain most of the published procedure's "
        "failure. Fixing them recovers a 10-node network's global parameters in the clean case. "
        "Open: the late window, realistic data, per-edge gains (tiers S2/S3)."))

    s.append(P("3.3&nbsp;&nbsp;Estimation, not information, is the recurring bottleneck", H2))
    s.append(P(
        "At every scale &mdash; single node in hard states, two nodes for g, Momi's coupling form "
        "at ten nodes &mdash; Fisher bounds said the answer was in the data while gradient fits "
        "missed it, and twice a Fisher ranking of model forms (centred coupling, Momi's form) failed "
        "to predict trained performance. Bounds gate; fits decide. Three levers helped: stimulation "
        "intensity matched to the subject, restarts with lowest-loss selection, and &mdash; the "
        "largest &mdash; scale, since each additional node adds information that makes the search "
        "tractable. The two-node case is identifiable but not findable with any optimiser tried; "
        "at ten nodes the same problem is routine. Multi-start and best-iterate selection remain "
        "the lever for Momi's form. [TODO: test]"))

    s.append(P("3.4&nbsp;&nbsp;Model-form choices are identifiability choices", H2))
    s.append(P(
        "The coupling comparison (section 2.8) makes a point that generalises beyond this model "
        "family. The published Laplacian is linear in the coupled potential, which makes the "
        "c1&middot;c2 / c3&middot;c4 product degeneracy exact and leaves the loop gains "
        "structurally unresolvable; the paper's own sigmoid-wrapped form breaks that degeneracy and "
        "carries more information, yet delivers fewer answers under gradient fitting because it is "
        "worse conditioned. Neither the bound nor the fit residual settles the choice: a student "
        "with the wrong coupling form fits about as well while recovering a, &mu; and the loop "
        "gains differently, and only the stimulation gain is robust across all four "
        "teacher&ndash;student cells. The practical consequence is that any reported parameter "
        "other than k must state the coupling form it assumes, and that the form should be "
        "chosen on physiological grounds and then made findable (operating point, search), "
        "not chosen because it is convenient to fit."))


    s.append(P("3.5&nbsp;&nbsp;Implications for published mechanistic conclusions", H2))
    s.extend(bullets([
        "<b>Late TEP components as network recurrence</b> (virtual lesions): in a quiet JR column "
        "late activity must come from the network, but an <i>active</i> column rings locally for "
        "~0.5 s. The attribution therefore depends on the operating point and on the least "
        "identifiable (late-window) parameters. Virtual-lesion conclusions should be shown to "
        "hold across the set of equally good fits.",
        "<b>Fitted inhibitory time constants correlating with TEP features</b>: b is the "
        "best-behaved inhibition-related parameter, but it directly sets late-dip amplitude, so "
        "part of the correlation is built into the fit (the original authors note the effect does "
        "not survive correction).",
        "<b>Fitted connectomes that stay at their tractography prior</b> (Momi 2025) are the "
        "expected outcome when per-edge weights are not identifiable; conclusions then reflect "
        "the prior rather than the data.",
        "<b>Tone.</b> These papers' data-level findings and tools are unaffected; the question is "
        "which model-based inferences are supported. [TODO: agree framing with co-authors]",
    ]))

    s.append(P("3.6&nbsp;&nbsp;Recommendations", H2))
    s.extend(bullets([
        "Report validation beyond training-data fit: temporal hold-out, held-out stimulation "
        "site, held-out stimulus. Do not rely on Pearson correlation.",
        "Optimise log-scaled parameters; fix gauge parameters; fit identifiable combinations; use "
        "fractional delays; check results against the integrator step near transitions.",
        "Design stimulation for identification (multi-condition, E/I-targeted); choose operating "
        "points away from bifurcations; supply mean drive in network models.",
        "Prefer ensembles with loss-based selection, or posterior methods, over single fits.",
        "Pin any differentiable re-implementation to a reference implementation with a test, and "
        "report gradient viability (not just numerical stability) at the chosen operating point.",
    ]))

    s.append(P("3.7&nbsp;&nbsp;Limitations", H2))
    s.extend(bullets([
        "All network, scale, coupling, localisation and per-region results are matched, noise-free "
        "teachers (the &ldquo;inverse crime&rdquo; &mdash; same equations and time step), whole-window "
        "metrics except where stated. Noise, a finer-step different-integrator teacher, and "
        "misspecification of the regional fit are the next tests, in that order.",
        "The per-region result is one configuration: 50 nodes, 5 regions, one coil per region, 8 "
        "teachers, parameter a only. Fewer coils than regions is untested by fitting.",
        "The effective radius depends on the 10 mm Gaussian stimulus spot; a different TMS field "
        "model rescales it.",
        "The Laplacian-vs-Momi fit comparison may reflect our optimiser rather than the forms; "
        "it is provisional on a multi-start re-test.",
        "Protocol feasibility: 8 sites &times; 3 intensities (24 conditions) is a long session; the "
        "single-node RICH protocol injects into inhibitory cells, which TMS cannot target. A minimum "
        "feasible protocol is future work.",
        "No network posterior yet; interval coverage at network scale is unmeasured. One optimizer "
        "family (Adam) for the main results, with LM and trust-region only at two nodes.",
        "Neural mass models lump cell types; biological readings of parameters are approximate.",
    ]))


def s_back(s):
    s.append(P("4&nbsp;&nbsp;Methods (outline)", H1))
    s.extend(bullets([
        "<b>Model.</b> JR equations as implemented in neurofe (effective-value floors, tanh input "
        "bounds at 500, Euler 0.1 ms with 10 sub-steps per 1 ms sample, EEG = 5e-4 &times; "
        "leadfield &times; (E &minus; I)); tonic drive p and E/I multiplier m as defined above. "
        "Code: <code>core/node.py</code>, <code>core/simulator.py</code>, "
        "<code>core/diffsim.py</code>; equivalence tests in <code>tests/test_simulator.py</code> "
        "and <code>tests/test_diffsim.py</code>.",
        "<b>Anatomy and read-out.</b> PyTepFit Schaefer-200 connectome, distances and 62-channel "
        "leadfield.",
        "<b>Identifiability analysis.</b> Central-difference Jacobians in log-parameter space; "
        "Fisher information F = J<sup>T</sup>J/&sigma;&sup2; with &sigma; = 0.42 &micro;V; "
        "Cram&eacute;r&ndash;Rao bounds, eigen-spectra, combination bounds; profile likelihood by "
        "pinning one parameter and refitting the rest. Gradient viability reported as the input "
        "clip's local sech&sup2; factor.",
        "<b>Training.</b> Adam on log(&theta;/nominal), lr 0.04, cosine schedule, 300 iterations, "
        "relative MSE loss; random starts &plusmn;50%; raw-parameter ablation with neurofe's "
        "settings (lr 0.05).",
        "<b>Bifurcation analysis.</b> Fixed points by root-finding of a scalar equation; stability "
        "from numerical Jacobian eigenvalues; regimes confirmed by direct simulation (two time "
        "windows; 10&times; finer step).",
        "<b>Metrics.</b> Relative RMSE and Pearson on whole and late windows; progress toward "
        "truth; Spearman correlations between parameter and prediction errors.",
    ]))

    s.append(P("5&nbsp;&nbsp;Key numbers at a glance", H1))
    s.append(table([
        ["Quantity", "Value"],
        ["Reliably identified parameters", "k, a (all protocols, all states)"],
        ["CRB, single pulse, rest", "k 0.89%, a 2.5%, b 14%, c's 56&ndash;252%"],
        ["Backprop progress at rest", "k 0.99, a 0.95, c1 &minus;0.04, c2 &minus;0.68"],
        ["Raw vs log parameterisation", "~250&times; loss; a 9.5% vs 0.6% error"],
        ["Temporal hold-out, perfect model", "late error 46&ndash;91%"],
        ["Fold / bistable window (balanced)", "p &isin; [36.5, 114.6)"],
        ["E-dominant single-pulse CRB", "&gt;2500% (RICH: 10&ndash;19%)"],
        ["Loss predicts accuracy", "&rho; 0.09 (single pulse) vs 0.83 (RICH)"],
        ["Laplace posterior, 24 subjects", "error 7.5% / 4.0%; coverage 96%; bias &minus;6% / &minus;3%"],
        ["10-node CRB, corrected sim, Laplacian", "all &lt; 8% (c1 6.9%, c2 7.7%, g 1.3%, &mu; 0.11%)"],
        ["Two nodes: g CRB vs recovered", "0.75% vs 42&ndash;46%, stalled; no optimiser converges"],
        ["Scale, same 16 teachers", "g 44.7% &rarr; 1.6%; held-out 18.74% &rarr; 1.19%"],
        ["10-node identified core (all 9 fitted)", "a, &mu;, k to ~1%; loop gains 8&ndash;12% median"],
        ["Pinning nuisance at nominal", "held-out 17% vs 1.2% free"],
        ["Held-out sites, matched, corrected sim", "0.11% median; late window 0.40% vs 0.70% floor"],
        ["Coupling crossover", "only k robust (4/4); Laplacian 3 vs Momi 1 identified; Momi 9/9 vs 6/9 on bounds"],
        ["Effective radius, 10 sites", "nodes &ge; 10% of peak: min 1, median 1, max 3; hub &rho; &minus;0.50"],
        ["Localisation, 1 &rarr; 3 sites", "a contrast 18.8% &rarr; 0.373%; k@3,7 &infin; &rarr; 0.19%, 0.30%"],
        ["Per-region fit, N = 50, 5 coils", "5/5 regions 0.0&ndash;0.1% median, 0.2% worst; control 4800&times; worse"],
    ], [0.44, 0.56]))
    s.append(P("Single-node rows are stable. Network rows are all from the corrected, test-pinned "
               "simulator, matched and noise-free (section 2.8).", CAP))

    s.append(P("6&nbsp;&nbsp;Open work before submission", H1))
    s.append(table([
        ["#", "Item", "Estimate"],
        ["1", "Per-region fit under measurement noise; then with the inverse crime removed (finer "
              "step, different integrator); then with fewer coils than regions", "2&ndash;3 d"],
        ["2", "Regional misspecification crossover (Momi teacher, Laplacian student)", "1 d"],
        ["3", "Cubic delay interpolation in diffsim, pinned by test", "hours"],
        ["4", "Multi-start re-test of Momi's form at 10 nodes; revisit the coupling verdict", "1 d"],
        ["5", "Network Laplace posterior; observable amplitude calibration", "1 wk"],
        ["6", "Ye's protocols on synthetic data, then one misspecification at a time", "2&ndash;3 wk"],
        ["7", "Real-data section: Ye's hold-out analyses, published vs cleaned-up fitting",
              "1&ndash;2 wk"],
        ["8", "Single-node loose ends: winner's-curse bias; calibration in harder states", "1 wk"],
        ["9", "Literature review and positioning; figure production (FIG 8&ndash;10 exist in "
              "paper/node1v2/figs)", "1&ndash;2 wk"],
        ["10", "Authorship, framing, whether to coordinate with the original authors", "&mdash;"],
    ], [0.05, 0.75, 0.2]))

    s.append(P("7&nbsp;&nbsp;Figure plan", H1))
    s.append(table([
        ["Fig", "Content", "Source"],
        ["1", "Design: column diagram, teacher&ndash;student scheme, 12 stimulation conditions",
              "exists"],
        ["2", "Rest = near-linear filter: one-at-a-time responses, elasticity, operating point",
              "exists"],
        ["3", "Symmetries and sloppiness: gauge demo, Fisher spectra, CRB by protocol", "exists"],
        ["4", "Backprop recovery; profile likelihood; raw vs log; A&middot;k trade-off", "exists"],
        ["5", "Generalization matrix; temporal hold-out; parameter vs prediction error", "exists"],
        ["6", "Brain state: operating point, bifurcations, E/I map with CRB overlay, hysteresis",
              "exists"],
        ["7", "Loss&ndash;accuracy relation; hard bounds; Laplace calibration z-scores", "exists"],
        ["8", "Scale: per-parameter error at N = 2 vs 10; held-out per teacher (fig8_scale)", "exists"],
        ["9", "Localisation: per-node CRB, one site vs three; effective radius; per-region recovery "
              "(fig9_localization; per-region panel TODO)", "exists / <b>TODO</b>"],
        ["10", "Coupling: operating points, bounds by form, crossover matrix (fig10_coupling)", "exists"],
        ["11", "Real-data hold-out", "<b>TODO</b>"],
    ], [0.06, 0.64, 0.3]))
    s.append(P("Supplement: the simulator audit and regression test; the two-node optimiser study "
               "(figs 1&ndash;7 of paper/node1v2); integrator-step checks; per-subject robustness; "
               "noise; 12-parameter fits.", CAP))

    s.append(P("8&nbsp;&nbsp;Possible companion paper: the attribution test", H1))
    s.append(P(
        "<b>Question:</b> does fitting + virtual lesioning correctly attribute late TEP components "
        "to local vs network mechanisms? <b>Design:</b> synthetic teachers where the answer is "
        "known (late activity from an active local column vs from network feedback with quiet "
        "nodes); fit with the published pipeline; apply the same virtual lesions; score "
        "attribution across &ge;20 equally good fits per teacher. The outcome is informative "
        "either way, and it is a natural collaboration with the original method authors."))

    s.append(P("References", H1))
    s.append(P("All references marked [verify] before use.", CAP))
    for r in [
        "Biabani M et al. (2019). TMS-EEG dataset used in Momi 2023 (figshare TEPs-SEPs). [verify]",
        "David O, Friston KJ (2003). A neural mass model for MEG/EEG. NeuroImage 20:1743&ndash;1755.",
        "Griffiths JD, Wang Z, et al. (2022). Deep learning-based parameter estimation for "
        "neurophysiological models of neuroimaging data. bioRxiv 10.1101/2022.05.19.492664.",
        "Gutenkunst RN et al. (2007). Universally sloppy parameter sensitivities in systems "
        "biology models. PLoS Comput Biol 3:e189.",
        "Hashemi M et al. (2023). Amortized Bayesian inference on generative dynamical network "
        "models of epilepsy. Neural Networks. [verify]",
        "Jansen BH, Rit VG (1995). Electroencephalogram and visual evoked potential generation in "
        "a mathematical model of coupled cortical columns. Biol Cybern 73:357&ndash;366.",
        "Momi D, Wang Z, Griffiths JD (2023). TMS-evoked responses are driven by recurrent "
        "large-scale network dynamics. eLife 12:e83232.",
        "Momi D, Wang Z, et al. (2025). Stimulation mapping and whole-brain modeling reveal "
        "gradients of excitability and recurrence in cortical networks. Nat Commun 16:3222.",
        "Raue A et al. (2009). Structural and practical identifiability analysis of partially "
        "observed dynamical models by exploiting the profile likelihood. Bioinformatics "
        "25:1923&ndash;1929.",
        "Transtrum MK, Machta BB, Sethna JP (2011). Geometry of nonlinear least squares with "
        "applications to sloppy models and optimization. Phys Rev E 83:036701.",
    ]:
        s.append(P(r, SMALL))


def main():
    s = []
    s_title(s)
    s_abstract(s)
    s_intro(s)
    s_single_node(s)
    s_network(s)
    s_discussion(s)
    s_back(s)
    build(s, PDF, "JR identifiability - paper draft v0.4",
          f"syn_brain - paper draft v0.4 - {TODAY} - internal, for team comment")


if __name__ == "__main__":
    main()
