"""Build reports/paper_draft.pdf -- the full paper draft, for circulation and comment.

Renders syn_brain/paper/draft_v0.txt brought up to date with the 2026-11-27 simulator audit
and its consequences. The text lives here (as in the other scripts/*_report.py) so that the
circulated PDF has a single source; draft_v0.txt now points at this script.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.paper_draft_report
"""

from __future__ import annotations

import datetime

from syn_brain.core.paths import SYN_ROOT
from syn_brain.core.report_style import (BOX, CAP, H1, H2, SMALL, TITLE, VERDICT_BAD, VERDICT_OK,
                                         P, build, bullets, table)

PDF = SYN_ROOT / "reports" / "paper_draft.pdf"
TODAY = "2026-11-27"


def s_title(s):
    s.append(P("What can connectome-based neural mass models identify from "
               "stimulation-evoked EEG?", TITLE))
    s.append(P("A synthetic teacher&ndash;student analysis of gradient-based Jansen&ndash;Rit fitting",
               H2))
    s.append(P(f"Draft v0.3 &middot; {TODAY} &middot; internal, for team comment &middot; "
               "authorship and framing still to be agreed (section 8)", CAP))

    s.append(P(
        "<b>Status of this draft.</b> Sections 2.1&ndash;2.7 (single node) are complete and "
        "stable; the numbers there have been through several rounds of internal checking and are "
        "not expected to move. Section 2.8 (network) is <b>mid-revision</b>: on 2026-11-27 an "
        "audit found that the differentiable simulator used for all network work deviated from "
        "neurofe's own equations, and the network results are being re-derived. What that "
        "invalidates, what survives, and what is currently running are all stated explicitly in "
        "section 2.8 rather than quietly omitted. Sections 2.9 (real data) and 2.10 (network "
        "uncertainty) are not started. Please read section 2.8 with that in mind; everything "
        "else is ready for substantive comment.", BOX))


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
        "At network scale the picture is still being re-derived after a simulator audit "
        "(section 2.8), but two findings appear robust to it. First, the published pipeline's "
        "failures are largely failures of the <i>fitting procedure</i> &mdash; raw-valued "
        "parameters, integer-cast delays, single-condition stimulation and single fits &mdash; "
        "not evidence that network parameters are unrecoverable. Second, the <i>form</i> of the "
        "inter-regional coupling is itself an identifiability and stability choice: a model whose "
        "coupling form is wrong recovers E/I loop gains badly even when it fits the data about "
        "as well, so coupling should be chosen on physiological grounds and then made "
        "identifiable, not chosen because it is convenient to fit. Across the whole study the "
        "recurring bottleneck is estimation rather than information: Fisher bounds repeatedly say "
        "the answer is in the data while single gradient fits miss it.",))
    s.append(P("[TODO] revise once the network gate is re-run under the corrected simulator "
               "(section 2.8) and the network posterior exists.", CAP))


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
    s.append(P("2.8&nbsp;&nbsp;Network scale&nbsp;&nbsp;[FIG 8]&nbsp;&nbsp;"
               "<i>(under revision)</i>", H2))

    s.append(P(
        "<b>Audit, 2026-11-27 &mdash; read before any number in this section.</b> "
        "<code>core/diffsim.py</code>, the differentiable simulator used for all network work, "
        "computed the Laplacian coupling &mdash; <i>including</i> its instantaneous self term "
        "&minus;g&middot;d<sub>i</sub>&middot;E<sub>i</sub> &mdash; once per 1 ms sample and held "
        "it across the ten 0.1 ms Euler sub-steps. neurofe's own forward pass and "
        "<code>core/simulator.py</code> recompute that term every sub-step; only the delayed "
        "neighbour sum is held. The self term is a high-gain negative feedback loop, so holding it "
        "turns it into a <i>delayed</i> one. Replaying the 8 gate teachers without the input "
        "clip: 6 of 8 diverge at 56&ndash;72 Hz under the held version, 1 of 8 under neurofe's "
        "semantics (teacher 3, genuine &mdash; it also diverges at a 10&times; finer step). "
        "The deviation was undocumented and unintended.", VERDICT_BAD))

    s.append(P("What the audit invalidates, and what survives", H2))
    s.append(table([
        ["Claim", "Status"],
        ["&ldquo;Laplacian coupling has no bounded equilibrium above g &asymp; 750&ndash;1000; "
         "the input clip is the only thing preventing divergence&rdquo;",
         "<b>Retracted.</b> True of the held implementation, false of neurofe's semantics for "
         "6 of the 7 teachers that diverged."],
        ["Network Fisher bounds &ldquo;all &lt; 3% (g 0.003%, &mu; 0.003%)&rdquo;",
         "<b>Retracted.</b> The artifact's ~60 Hz resonance was a strong, parameter-sensitive "
         "signal, so Fisher information was partly reading a numerical artifact. Corrected "
         "values below."],
        ["8-subject gate medians (a 0.3%, k 0.7%, c3&middot;c4 4.2%, &mu; 0.4%, "
         "c1&middot;c2 12%, g 27%)",
         "<b>Pending re-run.</b> Teacher and student shared the artifact (an inverse crime), so "
         "these describe a simulator that is not neurofe."],
        ["&ldquo;The published pipeline's failure is mostly the fitting procedure&rdquo;",
         "<b>Survives.</b> Rests on the raw-vs-log parameterisation, integer delays and "
         "single-condition ablations, none of which involve the self term."],
        ["&ldquo;A wrong coupling form gives wrong E/I estimates&rdquo; (mismatch test)",
         "<b>Survives qualitatively</b>; the magnitude is confounded because the Laplacian "
         "student was itself handicapped by the artifact. Re-run scheduled."],
    ], [0.42, 0.58]))

    s.append(P("The fix, and the process lesson", H2))
    s.append(P(
        "<code>diffsim.py</code> now recomputes the self term every sub-step. The deeper problem "
        "was not the one line: <code>tests/test_simulator.py</code> pinned "
        "<code>core/simulator.py</code> to neurofe at rtol 1e-4, but <b>nothing tested "
        "<code>diffsim.py</code> against anything</b> &mdash; and <code>diffsim.py</code> produced "
        "every network number in the study while a validated simulator sat unused beside it. "
        "<code>tests/test_diffsim.py</code> now pins the two together; it was verified to fail "
        "with the bug reintroduced (82% of samples mismatched). A looser "
        "&ldquo;did it blow up&rdquo; guard did <i>not</i> catch the bug and was removed rather "
        "than kept as false assurance."))
    s.append(P(
        "<b>This belongs in the paper as a result, not an erratum.</b> A sample-and-hold of a "
        "high-gain term inside an otherwise standard integrator manufactured a g-dependent "
        "instability that looked exactly like a property of the model &mdash; and a matched "
        "teacher&ndash;student test cannot see it, because both sides share the error. That is a "
        "concrete, generalisable hazard for every simulation-based fitting study, and an argument "
        "for pinning any differentiable re-implementation to a reference implementation by test.",
        BOX))

    s.append(P("Corrected identifiability, and the coupling comparison", H2))
    s.append(P(
        "Coupling form is a modelling choice with identifiability consequences, and the three "
        "candidates cannot be compared at a common g: each has its own usable operating range. "
        "The Laplacian's self term &minus;g&middot;d<sub>i</sub>&middot;E<sub>i</sub> is a node "
        "self-inhibition proportional to its own connectivity, with no anatomical counterpart. "
        "Rate-based (&ldquo;non-diffusive&rdquo;) coupling g&middot;&Sigma;<sub>j</sub> "
        "w<sub>ij</sub> S(E<sub>j</sub>) transmits bounded firing rates instead, as real "
        "inter-areal projections do &mdash; but S is positive, so each node carries a standing "
        "drive g&middot;d<sub>i</sub>&middot;S<sub>0</sub> that saturates the network as g grows. "
        "<i>Centred</i> rate coupling, g&middot;&Sigma;<sub>j</sub> w<sub>ij</sub> "
        "(S(E<sub>j</sub>) &minus; S<sub>0</sub>), transmits only departures from rest: zero drive at "
        "rest like the Laplacian, bounded like the rate form, and &mdash; because S<sub>0</sub> is a "
        "constant rather than the node's own state &mdash; with no self-feedback loop."))
    s.append(P(
        "<b>An operating point is only usable if the gradient survives there.</b> The input clip "
        "tanh(r<sub>E</sub>/U) bounds the dynamics, and wherever it saturates it also removes "
        "d(loss)/d&theta;. We therefore report the clip's local gradient survival "
        "sech&sup2;(r<sub>E</sub>/U) alongside every bound; a CRB measured where survival is low "
        "is not attainable by gradient fitting. (A first version of this screen asked only "
        "whether the dynamics were alive, and selected g = 2000 for every subject &mdash; deep "
        "inside the saturated regime.)"))
    s.append(table([
        ["Coupling", "max g with<br/>survival &ge; 0.90", "a", "b", "g", "c1", "c2", "c3", "c4", "&mu;", "k"],
        ["Laplacian (neurofe's)", "1000", "0.092%", "0.62%", "1.3%", "6.9%", "7.7%", "1.2%",
         "2.9%", "0.11%", "0.088%"],
        ["Rate-based, plain", "100", "0.1%", "0.64%", "0.68%", "1.1%", "1.9%", "0.56%", "1.7%",
         "0.93%", "0.087%"],
        ["Rate-based, centred", "200", "0.094%", "0.34%", "0.54%", "1.3%", "0.8%", "0.51%",
         "1.5%", "0.48%", "0.086%"],
    ], [0.19, 0.12, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077, 0.077], font=6.8))
    s.append(P("Cram&eacute;r&ndash;Rao bounds, nominal teacher, 10 nodes, tier S1, 8 sites "
               "&times; 3 amplitudes, 0.42 &micro;V noise, corrected simulator &mdash; each "
               "coupling evaluated at <i>its own</i> largest gradient-viable g. Centred coupling "
               "is best or tied on every parameter except c1 (where plain rate coupling edges it, "
               "1.1 vs 1.3%) and &mu; (where the Laplacian wins, 0.11 vs 0.48%). Against the "
               "Laplacian &mdash; the arm that matters for the published pipeline &mdash; centred "
               "coupling is 5&times; better on c1, 10&times; on c2, 2&times; on c4 and 2.4&times; "
               "on g.", CAP))
    s.append(P(
        "Two cautions on that table. First, centred coupling at g = 1000 gives spectacular bounds "
        "(c1 0.067%, c2 0.023%) but gradient survival there is 0.85 for the nominal subject and "
        "0.09&ndash;0.15 for several drawn subjects: <b>those numbers are not attainable and are "
        "not quoted as a result.</b> Second, all of this is Fisher information, and the single "
        "most repeated lesson of this study is that good bounds do not imply successful recovery.",
        CAP))

    s.append(P("What the network results established before the audit, and still plausibly show", H2))
    s.extend(bullets([
        "<b>Baseline failure is real.</b> The published procedure at 10 nodes (neurofe's "
        "<code>JansenRit.fit</code>, tier S1, 3 teachers, single site) recovered only k; &mu; "
        "received no gradient at all (integer-cast delays); g, c1, c2 had gradients ~1e4 smaller "
        "than a or k; b, c4 and std_in converged to the same values whatever the truth. EEG "
        "Pearson after training was 0.985&ndash;0.995 against 0.979&ndash;0.997 untrained &mdash; "
        "<i>Pearson barely depends on the parameters at all</i>.",
        "<b>Estimation, not information, is the bottleneck.</b> In the 8-subject gate, subjects "
        "whose fits failed had good Fisher bounds (teacher 3: c1 0.6% even with one site). "
        "Failure tracked the subject's drawn stimulation gain k (Spearman &rho; of log k vs log "
        "loss &minus;0.79, then &minus;0.95): a subject whose gain is low is under-driven by a "
        "fixed protocol. Matching intensity per subject converged the two most extreme cases; "
        "restarts took the worst subject's loss from 0.040 to 0.0017 (24&times;).",
        "<b>Caveat on that calibration.</b> It used each subject's <i>true</i> gain, which real "
        "data does not provide. The observable analogue is titrating intensity to a target "
        "response, as clinical motor-threshold calibration already does &mdash; but as run, it is "
        "a ground-truth leak and is reported as one.",
    ]))

    s.append(P("Currently running / immediately next", H2))
    s.extend(bullets([
        "Training comparison under the corrected simulator: centred coupling, 8 subjects at their "
        "own gradient-viable g (100&ndash;400), 8 restarts each, 300 iterations (~10 h). This is "
        "the test of whether backprop approaches the corrected bounds.",
        "Then the Laplacian reference arm, for the published-pipeline comparison table.",
        "Then: re-run the coupling-mismatch test; network Laplace posterior; realistic teacher "
        "(finer step, different integrator, sensor noise); tier S2 Fisher check; 20 nodes.",
    ]))

    s.append(P("2.8b&nbsp;&nbsp;Does teacher&ndash;student learning generalize?", H2))
    s.append(table([
        ["Generalize to&hellip;", "Single node", "10-node network"],
        ["Other amplitudes / pulse shapes (whole response)",
         "yes: 0.5&ndash;5% at rest; up to 24% active", "&mdash;"],
        ["Other stimulation sites (whole response)", "&mdash;",
         "yes when the fit converges: 2&ndash;8% (pilot) [re-run pending]"],
        ["The late response (&gt;~60 ms)",
         "<b>no</b>: 5&ndash;30% even on training stimuli; 46&ndash;91% trained on the early "
         "window only", "not yet tested"],
        ["Another brain state", "<b>no</b>: 15&ndash;30% (late window)", "not tested"],
    ], [0.3, 0.37, 0.33]))
    s.append(P(
        "Reading: fits generalize for whatever depends on well-identified quantities "
        "(stimulation gain, time constants, and at network scale the global parameters), and fail "
        "for whatever depends on poorly identified loop parameters &mdash; which is precisely the "
        "late response, the component that carries the published mechanistic claims. The "
        "late-window test at network scale is the decisive open experiment.", CAP))

    s.append(P("2.9&nbsp;&nbsp;Real data&nbsp;&nbsp;[FIG 9]&nbsp;&nbsp;[TODO]", H2))
    s.append(P(
        "Ye's temporal and cross-site hold-out on the public TMS-EEG dataset (and CCEP), run with "
        "the published procedure <i>and</i> with the cleaned-up fitting. This is the decisive "
        "test: if held-out sites transfer with the cleaned-up fitting, the published pipeline's "
        "choices caused the real-data failures; if not, model misspecification is implicated."))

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
        ["<b>In networks</b>", "global parameters including coupling and conduction velocity are "
         "determined by multi-site, multi-intensity data; in practice recovered for most subjects "
         "once intensity is matched and fits are restarted; g and c1&middot;c2 remain hardest"],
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
        "At every scale &mdash; single node in hard states, network across subjects &mdash; "
        "Fisher bounds said the answer was in the data while single fits missed it. Two practical "
        "levers fixed it: stimulation intensity matched to the subject, and restarts with "
        "lowest-loss selection, topped with a posterior for honest intervals. "
        "System-identification initialisation (subspace methods, impulse-response realisation on "
        "the near-impulse TMS response) and multiple shooting are candidate cheaper remedies. "
        "[TODO: test]"))

    s.append(P("3.4&nbsp;&nbsp;Model-form choices are identifiability choices", H2))
    s.append(P(
        "The coupling comparison (section 2.8) makes a point that generalises beyond this model "
        "family. The Laplacian coupling in the published pipeline contains a node self-inhibition "
        "term with no anatomical counterpart; a rate-based form is more defensible biologically "
        "and, once centred, also better conditioned for identification. But the direction of the "
        "argument matters: a coupling form should be chosen because it is physiologically right "
        "and <i>then</i> made identifiable, not chosen because it is easier to fit. Our own "
        "mismatch test is the reason &mdash; a student whose coupling form is wrong fits the data "
        "about as well while recovering the E/I loop gains badly. Convenient-to-fit and "
        "right-about-the-brain are different criteria, and only one of them is checkable from the "
        "fit residual."))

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
        "Network results are mid-revision after the simulator audit; the corrected gate is "
        "running at the time of writing.",
        "Network work so far is tier S1, matched noise-free teacher (the &ldquo;inverse "
        "crime&rdquo; &mdash; same code and time step), whole-window metrics only, and amplitude "
        "calibration that used the true gain.",
        "Protocol feasibility: the network design uses 8 sites &times; 3 intensities (24 "
        "conditions), a long session in practice; the single-node RICH protocol includes "
        "injection into inhibitory cells, which TMS cannot target selectively. A minimum feasible "
        "protocol is future work.",
        "Misspecification rungs R2&ndash;R6 (teacher and student differing in form) not yet run.",
        "One optimizer family (Adam) for the main results.",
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
        ["10-node CRB, corrected sim, centred coupling", "all &lt; 1.5% (c1 1.3%, c2 0.8%, g 0.54%)"],
        ["Network failure vs subject gain k", "Spearman &rho; &minus;0.79, then &minus;0.95"],
        ["Restarts on worst subject", "loss 0.040 &rarr; 0.0017 (24&times;)"],
    ], [0.44, 0.56]))
    s.append(P("Single-node rows are stable. Network rows are the corrected Fisher bounds; the "
               "corresponding recovery numbers are being re-measured (section 2.8).", CAP))

    s.append(P("6&nbsp;&nbsp;Open work before submission", H1))
    s.append(table([
        ["#", "Item", "Estimate"],
        ["1", "Network gate under the corrected simulator (running); late-window and per-site "
              "metrics", "~1 day"],
        ["2", "Laplacian reference arm for the published-pipeline comparison table", "~10 h"],
        ["3", "Re-run the coupling-mismatch test; observable amplitude calibration", "2&ndash;3 d"],
        ["4", "Realistic teacher (finer step, different integrator, sensor noise)", "2&ndash;3 d"],
        ["5", "Network Laplace posterior; tier S2 Fisher check at 10 nodes", "1 wk"],
        ["6", "Real-data section: Ye's hold-out analyses, published vs cleaned-up fitting",
              "1&ndash;2 wk"],
        ["7", "Single-node loose ends: winner's-curse bias; calibration in harder states", "1 wk"],
        ["8", "Literature review and positioning", "1 wk"],
        ["9", "Figure production from existing results", "1 wk"],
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
        ["8", "Network: baseline failure; CRB by coupling with gradient viability; recovery; "
              "held-out sites", "<b>TODO</b> (plot)"],
        ["9", "Real-data hold-out", "<b>TODO</b>"],
    ], [0.06, 0.64, 0.3]))
    s.append(P("Supplement: the simulator audit and regression test; integrator-step checks; "
               "per-subject robustness; noise; 12-parameter fits.", CAP))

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
    build(s, PDF, "JR identifiability - paper draft v0.3",
          f"syn_brain - paper draft v0.3 - {TODAY} - internal, for team comment")


if __name__ == "__main__":
    main()
