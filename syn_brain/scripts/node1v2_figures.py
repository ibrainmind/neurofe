"""All figures for the one-node-vs-two-node study. Reads results/node1v2/*.npz, writes
vector PDFs into paper/node1v2/figs/.

This file is meant to be READ. One function per figure, named after the figure number used in
the report, each with a comment saying what is plotted and what it is supposed to show. No
data is computed here beyond trivial reshaping -- the numbers come from
scripts/node1v2_study.py so that "what was run" and "how it was drawn" stay separable.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.node1v2_figures

Colour choices, so they are not mysterious:
  * Two-series contrasts use categorical slots 1 and 2 (blue / orange). Measured separation in
    OKLab dE x100 -- normal 33.6, deuteranope 36.8, protanope 26.5 -- comfortably above the
    >=15 normal-vision floor and the >=8 colour-vision-deficiency target.
  * Every series ALSO differs in line style and marker, so identity never depends on colour
    alone (these figures are printed in a PDF and may be read in greyscale).
  * No chart here uses two y-axes. Where two quantities have different scales they get
    separate panels.
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from syn_brain.core.paths import RESULTS_DIR, SYN_ROOT

IN = RESULTS_DIR / "node1v2"
OUT = SYN_ROOT / "paper" / "node1v2" / "figs"

# categorical slots 1-3, fixed order, never cycled
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d8d4"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})


def _grid(ax, axis="y"):
    """Recessive grid, behind the data."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---------------------------------------------------------------------------- Figure 1
def fig1_mechanism():
    """THE mechanism picture: what "held for 1 ms" actually means.

    The Laplacian coupling has an instantaneous self term -g*d_i*E_i(t). The correct scheme
    recomputes it at each 0.1 ms Euler sub-step; the buggy one computed it once per 1 ms
    sample and reused that value for all ten sub-steps. Plotting the coupling term itself at
    sub-step resolution shows the difference immediately: a staircase that lags the true
    value. Panel (b) is the lag, which is what turns negative feedback into DELAYED negative
    feedback -- the thing that oscillates.
    """
    d = np.load(IN / "e1_hold.npz")
    c_ok, c_hold = d["coupling_hold0"], d["coupling_hold1"]
    dt = 0.1                                   # ms per sub-step
    t = np.arange(len(c_ok)) * dt
    # a window a few ms after the pulse, where the coupling is actually moving
    sel = (t >= 112) & (t <= 120)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    ax[0].plot(t[sel], c_ok[sel], color=BLUE, lw=1.6, ls="-",
               label="updated every 0.1 ms (correct)")
    ax[0].plot(t[sel], c_hold[sel], color=ORANGE, lw=1.6, ls="--",
               drawstyle="steps-post", label="held for 1 ms (the bug)")
    ax[0].set_xlabel("time (ms)"); ax[0].set_ylabel("coupling term into E")
    ax[0].set_title("(a) the coupling term, at sub-step resolution")
    ax[0].legend(loc="best")
    _grid(ax[0])

    ax[1].plot(t[sel], (c_hold - c_ok)[sel], color=ORANGE, lw=1.6)
    ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set_xlabel("time (ms)"); ax[1].set_ylabel("held − correct")
    ax[1].set_title("(b) the error the hold introduces")
    _grid(ax[1])
    _save(fig, "fig1_mechanism")


# ---------------------------------------------------------------------------- Figure 2
def fig2_consequence():
    """What the hold does to the dynamics, and why nobody noticed.

    Left: with the input clip DISABLED, the held scheme blows up well below the coupling gain
    at which the correct scheme has any trouble -- a fake instability that looks exactly like
    a real one. Right: with the clip at its normal value the same runs look almost identical,
    because the clip bounds whatever the hold does. That is why the bug survived weeks of
    network experiments: it is invisible in the observable.
    """
    d = np.load(IN / "e1_hold.npz")
    sw = d["sweep"]                        # columns: g, hold, clip, late_rms, peak
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for k, (clip, title) in enumerate([(0, "(a) input clip disabled"),
                                       (1, "(b) input clip on (as normally run)")]):
        for hold, col, ls, mk, lab in [(0, BLUE, "-", "o", "updated every 0.1 ms"),
                                       (1, ORANGE, "--", "s", "held for 1 ms")]:
            m = (sw[:, 2] == clip) & (sw[:, 1] == hold)
            ax[k].plot(sw[m, 0], sw[m, 3], color=col, ls=ls, marker=mk, ms=4, lw=1.6, label=lab)
        ax[k].set_yscale("log"); ax[k].set_xlabel("coupling gain g")
        ax[k].set_title(title); _grid(ax[k])
    ax[0].set_ylabel("late-window r.m.s. of E−I  (µV)")
    ax[0].legend(loc="lower right")
    _save(fig, "fig2_consequence")


# ---------------------------------------------------------------------------- Figure 3
def fig3_step_size():
    """The OTHER step issue, kept visibly separate from Figure 1.

    Figure 1 is about which terms are refreshed inside a step. This is about how big the step
    is: the same (correct) scheme integrated at dt = 0.1 ms and dt = 0.01 ms. Explicit Euler
    adds anti-damping proportional to dt, so near a weakly damped regime the coarse step can
    sustain an oscillation that the fine step lets decay. Nothing is implemented wrongly here.
    """
    d = np.load(IN / "e4_step.npz")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for k, g in enumerate((1000, 2000)):
        t = np.arange(len(d[f"g{g}_dt0.1ms"]))
        ax[k].plot(t, d[f"g{g}_dt0.1ms"], color=BLUE, lw=1.3, ls="-", label="dt = 0.1 ms")
        ax[k].plot(t, d[f"g{g}_dt0.01ms"], color=ORANGE, lw=1.3, ls="--", label="dt = 0.01 ms")
        ax[k].set_xlabel("time (ms)"); ax[k].set_title(f"(g = {g})"); _grid(ax[k])
    ax[0].set_ylabel("EEG (µV)"); ax[0].legend(loc="best")
    _save(fig, "fig3_step_size")


# ---------------------------------------------------------------------------- Figure 4
def fig4_identifiability():
    """What adding ONE connection does to identifiability.

    Cramer-Rao bounds (the best precision any unbiased estimator could reach) per parameter,
    for the same node with and without a single partner. Bars are clipped at 300% for
    legibility; g and mu simply do not exist for an isolated node -- their Jacobian columns are
    identically zero -- and are drawn as hatched "no gradient" markers rather than as a number,
    because a pseudo-inverse would otherwise report them as perfectly determined.
    """
    d = np.load(IN / "e2_crb.npz")
    names = [str(s) for s in d["names"]]
    n1, n2 = 100 * d["n1_se"], 100 * d["n2_se"]
    x = np.arange(len(names)); w = 0.38
    cap = 300.0

    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    for off, vals, col, lab in [(-w / 2, n1, BLUE, "1 node (no coupling)"),
                                (+w / 2, n2, ORANGE, "2 nodes (one connection)")]:
        finite = np.isfinite(vals)
        ax.bar(x[finite] + off, np.minimum(vals[finite], cap), w, color=col, label=lab,
               edgecolor="white", linewidth=0.8)
        # parameters with no gradient at all: mark explicitly, do not plot a bogus number
        for xi in x[~finite]:
            ax.bar(xi + off, cap, w, color="white", edgecolor=col, hatch="///", linewidth=0.8)
            ax.text(xi + off, cap * 0.10, "no gradient", ha="center", va="center",
                    fontsize=5.5, color=col, rotation=90)
    ax.axhline(20, color=MUTED, lw=0.8, ls=":")
    ax.text(len(names) - 0.45, 23, "20%", fontsize=6.5, color=MUTED, ha="right")
    ax.set_yscale("log"); ax.set_ylim(1e-2, cap * 12)   # headroom so the legend clears the bars
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Cramér–Rao bound\n(relative s.e., %)")
    ax.set_title("best achievable precision, one node vs two")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02)); _grid(ax)
    _save(fig, "fig4_identifiability")


# ---------------------------------------------------------------------------- Figure 5
def fig5_recovery():
    """Teacher-student recovery, per teacher -- not just a median.

    Each dot is one synthetic subject's error on one parameter after fitting. Medians are
    drawn as a short bar. Showing every point matters here: throughout this study medians have
    passed while a third of the subjects failed, and that is invisible in a summary statistic.
    """
    d = np.load(IN / "e3_recovery.npz")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, lab, col, title in [(axes[0], "n1", BLUE, "1 node (7 parameters)"),
                                (axes[1], "n2", ORANGE, "2 nodes (9 parameters)")]:
        names = [str(s) for s in d[f"{lab}_names"]]
        err = 100 * np.abs(d[f"{lab}_err"])            # (teachers, params)
        x = np.arange(len(names))
        for j in range(err.shape[0]):
            ax.scatter(x + np.linspace(-.18, .18, err.shape[0])[j], err[j],
                       s=12, color=col, alpha=.75, edgecolor="white", linewidth=.4, zorder=3)
        ax.hlines(np.median(err, 0), x - .26, x + .26, color=INK, lw=1.6, zorder=4)
        ax.axhline(20, color=MUTED, lw=.8, ls=":")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(names)
        ax.set_title(title); _grid(ax)
    axes[0].set_ylabel("|relative error| after fitting (%)")
    _save(fig, "fig5_recovery")

# ---------------------------------------------------------------------------- Figure 6
def fig6_convergence():
    """Does the two-node fit need more iterations, or has it stalled? (E3c)

    E3 stopped at 300 iterations, so "the optimiser fails" could really mean "the budget was
    too small". This plots the whole trajectory to 1000 iterations. A curve still descending at
    300 would support the budget explanation; a flat one does not.

    All six subjects are drawn in the SAME colour, deliberately: they are six samples of one
    quantity, not six categories, so cycling hues would imply a distinction that is not there.
    The one subject whose fit converged is the only one highlighted, because the whole argument
    turns on it. Returns False (drawing nothing) if E3c has not been run yet.
    """
    f = IN / "e3c_iters.npz"
    if not f.exists():
        print("skip fig6: run scripts/node1v2_iters.py first")
        return False
    d = np.load(f)
    names = [str(s) for s in d["names"]]
    it = np.arange(d["err_traj"].shape[0]) * int(d["stride"])
    gerr = 100 * np.abs(d["err_traj"][:, :, names.index("g")])   # (iter, subject)
    loss = d["loss_traj"]                                        # (iter, subject)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for k, (vals, ylab, title) in enumerate([
            (loss, "training loss", "(a) training loss"),
            (gerr, "|relative error| on $g$ (%)", "(b) error on the coupling gain $g$")]):
        for j in range(vals.shape[1]):
            conv = j == 0                       # t0, the one fit that converged in E3
            ax[k].plot(it, vals[:, j], color=BLUE if conv else MUTED,
                       lw=1.6 if conv else 0.9, alpha=1.0 if conv else 0.45,
                       zorder=3 if conv else 2,
                       label=("subject t0 (converged)" if conv else
                              "the other five" if j == 1 else None))
        ax[k].axvline(300, color=ORANGE, lw=1.0, ls="--", zorder=1)
        ax[k].text(300, ax[k].get_ylim()[1], " E3 stopped here", color=ORANGE,
                   fontsize=6.5, va="top", ha="left")
        ax[k].set_yscale("log"); ax[k].set_xlabel("Adam iteration")
        ax[k].set_ylabel(ylab); ax[k].set_title(title); _grid(ax[k])
    ax[0].legend(loc="lower left")
    _save(fig, "fig6_convergence")
    return True


# ---------------------------------------------------------------------------- Figure 7
def fig7_optimiser():
    """E3d: three optimisers on the identical noise-free problem.

    Adam (E3, 300 iterations), an untuned trust-region least-squares, and the same trust-region
    method with Jacobian rescaling and physiological bounds. Panel (b) is the point of the
    figure: the problem is noise-free and exactly specified, so the global optimum has a
    mean-squared error of EXACTLY zero and is reachable by construction. Every bar in (b) is
    therefore a measure of how far short the optimiser stopped -- not evidence about what the
    data can support. Returns False if E3d has not been run.
    """
    import itertools
    arms = [("Adam, 300 it", "e3_recovery.npz", "n2_err", BLUE),
            ("trust-region, untuned", "e3d_lm_plain_nfev60.npz", "err", ORANGE),
            ("trust-region, rescaled+bounded", "e3d_lm_precond.npz", "err", AQUA)]
    have = [(lab, IN / f, k, c) for lab, f, k, c in arms if (IN / f).exists()]
    if len(have) < 2:
        print("skip fig7: run scripts/node1v2_lm.py (both arms) first")
        return False
    names = [str(x) for x in np.load(IN / "e3_recovery.npz")["n2_names"]]
    x = np.arange(len(names)); w = 0.8 / len(have)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6),
                           gridspec_kw={"width_ratios": [2.1, 1]})
    for j, (lab, f, key, col) in enumerate(have):
        e = 100 * np.abs(np.load(f)[key])
        off = (j - (len(have) - 1) / 2) * w
        ax[0].bar(x + off, np.median(e, 0), w * 0.92, color=col, label=lab,
                  edgecolor="white", linewidth=0.8)
    ax[0].axhline(20, color=MUTED, lw=.8, ls=":")
    ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(names)
    ax[0].set_ylabel("median |relative error| (%)")
    ax[0].set_title("(a) recovery, by optimiser")
    ax[0].legend(loc="upper center", ncol=1, fontsize=6.5); _grid(ax[0])

    # (b) how far short of the provably reachable optimum each one stopped
    for j, (lab, f, key, col) in enumerate(have):
        # Adam's stored loss is NORMALISED by core/fitting.py; the trust-region mse is raw.
        # Comparing them directly would be wrong, so Adam's raw residual is recomputed in
        # e3d_compare.npz on exactly the same footing.
        d = np.load(f)
        mse = d["mse"] if "mse" in d else np.load(IN / "e3d_compare.npz")["mse_adam300"]
        ax[1].scatter(np.full(len(mse), j) + np.linspace(-.16, .16, len(mse)), mse,
                      s=14, color=col, edgecolor="white", linewidth=.4, zorder=3)
        ax[1].hlines(np.median(mse), j - .25, j + .25, color=INK, lw=1.6, zorder=4)
    ax[1].set_yscale("log")
    ax[1].set_ylim(bottom=ax[1].get_ylim()[0] * 0.18)   # room for the annotation below the data
    ax[1].set_xticks(range(len(have)))
    ax[1].set_xticklabels(["Adam", "t-r\nuntuned", "t-r\nrescaled"][:len(have)], fontsize=6.5)
    ax[1].set_ylabel("final mean-squared error")
    ax[1].set_title("(b) distance from the optimum")
    ax[1].text(.5, .02, "global optimum = 0 exactly", transform=ax[1].transAxes,
               fontsize=6.5, color=MUTED, ha="center", va="bottom")
    _grid(ax[1])
    _save(fig, "fig7_optimiser")
    return True


# ---------------------------------------------------------------------------- Figure 8
def fig8_scale():
    """The two-node system was pathological: same 16 teachers, same 9 GLOBAL parameters,
    only the network changes. Every parameter improves at N=10, and g -- the parameter that
    drove the whole 'CRB-good-but-backprop-bad' thread -- improves ~28x in the median."""
    a = np.load(IN / "core_full.npz"); b = np.load(IN / "core_full_N10.npz")
    names = [str(x) for x in a["names"]]; x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [2.4, 1]})
    for off, d, col, lab in [(-w/2, a, BLUE, "N = 2"), (+w/2, b, ORANGE, "N = 10")]:
        ax[0].bar(x + off, np.median(100*np.abs(d["err"]), 0), w*0.92, color=col, label=lab,
                  edgecolor="white", linewidth=0.8)
    ax[0].axhline(10, color=MUTED, lw=.8, ls=":")
    ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(names)
    ax[0].set_ylabel("median |relative error| (%)")
    ax[0].set_title("(a) parameter recovery"); ax[0].legend(loc="upper left", fontsize=7)
    _grid(ax[0])
    for j, (d, col, lab) in enumerate([(a, BLUE, "N = 2"), (b, ORANGE, "N = 10")]):
        h = 100 * d["heldout"].mean(1)
        ax[1].scatter(np.full(len(h), j) + np.linspace(-.16, .16, len(h)), h, s=14, color=col,
                      edgecolor="white", linewidth=.4, zorder=3)
        ax[1].hlines(np.median(h), j-.25, j+.25, color=INK, lw=1.6, zorder=4)
    ax[1].axhline(5, color=MUTED, lw=.8, ls=":")
    ax[1].text(1.45, 5.6, "5% bar", fontsize=6, color=MUTED, ha="right")
    ax[1].set_yscale("log"); ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["N = 2", "N = 10"])
    ax[1].set_ylabel("held-out error (%)"); ax[1].set_title("(b) generalization")
    _grid(ax[1])
    _save(fig, "fig8_scale")
    return True


# ---------------------------------------------------------------------------- Figure 9
def fig9_localization():
    """Can 62-channel EEG localise? Only where the coil illuminates -- and moving the coil
    moves the illumination. Bars are per-node Cramer-Rao bounds; hatched = NO information at
    all (identically zero Jacobian column), which no optimiser can repair."""
    one = np.load(IN / "pernode_crb_1site.npz"); three = np.load(IN / "pernode_crb_3site.npz")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    cap = 300.0
    for k, (pname, title) in enumerate([("a", "(a)  per-node $a$"), ("k", "(b)  per-node $k$")]):
        for off, d, col, lab, sites in [(-0.2, one, BLUE, "1 site (node 0)", {0}),
                                        (+0.2, three, ORANGE, "3 sites (0, 3, 7)", {0,3,7})]:
            # The saved guard flags only EXACTLY-zero sensitivity columns as "no information".
            # Columns at ~1e-13 of the largest are float64 round-off, not signal, and pinv turns
            # them into absurdly SMALL bounds (k@6 reads 7e-07%, i.e. "perfectly determined").
            # Apply the same guard on a RELATIVE scale before plotting.
            labs = [str(x) for x in d["labels"]]
            idx = [labs.index(f"{pname}@{i}") for i in range(int(d["n_nodes"]))]
            v = 100 * d["se_pernode"][idx].copy()
            sens = d["sens_pernode"][idx]
            v[sens <= 1e-8 * sens.max()] = np.inf
            xs = np.arange(len(v))
            fin = np.isfinite(v)
            ax[k].bar(xs[fin]+off, np.minimum(v[fin], cap), 0.38, color=col,
                      label=lab if k == 0 else None, edgecolor="white", linewidth=0.6)
            for xi in xs[~fin]:
                ax[k].bar(xi+off, cap, 0.38, color="white", edgecolor=col, hatch="///", lw=0.6)
        ax[k].set_yscale("log"); ax[k].set_xticks(np.arange(10))
        ax[k].set_xlabel("node"); ax[k].set_title(title); _grid(ax[k])
    ax[0].set_ylabel("per-node CRB (%)")
    ax[0].legend(loc="upper left", fontsize=6.5)
    ax[1].text(0.5, -0.42, "hatched = no information at all (identically zero Jacobian column)",
               transform=ax[1].transAxes, fontsize=6, color=MUTED, ha="center")
    _save(fig, "fig9_localization")
    return True


# --------------------------------------------------------------------------- Figure 10
def fig10_coupling():
    """Coupling forms: more information does not mean more answers.

    (a) Cramer-Rao bound per parameter, each form at its OWN stable operating point (g is a
    potential gain in the Laplacian and a rate gain in Momi's form, so a shared g would be
    meaningless). Momi's sigmoid-outermost form bounds every parameter under 10% -- including
    c1-c4, which the Laplacian cannot resolve because it is linear in E and only the products
    c1*c2, c3*c4 enter there.
    (b) What the fits actually deliver. Despite the better bound, Momi's form is 4x worse
    conditioned, converges 52x worse, and recovers fewer parameters. The information is there
    and the search does not reach it -- the same conclusion this report reached for g at N=2.
    """
    c = np.load(IN / "coupling_c1c2.npz")
    names = [str(x) for x in c["names"]]; x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [2.3, 1]})
    for off, m, col, lab in [(-w/2, "laplacian", BLUE, "Laplacian (neurofe), $g^*$=30"),
                             (+w/2, "momi", ORANGE, "Momi 2023 eq. 11, $g^*$=100")]:
        v = 100 * c[f"{m}_se"]
        ax[0].bar(x + off, np.minimum(v, 300), w*0.92, color=col, label=lab,
                  edgecolor="white", linewidth=0.8)
    ax[0].axhline(10, color=MUTED, lw=.8, ls=":")
    ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(names)
    ax[0].set_ylabel("Cramér–Rao bound (%)"); ax[0].set_title("(a) information available")
    ax[0].legend(loc="upper left", fontsize=6.5); _grid(ax[0])

    cells = {(t, s): np.load(IN / f"cross_{t}__{s}.npz")
             for t in ("laplacian", "momi") for s in ("laplacian", "momi")}
    labs, vals, cols = [], [], []
    for (t, s), d in cells.items():
        labs.append(f"{t[:3]}$\\rightarrow${s[:3]}")
        vals.append(100 * np.median(d["heldout"]))
        cols.append(AQUA if t == s else MUTED)
    ax[1].bar(range(4), vals, 0.66, color=cols, edgecolor="white", linewidth=0.8)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs, fontsize=6)
    ax[1].set_ylabel("held-out error (%)")
    ax[1].set_title("(b) teacher $\\rightarrow$ student")
    ax[1].text(.5, .95, "green = matched", transform=ax[1].transAxes, fontsize=6,
               color=MUTED, ha="center", va="top")
    _grid(ax[1])
    _save(fig, "fig10_coupling")
    return True


def main():
    fig1_mechanism()
    fig2_consequence()
    fig3_step_size()
    fig4_identifiability()
    fig5_recovery()
    fig6_convergence()
    fig7_optimiser()
    fig8_scale()
    fig9_localization()
    fig10_coupling()


if __name__ == "__main__":
    main()
