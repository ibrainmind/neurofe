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
def fig3_identifiability():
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
    _save(fig, "fig3_identifiability")


# ---------------------------------------------------------------------------- Figure 4
def fig4_recovery():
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
    axes[0].text(.02, .95, "dots = subjects, bar = median, dotted = 20%",
                 transform=axes[0].transAxes, fontsize=6.5, color=MUTED, va="top")
    _save(fig, "fig4_recovery")


# ---------------------------------------------------------------------------- Figure 5
def fig5_step_size():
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
    _save(fig, "fig5_step_size")


def main():
    fig1_mechanism()
    fig2_consequence()
    fig3_identifiability()
    fig4_recovery()
    fig5_step_size()


if __name__ == "__main__":
    main()
