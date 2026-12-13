"""Figures for paper/problem_formulation/report.tex (problem-formulation paper draft).

Every number plotted here is TABULATED, copied from reports/DECISIONS.md entries of 2026-12-11
and 2026-12-12 (coupling crossover, localisation, per-region fit) and from the scorecard in
reports/executive_summary.pdf. No results files are read: the December result directories are
not in git, and this document must build from the repository alone. Two further figures
(scale.pdf, localization.pdf) are copies of paper/node1v2/figs/fig8_scale.pdf and
fig9_localization.pdf, which ARE produced from results by scripts/node1v2_figures.py.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.problem_formulation_figures

Style follows scripts/node1v2_figures.py: categorical blue / orange / aqua, every series also
differs in hatch or marker, no dual axes, recessive grid.
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from syn_brain.core.paths import SYN_ROOT

OUT = SYN_ROOT / "paper" / "problem_formulation" / "figs"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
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
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ----------------------------------------------------------------------------------------------
def fig_schematic():
    """The problem as a pipeline: montage -> stimulus field -> network -> sensors -> fit ->
    reportable set. Three gates sit between a parameter and a report: identifiable, findable,
    form-robust. Drawn, not computed."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(-0.05, 10.3); ax.set_ylim(0, 4); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f8", ec="#9db4cc", fs=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, text=None, dy=0.18):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     lw=0.8, color=MUTED))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom",
                    fontsize=6.5, color=MUTED)

    # top row: the forward chain, with the decision variables above it
    y = 2.3; h = 0.8
    box(0.1, y, 1.7, h, "montage $M$\nsites, intensities", bold=True)
    box(2.2, y, 1.7, h, "stimulus field\n(spot radius $\\sigma$)")
    box(4.3, y, 1.9, h, "JR network\n$\\theta_{\\rm global},\\ \\theta_{\\rm region}$\ncoupling form $F$")
    box(6.6, y, 1.5, h, "EEG sensors\n(leadfield, noise)")
    box(8.5, y, 1.6, h, "fit\n(gradient search)")
    arrow(1.8, y + h / 2, 2.2, y + h / 2)
    arrow(3.9, y + h / 2, 4.3, y + h / 2)
    arrow(6.2, y + h / 2, 6.6, y + h / 2)
    arrow(8.1, y + h / 2, 8.5, y + h / 2)
    ax.set_xlim(-0.05, 10.3)
    ax.text(0.95, y + h + 0.12, "design variable", ha="center", va="bottom", fontsize=6.5, color=BLUE)
    ax.text(5.25, y + h + 0.12, "modelling choice ($F$) and unknowns ($\\theta$)", ha="center",
            va="bottom", fontsize=6.5, color=BLUE)
    ax.text(9.2, y + h + 0.12, "the estimator", ha="center", va="bottom", fontsize=6.5, color=BLUE)

    # bottom row: the three gates
    yb = 0.35; hb = 0.9
    box(0.1, yb, 3.1, hb, "IDENTIFIABLE\nCRB$(\\varphi\\,|\\,M,F)\\leq\\tau$\nset by the stimulus field, not the SC",
        fc="#e6f4ea", ec="#6aa876", fs=6.3)
    box(3.45, yb, 3.1, hb, "FINDABLE\nfit error $\\leq\\tau$ with the pipeline\nfails at $N{=}2$ and for the sigmoidal form",
        fc="#fbeaea", ec="#c97b7b", fs=6.3)
    box(6.8, yb, 3.2, hb, "FORM-ROBUST\nholds when $F$ is wrong\nso far only $k$",
        fc="#fff4e0", ec="#e0a84a", fs=6.3)
    ax.text(5.0, yb - 0.25, "reportable  =  identifiable  AND  findable  AND  form-robust",
            ha="center", va="center", fontsize=8, fontweight="bold")
    arrow(9.2, y, 8.4, yb + hb, dy=0)
    _save(fig, "schematic")


# ----------------------------------------------------------------------------------------------
def fig_crossover():
    """Coupling crossover (DECISIONS 2026-12-11, C3): teacher form x student form, N=10, 16
    teachers, each form at its own g*. Cell colour = held-out error; cell text = identified set.
    Read: assuming the wrong form costs 7-12x in prediction, and only k survives every cell."""
    forms = ["diffusive\n(Laplacian)", "sigmoidal"]
    heldout = np.array([[4.1, 43.5], [48.2, 30.5]])          # rows = teacher, cols = student
    ident = [["3: $a,\\mu,k$", "1: $k$"], ["2: $a,k$", "1: $k$"]]
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    im = ax.imshow(heldout, cmap="Oranges", vmin=0, vmax=55)
    for i in range(2):
        for j in range(2):
            ax.text(j, i - 0.13, f"held-out {heldout[i, j]:.1f}%", ha="center", va="center",
                    fontsize=8, color=INK if heldout[i, j] < 35 else "white", fontweight="bold")
            ax.text(j, i + 0.17, f"identified {ident[i][j]}", ha="center", va="center", fontsize=7.5,
                    color=INK if heldout[i, j] < 35 else "white")
    ax.set_xticks([0, 1]); ax.set_xticklabels(forms); ax.set_yticks([0, 1]); ax.set_yticklabels(forms)
    ax.set_xlabel("student (assumed) coupling form"); ax.set_ylabel("teacher (true) coupling form")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("held-out prediction error, $N=10$, 16 teachers")
    _save(fig, "crossover")


# ----------------------------------------------------------------------------------------------
def fig_coverage():
    """(a) Regions resolvable at CRB <= 10% vs number of stimulation sites (N=100, Fisher
    partition; DECISIONS 2026-12-11 localisation entry). (b) The dissociation at site 63: two
    nodes with identical connectivity to the site (SC 0.023) differ 8x in sensitivity by whether
    they lie inside the stimulus spot; plus the site-27 node that sits inside the spot."""
    sites = np.array([1, 2, 4, 8]); regions = np.array([2, 3, 8, 15])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    a.plot(sites, regions, "o-", color=BLUE, lw=1.2, ms=5, label="measured (N = 100)")
    a.plot(sites, sites, ":", color=GREY, lw=0.9, label="1 region per site")
    a.plot(sites, 2 * sites, "--", color=GREY, lw=0.9, label="2 regions per site")
    for x, y in zip(sites, regions):
        a.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7)
    a.set_xscale("log", base=2); a.set_xticks(sites); a.set_xticklabels([str(s) for s in sites])
    a.set_xlabel("stimulation sites"); a.set_ylabel("regions resolvable at CRB $\\leq$ 10%")
    a.set_title("(a) ~1-2 resolvable regions per site"); a.legend(loc="upper left")
    _grid(a)

    labels = ["node 71\ninside spot\nSC 0.023", "node 61\noutside spot\nSC 0.023", "site-27 node\ninside spot\n22% of drive"]
    vals = [17.6, 2.2, 69.0]
    cols = [ORANGE, BLUE, ORANGE]
    bars = b.bar(range(3), vals, color=cols, width=0.6)
    bars[1].set_hatch("///"); bars[1].set_edgecolor("white")
    b.axhline(10, color=GREY, ls=":", lw=0.9); b.text(2.45, 11, "10% bar", fontsize=6.5, color=MUTED, ha="right")
    b.set_xticks(range(3)); b.set_xticklabels(labels, fontsize=6.8)
    b.set_ylabel("sensitivity, % of peak")
    b.set_title("(b) inside vs outside the spot, site 63")
    _grid(b)
    _save(fig, "coverage")


# ----------------------------------------------------------------------------------------------
def fig_per_region():
    """Per-region fit (DECISIONS 2026-12-12): N=50, 5 regions, 5 sites, per-region a + 8 globals
    vs a single global a on the same data. Bars = median |error| over 8 teachers, marker = worst
    teacher. Dotted lines = the pre-registered thresholds (median 10%, worst 25%)."""
    sizes = [10, 9, 17, 9, 5]
    reg_med = [0.1, 0.0, 0.0, 0.1, 0.1]; reg_worst = [0.2, 0.2, 0.2, 0.2, 0.2]
    glo_med = [8.3, 13.5, 17.1, 10.7, 16.7]; glo_worst = [17.0, 69.5, 27.9, 39.8, 25.8]
    x = np.arange(5); w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    med_floor = 0.03   # 0.0% medians drawn at the floor so they are visible on a log axis
    ax.bar(x - w / 2, np.maximum(reg_med, med_floor), w, color=BLUE, label="regional arm: per-region $a$ (median)")
    ax.bar(x + w / 2, glo_med, w, color=ORANGE, hatch="///", edgecolor="white",
           label="control: one global $a$ (median)")
    ax.scatter(x - w / 2, reg_worst, marker="_", s=120, color=INK, zorder=3, label="worst of 8 teachers")
    ax.scatter(x + w / 2, glo_worst, marker="_", s=120, color=INK, zorder=3)
    ax.axhline(10, color=GREY, ls=":", lw=0.9); ax.axhline(25, color=GREY, ls="--", lw=0.9)
    ax.text(4.55, 10.8, "median ≤ 10%", fontsize=6.5, color=MUTED, ha="right")
    ax.text(4.55, 27, "worst ≤ 25%", fontsize=6.5, color=MUTED, ha="right")
    ax.set_yscale("log"); ax.set_ylim(0.02, 120)
    ax.set_xticks(x); ax.set_xticklabels([f"region {i}\n{n} nodes, 1 site" for i, n in enumerate(sizes)])
    ax.set_ylabel("|relative error| on $a$ (%)")
    ax.set_title("per-region $a$: 5/5 regions identified (worst 0.2%)  ·  one global $a$: 1/5, loss 4800× worse")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    _grid(ax)
    _save(fig, "per_region")


# ----------------------------------------------------------------------------------------------
def fig_scorecard():
    """What is reportable, by parameter and setting. Categories copied from the executive
    summary scorecard (v6). This is the matrix the problem formulation asks to fill."""
    params = ["$k$ stim. gain", "$a$ exc. rate", "$\\mu$ velocity", "$b$ inh. rate",
              "$c_3c_4$ inh. loop", "$c_1c_2$ exc. loop", "$g$ coupling", "$A,B,v_{max}$"]
    settings = ["single node\nrest", "single node\nactive + rich", "network $N{=}10$\nall 9 fitted",
                "robust to\nwrong form", "regional\n$N{=}50$, 5 coils"]
    # codes: 3 identified, 2 median ok / worst fails or partial, 1 not, 0 structurally absent, -1 not tested
    C = np.array([
        [3, 3, 3, 3, 0],
        [3, 3, 3, 2, 3],
        [-2, -2, 2, 1, -2],
        [2, 3, 2, 1, -1],
        [1, 3, 2, 1, -1],
        [1, 3, 2, 1, -1],
        [-2, -2, 2, 1, -2],
        [0, 0, 0, -2, -2],
    ])
    txt = [
        ["ID", "ID", "ID 0.0%", "YES 4/4", "absent\naway from coil"],
        ["ID", "ID", "ID 0.1%", "2/4", "5/5 regions\n0.1%"],
        ["n/a", "n/a", "0.1% med.\ngated", "1/4", "global"],
        ["weak", "ID", "2.5% med.\nworst fails", "never", "not tested"],
        ["NOT", "ID 4.0%", "8% med.\nworst fails", "never", "not tested"],
        ["NOT", "ID 7.5%", "10-12% med.\nworst fails", "never", "not tested"],
        ["n/a", "n/a", "1.6% med.\n(44.7% at N=2)", "form-specific", "global"],
        ["symmetry", "symmetry", "fixed", "n/a", "n/a"],
    ]
    colour = {3: "#cfe9d6", 2: "#fde9c9", 1: "#f6d2d2", 0: "#e2e2e2", -1: "#f7f7f5", -2: "#f7f7f5"}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            ax.add_patch(FancyBboxPatch((j, C.shape[0] - 1 - i), 0.96, 0.96, boxstyle="square,pad=0",
                                        fc=colour[C[i, j]], ec="white", lw=1.5))
            ax.text(j + 0.48, C.shape[0] - 1 - i + 0.48, txt[i][j], ha="center", va="center", fontsize=6.6)
    ax.set_xlim(0, C.shape[1]); ax.set_ylim(0, C.shape[0]); ax.set_aspect("auto")
    ax.set_xticks(np.arange(C.shape[1]) + 0.48); ax.set_xticklabels(settings, fontsize=7)
    ax.set_yticks(np.arange(C.shape[0]) + 0.48); ax.set_yticklabels(params[::-1], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    handles = [plt.Rectangle((0, 0), 1, 1, fc=colour[3], ec="white"), plt.Rectangle((0, 0), 1, 1, fc=colour[2], ec="white"),
               plt.Rectangle((0, 0), 1, 1, fc=colour[1], ec="white"), plt.Rectangle((0, 0), 1, 1, fc=colour[0], ec="white")]
    ax.legend(handles, ["identified (median ≤ 10%, worst ≤ 25%)", "median passes, worst subject fails",
                        "not identified / not robust", "structurally absent"],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6.8)
    _save(fig, "scorecard")


if __name__ == "__main__":
    fig_schematic(); fig_crossover(); fig_coverage(); fig_per_region(); fig_scorecard()
