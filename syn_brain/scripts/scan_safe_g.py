"""N2.6b: largest coupling gain g that keeps each teacher dynamically alive.

Centred coupling's Fisher advantage comes from being able to run at high g (see
docs/network_study_plan.txt, "N3.0 DONE + FISHER GATE"), but S_bar has to stay a CONSTANT or
the gradient breaks, and with S_bar frozen at nominal an off-nominal teacher carries a residual
standing drive g*d_i*(S_teacher - S_bar) that saturates it at high enough g. So the operating
point has to be bought per teacher instead: scan g and take the largest one whose dynamics are
still alive.

Two criteria, and the second is the one that bites. "Alive" = late-window rms of E-I in
[DEAD_BELOW, DIVERGE_ABOVE]. But alive-with-the-clip-on is NOT enough: at high g the U_BOUND
tanh is what bounds the dynamics, and wherever it saturates it also kills d(loss)/d(theta) --
that is the exact mechanism behind the g bias this whole investigation started from
(DECISIONS.md 2026-11-27). A first version of this scan used only the rms criterion with the
clip ON and declared every teacher safe at g=2000, which would have put training deep into the
clip-saturated regime. So we also require GRAD_MIN of the clip's local gradient-survival factor
sech^2(rE/U_BOUND) (1 = untouched, 0 = dead), measured by ds.run(clip_stats=True).

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.scan_safe_g
Writes results/n2_6/safe_g.json
"""
import json
import numpy as np
import torch

from syn_brain.core.paths import RESULTS_DIR, get_logger
from syn_brain.core.anatomy import load_anatomy, pick_sites, site_weights
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds

G_GRID = (50., 100., 200., 400., 700., 1000., 1500., 2000.)
DEAD_BELOW, DIVERGE_ABOVE = 0.005, 50.0
GRAD_MIN = 0.90          # keep >=90% of the gradient through the clip
AMPS = (500., 1000., 2000.)


def late_rms(truth, g, mode, net, ki_all):
    th = {n: torch.tensor(float(g if n == "g" else truth[n]), dtype=torch.float64)
          for n in ds.PARAM_NAMES}
    scale = max(1.0, ds.NOMINAL_EFF["k"] / float(truth["k"]))
    proto = ds.Protocol(ki=np.repeat(ki_all[:4], 3, axis=0),
                        amp=np.tile(np.array(AMPS) * scale, 4), T=400, warmup_ms=1000)
    with torch.no_grad():
        eeg, surv = ds.run(th, net, proto, noise_scale=0.0, coupling_mode=mode, clip_stats=True)
    eeg = eeg[:, 0].numpy()
    if not np.isfinite(eeg).all():
        return float("inf"), 0.0
    late = eeg[..., 300:] - eeg[..., 300:].mean(-1, keepdims=True)
    return float(np.sqrt((late ** 2).mean())), float(surv)


def main():
    log = get_logger("scan_safe_g")
    anat = load_anatomy(10)
    net = ds.Net.from_anatomy(anat)
    sites = pick_sites(anat, 8, seed=0)
    ki_all = np.stack([site_weights(anat, int(s))[:, 0] for s in sites])
    out = []
    for t in range(8):
        truth = draw_teacher(10, seed=t, spread=0.5).effective
        row, sv, safe = {}, {}, None
        for g in G_GRID:
            v, s_ = late_rms(truth, g, "non_diffusive_centred", net, ki_all)
            row[g], sv[g] = v, s_
            if DEAD_BELOW <= v <= DIVERGE_ABOVE and s_ >= GRAD_MIN:
                safe = g
        log.info("t%d drawn_g=%4.0f  safe_g=%s  | %s", t, truth["g"], safe,
                 "  ".join(f"{g:.0f}:rms{row[g]:.2f}/sv{sv[g]:.2f}" for g in G_GRID))
        out.append({"teacher": t, "drawn_g": truth["g"], "safe_g": safe,
                    "late_rms": {str(g): row[g] for g in G_GRID},
                    "grad_survival": {str(g): sv[g] for g in G_GRID}})
    d = RESULTS_DIR / "n2_6"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / "safe_g.json", "w"), indent=1)
    ok = [r for r in out if r["safe_g"]]
    log.info("usable %d/8; safe_g values: %s", len(ok), [r["safe_g"] for r in out])


if __name__ == "__main__":
    main()
