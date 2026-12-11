"""C1/C2: calibrate each coupling form's operating point, then compare identifiability there.

Plan and pre-registered thresholds: syn_brain/docs/coupling_comparison_plan.txt

The design point: g is NOT the same physical quantity across forms (the Laplacian's coupling is
a potential, momi's is a firing rate), so every form is calibrated to its OWN g* = argmax of
rms dEEG/dlog g before anything is compared. Comparing at a shared g is a negative control.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.coupling_compare
"""
from __future__ import annotations
import numpy as np, torch
from syn_brain.core.paths import get_logger
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy
from syn_brain.scripts.node1v2_study import OUT, AMPS, PULSE, T, WARM, WINDOW, NAMES9, crb

FORMS = ("laplacian", "momi", "non_diffusive", "non_diffusive_centred")
GRID = np.array([1., 3., 10., 30., 100., 300., 1000., 3000.])
H = 1e-4
N = 10


def _proto(n_sets):
    ki = np.zeros((n_sets * len(AMPS), N)); ki[:, 0] = 1.0
    return ds.Protocol(ki=ki, amp=np.tile(np.array(AMPS), n_sets), pulse=PULSE, T=T,
                       warmup_ms=WARM)


def eeg(net, z, mode, base):
    zf = torch.zeros((len(AMPS), len(ds.PARAM_NAMES)), dtype=torch.float64)
    for i, n in enumerate(NAMES9):
        zf[:, ds.PARAM_NAMES.index(n)] = float(z[i])
    with torch.no_grad():
        e = ds.run(ds.theta_from_z(zf, base=base), net, _proto(1), noise_scale=0.0,
                   coupling_mode=mode)
        return ds.baseline_correct(e.mean(1))[..., WINDOW[0]:WINDOW[1]].numpy()


def stable(net, mode, g):
    """Is this operating point physiological, or only bounded by the numerical clip?

    The input clip (U_BOUND) is a numerical guard, not physiology. A form that stays finite
    ONLY because of it is diverging, and near-divergence produces enormous derivatives -- which
    is exactly what an unconstrained argmax of the sensitivity will chase. (It did: the first
    version of this script picked g*=3000 for the Laplacian, where sensitivity reads 1.8e+02 and
    the CRB on `a` reads 0.001%, both artifacts.) So g* is the argmax over operating points that
    remain finite with the clip DISABLED.
    """
    base = dict(ds.NOMINAL_EFF, g=float(g))
    u0 = ds.U_BOUND
    ds.U_BOUND = 1e9
    try:
        y = eeg(net, np.zeros(len(NAMES9)), mode, base)
    finally:
        ds.U_BOUND = u0
    return bool(np.isfinite(y).all()) and float(np.abs(y).max()) < 1e4


def main():
    log = get_logger("coupling_compare")
    net = ds.Net.from_anatomy(load_anatomy(N))
    res = {}
    for mode in FORMS:
        sens = []
        for g in GRID:
            base = dict(ds.NOMINAL_EFF, g=float(g))
            z = np.zeros(len(NAMES9)); gi = NAMES9.index("g")
            a = eeg(net, np.eye(len(NAMES9))[gi] * H, mode, base)
            b = eeg(net, -np.eye(len(NAMES9))[gi] * H, mode, base)
            s = float(np.sqrt((((a - b) / (2 * H)) ** 2).mean()))
            sens.append(s if np.isfinite(s) else 0.0)
        sens = np.array(sens)
        ok = np.array([stable(net, mode, g) for g in GRID])
        masked = np.where(ok, sens, -np.inf)
        gstar = float(GRID[int(np.argmax(masked))])
        res[f"{mode}_stable"] = ok
        log.info("C1 %-22s clip-off stable at g = %s", mode,
                 " ".join(f"{int(g)}" for g, o in zip(GRID, ok) if o) or "(none)")
        res[f"{mode}_sens"] = sens
        res[f"{mode}_gstar"] = gstar
        log.info("C1 %-22s g* = %7.0f   sens(g) = %s", mode, gstar,
                 " ".join(f"{v:.2e}" for v in sens))

    for mode in FORMS:
        gstar = res[f"{mode}_gstar"]
        base = dict(ds.NOMINAL_EFF, g=gstar)
        cols = []
        for i in range(len(NAMES9)):
            d = np.eye(len(NAMES9))[i] * H
            cols.append((eeg(net, d, mode, base) - eeg(net, -d, mode, base)) / (2 * H))
        J = np.stack(cols, -1)
        se, ev, sv = crb(J, NAMES9)
        res[f"{mode}_se"], res[f"{mode}_sens_all"] = se, sv
        pos = ev[ev > 0]
        cond = pos.max() / pos.min() if len(pos) else np.inf
        res[f"{mode}_cond"] = cond
        log.info("C2 %-22s at g*=%-6.0f cond=%.2e  CRB: %s", mode, gstar, cond,
                 "  ".join(f"{n}={100*v:.3g}%" if np.isfinite(v) else f"{n}=inf"
                           for n, v in zip(NAMES9, se)))
        ident = [n for n, v in zip(NAMES9, se) if np.isfinite(v) and v <= 0.10]
        log.info("    parameters with CRB <= 10%%: %s", ident)
    np.savez_compressed(OUT / "coupling_c1c2.npz", names=np.array(NAMES9), grid=GRID,
                        forms=np.array(FORMS), **res)
    log.info("saved coupling_c1c2.npz")


if __name__ == "__main__":
    main()
