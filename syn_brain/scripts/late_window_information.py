"""Is the late-window failure a lack of INFORMATION, or a cost-function/estimation failure?

Two separate failures were reported together in the draft and need separating:
  (a) late window predicted badly even for TRAINING stimuli -- the late samples are in the loss
      but, measured on this protocol, each carries 43x less weight than an early sample
      (7.1% of the squared-error budget despite 3.3x more samples). Suspect: loss weighting.
  (b) temporal hold-out (fit the early window, predict the late one) -- the late samples are
      not in the loss at all, so reweighting cannot help by construction. The question is
      whether early data CONSTRAINS the parameters that shape the late response.

Both are answered from the saved Jacobian, with no new simulation:
  * CRB per window tells us the information each window carries on its own.
  * For (b) the analytic temporal hold-out: fit on the early window, and the parameter
    covariance is the CRB there; propagating it through the late-window Jacobian,
    E||J_late dtheta||^2 = trace(J_late C_early J_late^T), gives the late-window prediction
    error of the BEST POSSIBLE unbiased estimator. If that is small and the trained models
    give 46-91%, the gap is estimation, not information.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.late_window_information
"""
import numpy as np

from syn_brain.core.paths import RESULTS_DIR
from syn_brain.core.ladder import REAL_BASELINE_STD_UV

PULSE_END, EARLY_END, T_END = 120, 170, 400     # pulse at 110-120; "late" = >~60 ms after it
SIGMA = REAL_BASELINE_STD_UV


def crb(J, sigma=SIGMA):
    F = J.T @ J / sigma ** 2
    return np.sqrt(np.clip(np.diag(np.linalg.pinv(F, rcond=1e-15)), 0, None)), F


def main():
    d = np.load(RESULTS_DIR / "identifiability" / "nominal.npz")
    Jf, y0, names = d["J"], d["y0"], [str(s) for s in d["names"]]
    win = {"whole (100-400)": (100, T_END), "early (100-170)": (100, EARLY_END),
           "late (170-400)": (EARLY_END, T_END)}

    print("CRB relative SE (%), nominal teacher, 10 nodes, 8 sites x 3 amplitudes, "
          f"sigma={SIGMA} uV\n")
    print(f"{'window':<18}" + "".join(f"{n:>9}" for n in names))
    C = {}
    for lab, (a, b) in win.items():
        J = Jf[:, :, a:b].reshape(-1, len(names))
        se, F = crb(J)
        C[lab] = np.linalg.pinv(F, rcond=1e-15)
        print(f"{lab:<18}" + "".join(f"{100*v:>8.2g}%" for v in se))

    # ---- analytic temporal hold-out: estimate from EARLY, predict LATE ----
    Jl = Jf[:, :, EARLY_END:T_END].reshape(-1, len(names))
    yl = y0[:, :, EARLY_END:T_END].reshape(-1)
    yl_bc = yl - y0[:, :, :100].mean(-1).reshape(-1, 1).repeat(T_END - EARLY_END, 1).reshape(-1)
    for src in ("early (100-170)", "whole (100-400)"):
        var = float(((Jl @ C[src]) * Jl).sum())   # trace(J C J^T) without forming it
        rms_err = np.sqrt(var / Jl.shape[0])
        rms_sig = np.sqrt((yl_bc ** 2).mean())
        print(f"\nfit on {src:<18} -> best-possible LATE-window prediction error")
        print(f"   rms error {rms_err:.4f} uV   vs late signal rms {rms_sig:.4f} uV"
              f"   = {100*rms_err/rms_sig:.2f}% relative")
    print(f"\n   (trained models reported 46-91% on this test; 5-30% even on training stimuli)")


if __name__ == "__main__":
    main()
