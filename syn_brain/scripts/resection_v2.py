"""Virtual resection, redesigned so the intervention actually moves the observable.

WHY v1 FAILED. scripts/virtual_resection.py measured the resection effect as the change in
late-window EEG r.m.s. averaged over all channels. Every effect came out <= 0.09%, so its
"the wrong model cannot rank resections" verdict was correlating noise with noise -- the TRUE
model could not have ranked them either. That verdict is discarded, not reported.

The cause: with stimulation at a single site the observable is dominated by the LOCAL response
of the stimulated parcel, which by construction a distant resection cannot change. The signal
that a resection does affect is the part the NETWORK produced -- the delayed echo arriving at
other nodes.

WHAT v2 MEASURES INSTEAD, two observables kept separate on purpose:
  source   r.m.s. of E at the NON-stimulated nodes, after the first echo can have arrived.
           This is purely network-driven: with no coupling it would be ~0. It is what the model
           says happens.
  eeg      the same window at the 62 sensors. This is what a clinician could actually measure.
If `source` moves and `eeg` does not, the model predicts a real effect that EEG cannot see --
which is itself a clinical finding about what TMS-EEG can validate.

SANITY GATE (checked before any ranking is computed): resecting the stimulated node's strongest
partner must produce a large effect under the TEACHER. If it does not, the setup still has no
signal and no ranking claim may be made. This is the check v1 lacked.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.resection_v2
"""
from __future__ import annotations
import numpy as np, torch
from scipy.stats import spearmanr
from syn_brain.core.paths import get_logger
from syn_brain.core.params import draw_teacher
from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy
from syn_brain.scripts.node1v2_study import OUT, AMPS, PULSE, T, WARM, WINDOW, NAMES9
from syn_brain.scripts.coupling_crossover import GSTAR, SEEDS, N
from syn_brain.scripts.virtual_resection import lesioned

T_MODE, S_MODE = "non_diffusive_centred", "laplacian"
SITE = 0
ECHO0 = 200          # ms: past the longest conduction delay, so only network-borne activity


def run(net, theta, mode):
    """Return (source E at non-stimulated nodes, eeg), both in the echo window."""
    n = len(next(iter(theta.values())))
    ki = np.zeros((n * len(AMPS), net.n)); ki[:, SITE] = 1.0
    p = ds.Protocol(ki=ki, amp=np.tile(np.array(AMPS), n), pulse=PULSE, T=T, warmup_ms=WARM)
    th = {k: v.repeat_interleave(len(AMPS)) for k, v in theta.items()}
    with torch.no_grad():
        eeg, state = ds.run(th, net, p, noise_scale=0.0, coupling_mode=mode, return_state=True)
    E = state[0][..., 1, :] if isinstance(state, tuple) else None
    return eeg.mean(1).numpy(), E


def rms_echo(eeg):
    y = ds.baseline_correct(torch.tensor(eeg))[..., ECHO0:].numpy()
    return np.sqrt((y ** 2).mean((-1, -2)))


def main():
    log = get_logger("resection_v2")
    net = ds.Net.from_anatomy(load_anatomy(N))
    n_t = len(SEEDS)
    truths = [draw_teacher(N, seed=s, spread=0.5).effective for s in SEEDS]
    th_true = {k: torch.tensor([float(t[k]) for t in truths], dtype=torch.float64)
               for k in ds.PARAM_NAMES}
    th_true["g"] = th_true["g"] * (GSTAR[T_MODE] / ds.NOMINAL_EFF["g"])
    d = np.load(OUT / f"cross_{T_MODE}__{S_MODE}.npz")
    s_base = dict(ds.NOMINAL_EFF, g=GSTAR[S_MODE])
    th_fit = {k: torch.full((n_t,), float(s_base[k]), dtype=torch.float64)
              for k in ds.PARAM_NAMES}
    for j, n in enumerate(NAMES9):
        th_fit[n] = torch.tensor(s_base[n] * np.exp(d["z_fit"][:, j]))

    base_t = rms_echo(run(net, th_true, T_MODE)[0]).reshape(n_t, -1).mean(1)
    base_s = rms_echo(run(net, th_fit, S_MODE)[0]).reshape(n_t, -1).mean(1)
    log.info("echo-window (>=%d ms) EEG r.m.s.: teacher %.4f uV, student %.4f uV",
             ECHO0, float(np.median(base_t)), float(np.median(base_s)))

    # --- SANITY GATE: cut the stimulated node's strongest partner ------------------------
    w = net.w_n.numpy()[SITE].copy(); w[SITE] = -1
    strongest = int(np.argmax(w))
    e_t = rms_echo(run(lesioned(net, [strongest]), th_true, T_MODE)[0]).reshape(n_t, -1).mean(1)
    gate = float(np.median(np.abs(e_t - base_t) / base_t))
    log.info("SANITY GATE: resecting node %d (strongest partner of the stimulated node %d) "
             "changes the teacher's echo by %.1f%%", strongest, SITE, 100 * gate)
    if gate < 0.05:
        log.info("GATE FAILED (<5%%): the setup still has no resection signal. "
                 "No ranking claim may be made.")
        return
    log.info("GATE PASSED: there is a real effect to rank.")

    cands = [c for c in range(N) if c != SITE]
    E_t = np.zeros((len(cands), n_t)); E_s = np.zeros((len(cands), n_t))
    for i, c in enumerate(cands):
        ln = lesioned(net, [c])
        E_t[i] = (rms_echo(run(ln, th_true, T_MODE)[0]).reshape(n_t, -1).mean(1) - base_t) / base_t
        E_s[i] = (rms_echo(run(ln, th_fit, S_MODE)[0]).reshape(n_t, -1).mean(1) - base_s) / base_s
        log.info("  resect %2d: teacher %+8.2f%%   student(laplacian) %+8.2f%%",
                 c, 100 * np.median(E_t[i]), 100 * np.median(E_s[i]))

    log.info("effect SIZE: teacher max |effect| %.1f%%, student max |effect| %.1f%%  (ratio %.1fx)",
             100 * np.abs(np.median(E_t, 1)).max(), 100 * np.abs(np.median(E_s, 1)).max(),
             np.abs(np.median(E_t, 1)).max() / max(np.abs(np.median(E_s, 1)).max(), 1e-12))
    rho = [spearmanr(E_t[:, s], E_s[:, s]).statistic for s in range(n_t)]
    top_ok = int((E_t.argmax(0) == E_s.argmax(0)).sum())
    log.info("--- does the WRONG model rank resections correctly? ---")
    log.info("Spearman over %d candidates: median %+.2f (min %+.2f max %+.2f); top-1 agree %d/%d",
             len(cands), float(np.median(rho)), float(np.min(rho)), float(np.max(rho)),
             top_ok, n_t)
    log.info("VERDICT (rho>=0.7 fixed beforehand): %s",
             "USEFUL FOR SURGICAL PLANNING" if np.median(rho) >= 0.7 else "NOT USEFUL")
    np.savez_compressed(OUT / "resection_v2.npz", E_t=E_t, E_s=E_s, rho=np.array(rho),
                        cands=np.array(cands), gate=gate, strongest=strongest)
    log.info("saved resection_v2.npz")


if __name__ == "__main__":
    main()
