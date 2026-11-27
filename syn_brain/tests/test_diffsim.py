"""core/diffsim.py must reproduce core/simulator.py (which tests/test_simulator.py pins to
neurofe's JansenRit.forward) wherever it is not deliberately different.

This test exists because it did not. diffsim held the Laplacian self term dg @ E for the whole
1 ms sample while neurofe recomputes it every 0.1 ms sub-step; the resulting delayed high-gain
negative self-loop fabricated a ~60 Hz divergence that scaled with g, and the whole N2/N2.5
network study was run and interpreted on it before anyone compared the two simulators
(reports/DECISIONS.md, 2026-11-27 audit). simulator.py was validated against neurofe and sat
unused next to the module that produced every network number.

diffsim's documented deliberate deviations are switched off or matched here: integer delays
(integer_delays=True), no noise (noise_scale=0, which also removes the RNG-stream difference),
float64 vs simulator's float32 (hence rtol 1e-4, the same tolerance test_simulator.py uses
against neurofe), and warmup_ms=0 so both start from the same state at t=0.
"""

import numpy as np
import torch

from syn_brain.core import paths  # noqa: F401  (puts neurofe on sys.path)
from syn_brain.core.anatomy import load_anatomy, pulse_stimulus, site_weights
from syn_brain.core.params import draw_teacher
from syn_brain.core.simulator import simulate
from syn_brain.core import diffsim as ds

T = 60
PULSE = (20, 30)
AMP = 1000.0


def _run_both(seed: int, n_nodes: int = 10):
    anat = load_anatomy(n_nodes)
    tp = draw_teacher(anat.n_nodes, seed=seed, spread=0.5)
    truth = tp.effective
    ki_col = site_weights(anat, centre=2)                    # (N, 1)
    stim = pulse_stimulus(anat.n_nodes, 10, n_tp=T, pulse=PULSE, amp=AMP)

    # Both simulators start from an all-zero state, as diffsim does by default.
    hx = torch.zeros((1, anat.n_nodes, 3, 2), dtype=torch.float32)
    hE = torch.zeros((1, anat.n_nodes, ds.DELAYS_MAX), dtype=torch.float32)
    eeg_ref, _, _ = simulate(tp.raw, anat.sc, anat.dist, anat.lm, ki_col, stim,
                             w_bb=tp.w_bb, hx=hx, hE=hE, noise_scale=0.0)

    proto = ds.Protocol(ki=ki_col[:, 0][None, :], amp=np.array([AMP]),
                        pulse=PULSE, T=T, warmup_ms=0)
    net = ds.Net.from_anatomy(anat)
    theta = {n: torch.tensor(float(truth[n]), dtype=torch.float64) for n in ds.PARAM_NAMES}
    with torch.no_grad():
        eeg_ours = ds.run(theta, net, proto, noise_scale=0.0, integer_delays=True,
                          coupling_mode="laplacian")[0, 0]
    return eeg_ours.numpy(), eeg_ref[0]


def test_matches_simulator_nominal_teacher():
    ours, ref = _run_both(seed=0)
    np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=1e-5)


def test_matches_simulator_high_g_teacher():
    """Teacher 4 has the largest drawn g of the N2 gate (1461). The self-term hold showed up
    only at high g, so a low-g-only test would have passed straight through the bug.

    Checked both ways: with the hold reintroduced these two cases fail on 82% of samples
    (max relative difference 0.36); a looser "did it blow up" guard did NOT catch it at this
    window length, so the tolerance comparison is doing the work, not a magnitude heuristic.
    """
    ours, ref = _run_both(seed=4)
    np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=1e-5)


def test_centred_coupling_rest_is_independent_of_g():
    """The defining property of coupling_mode="non_diffusive_centred" (N3.0 unit check).

    At rest every coupling term is S_bar - S_bar = 0, so the resting state must not move when
    g changes. Plain non-diffusive fails this by construction (its standing drive g*d_i*S_bar
    grows with g, which is what drives the network into saturation at the teachers' drawn g).
    """
    anat = load_anatomy(10)
    net = ds.Net.from_anatomy(anat)
    ki = site_weights(anat, centre=2)[:, 0][None, :]
    base = {n: float(ds.NOMINAL_EFF[n]) for n in ds.PARAM_NAMES}

    def rest_eeg(mode, g):
        theta = {n: torch.tensor(g if n == "g" else base[n], dtype=torch.float64)
                 for n in ds.PARAM_NAMES}
        proto = ds.Protocol(ki=ki, amp=np.array([0.0]), pulse=(10, 11), T=50, warmup_ms=2000)
        with torch.no_grad():
            return float(ds.run(theta, net, proto, noise_scale=0.0, coupling_mode=mode)[0, 0, 0, -1])

    centred = [rest_eeg("non_diffusive_centred", g) for g in (100.0, 1000.0, 5000.0)]
    assert max(centred) - min(centred) < 1e-9, f"centred rest moved with g: {centred}"

    plain = [rest_eeg("non_diffusive", g) for g in (100.0, 1000.0, 5000.0)]
    assert max(plain) - min(plain) > 1e-3, "plain non-diffusive should be g-dependent at rest"


def test_resting_rate_matches_stability_solver():
    from syn_brain.core import stability as st
    roots = st.quiet_fixed_point(ds.NOMINAL_EFF)
    assert len(roots) == 1
    np.testing.assert_allclose(ds.resting_state(), roots[0], rtol=1e-6)
