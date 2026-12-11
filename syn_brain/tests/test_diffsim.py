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


def test_batched_parameters_match_separate_runs():
    """One run() call with per-row parameters must equal N separate runs, bit for bit.

    This is what makes batched fitting safe: the Euler loop is dispatch-bound, so widening the
    batch is nearly free (8x the work for ~1.4x the wall-clock), but only if per-row parameters
    are wired through correctly. Teacher mu differs per row here, so the per-row fractional
    delay indices are exercised -- the part most likely to be silently broadcast wrong.

    Not bit-exact, and the tolerance is justified rather than tuned until green. A 0-dim
    parameter and a (B,1,1) one take different multiply kernels, so the two paths round
    differently. Measured: the gap is a CONSTANT 3.55e-15 absolute (~2 ULP) and is unchanged
    from 1,100 to 20,000 Euler steps, i.e. a round-off floor that does not accumulate -- a real
    logic error would grow with integration length. It is also unchanged with integer_delays
    (which bypasses the fractional-delay code) and with identical mu on every row, so it is not
    coming from the delay indexing. atol 1e-12 clears it by three orders while staying ~11
    orders tighter than the self-term-hold bug this file exists to catch (0.36 relative).
    """
    from syn_brain.core.params import draw_teacher
    anat = load_anatomy(10)
    net = ds.Net.from_anatomy(anat)
    ki_col = site_weights(anat, centre=2)[:, 0][None, :]
    seeds = (0, 3, 5)
    amp = np.array([AMP])

    sep = []
    for sd in seeds:
        tr = draw_teacher(10, seed=sd, spread=0.5).effective
        th = {n: torch.tensor(float(tr[n]), dtype=torch.float64) for n in ds.PARAM_NAMES}
        proto = ds.Protocol(ki=ki_col, amp=amp, pulse=PULSE, T=T, warmup_ms=50)
        with torch.no_grad():
            sep.append(ds.run(th, net, proto, noise_scale=0.0)[:, 0].numpy())
    sep = np.concatenate(sep, 0)

    truths = [draw_teacher(10, seed=sd, spread=0.5).effective for sd in seeds]
    protob = ds.Protocol(ki=np.tile(ki_col, (len(seeds), 1)), amp=np.tile(amp, len(seeds)),
                         pulse=PULSE, T=T, warmup_ms=50)
    thb = {n: torch.tensor([float(t[n]) for t in truths], dtype=torch.float64)
           for n in ds.PARAM_NAMES}
    with torch.no_grad():
        bat = ds.run(thb, net, protob, noise_scale=0.0)[:, 0].numpy()

    assert len({round(float(t["mu"]), 6) for t in truths}) == len(seeds), "mu must differ per row"
    np.testing.assert_allclose(sep, bat, rtol=1e-9, atol=1e-12)


def _pernode_setup(n_nodes=10):
    anat = load_anatomy(n_nodes)
    net = ds.Net.from_anatomy(anat)
    ki = site_weights(anat, centre=2)[:, 0][None, :]
    proto = ds.Protocol(ki=ki, amp=np.array([AMP]), pulse=PULSE, T=T, warmup_ms=50)
    theta = {n: torch.tensor(float(ds.NOMINAL_EFF[n]), dtype=torch.float64)
             for n in ds.PARAM_NAMES}
    return net, proto, theta


def test_per_node_uniform_matches_scalar_bit_for_bit():
    """(i) A per-node vector whose entries are all equal must give EXACTLY the scalar answer.

    This is the backward-compatibility guarantee for the per-node extension, and it is asserted
    bit-for-bit (not allclose) on purpose. The whole point of a per-node parameter is that the
    JR equations already act elementwise on the (B, N, 1) state, so broadcasting a (1, N, 1)
    constant must hit the same arithmetic as broadcasting a 0-dim one -- if it does not, the
    node axis has been wired to the wrong place and every per-node CRB built on it is wrong.
    Parameters are checked one at a time so a failure names the culprit.
    """
    net, proto, theta = _pernode_setup()
    with torch.no_grad():
        ref = ds.run(theta, net, proto, noise_scale=0.0)
    for name in ds.PARAM_NAMES:
        if name == "mu":
            continue                       # pairwise delay, not a node property -- see below
        th = dict(theta)
        th[name] = ds.per_node(np.full(net.n, float(ds.NOMINAL_EFF[name])))
        assert th[name].shape == (net.n, 1)
        with torch.no_grad():
            got = ds.run(th, net, proto, noise_scale=0.0)
        assert torch.equal(got, ref), (
            f"uniform per-node {name!r} changed the output; max |diff| = "
            f"{float((got - ref).abs().max()):.3e}")


def test_per_node_differing_entries_change_the_dynamics():
    """(ii) Differing entries must actually drive the nodes differently.

    "The EEG moved" is weak evidence on its own: the EEG is a leadfield mixture, so a bug that
    applied node 0's value to all N nodes would move it too. Two checks instead.

    1. DECOUPLED (g = 0), where the right answer is exact. Perturbing only node 3's 'a' must
       change node 3's state and leave every other node BIT-IDENTICAL -- with no coupling
       there is no path by which it could legitimately reach them. A value broadcast to the
       wrong axis fails this immediately rather than by a tolerance.
    2. COUPLED (nominal g), the realistic case: the perturbation does spread through the
       network within the window, so the claim is the weaker, still-falsifiable one that the
       EEG changes and node 3 is the largest mover.
    """
    net, proto, theta = _pernode_setup()
    a_vec = np.full(net.n, float(ds.NOMINAL_EFF["a"]))
    a_vec[3] *= 1.3

    th0 = dict(theta, g=torch.tensor(0.0, dtype=torch.float64))
    with torch.no_grad():
        _, (x_u0, _) = ds.run(th0, net, proto, noise_scale=0.0, return_state=True)
        _, (x_p0, _) = ds.run(dict(th0, a=ds.per_node(a_vec)), net, proto,
                              noise_scale=0.0, return_state=True)
    E_u, E_p = x_u0[1][0, :, 0], x_p0[1][0, :, 0]           # E per node, (N,)
    assert float((E_p[3] - E_u[3]).abs()) > 1e-6, "node 3's own state did not respond to its 'a'"
    keep = [i for i in range(net.n) if i != 3]
    assert torch.equal(E_p[keep], E_u[keep]), (
        "with g=0 the perturbation leaked to other nodes: max |dE| = "
        f"{float((E_p[keep] - E_u[keep]).abs().max()):.3e}")

    with torch.no_grad():
        eeg_u, (x_u, _) = ds.run(theta, net, proto, noise_scale=0.0, return_state=True)
        eeg_p, (x_p, _) = ds.run(dict(theta, a=ds.per_node(a_vec)), net, proto,
                                 noise_scale=0.0, return_state=True)
    assert not torch.equal(eeg_p, eeg_u), "a differing per-node 'a' left the EEG untouched"
    assert float((eeg_p - eeg_u).abs().max()) > 1e-6
    dE = (x_p[1] - x_u[1]).abs()[0, :, 0]                   # |dE| per node, (N,)
    assert int(dE.argmax()) == 3, f"node 3 was not the largest mover: |dE| = {dE.tolist()}"


def test_per_node_rejects_ambiguous_and_unsupported_shapes():
    """A length-N 1-D tensor still means PER BATCH ROW, and mu refuses to go per-node.

    B and N can coincide, so shape alone cannot disambiguate; the contract is that only the
    (N, 1) layout means per node. And mu enters as the pairwise delay dist[i,j]/mu, so a
    per-node mu has no well-defined meaning -- it must raise, not silently use row 0.
    """
    import pytest
    net, proto, theta = _pernode_setup()
    with pytest.raises(NotImplementedError):
        ds.run(dict(theta, mu=ds.per_node(np.full(net.n, float(ds.NOMINAL_EFF["mu"])))),
               net, proto, noise_scale=0.0)
    with pytest.raises(ValueError):                   # wrong node count
        ds.run(dict(theta, a=ds.per_node(np.full(net.n + 1, float(ds.NOMINAL_EFF["a"])))),
               net, proto, noise_scale=0.0)

    # B = 1 here, so a 1-D length-1 tensor is the legacy per-batch-row path and must still work
    # and still equal the scalar run.
    with torch.no_grad():
        ref = ds.run(theta, net, proto, noise_scale=0.0)
        row = ds.run(dict(theta, a=torch.tensor([float(ds.NOMINAL_EFF["a"])],
                                                dtype=torch.float64)),
                     net, proto, noise_scale=0.0)
    np.testing.assert_allclose(row.numpy(), ref.numpy(), rtol=1e-9, atol=1e-12)


def test_batched_fit_matches_separate_fits():
    """n_fits>1 must reproduce the same optimisation trajectory as fitting one at a time."""
    from syn_brain.core.fitting import fit
    from syn_brain.core.params import draw_teacher
    anat = load_anatomy(10)
    net = ds.Net.from_anatomy(anat)
    ki_col = site_weights(anat, centre=2)[:, 0][None, :]
    amp = np.array([AMP])
    names = tuple(n for n in ds.PARAM_NAMES if n != "std_in")
    seeds, iters = (0, 3), 3

    def proto(n):
        return ds.Protocol(ki=np.tile(ki_col, (n, 1)), amp=np.tile(amp, n),
                           pulse=PULSE, T=150, warmup_ms=50)

    tgt, z0 = [], []
    for i, sd in enumerate(seeds):
        tr = draw_teacher(10, seed=sd, spread=0.5).effective
        th = {n: torch.tensor(float(tr[n]), dtype=torch.float64) for n in ds.PARAM_NAMES}
        with torch.no_grad():
            tgt.append(ds.run(th, net, proto(1), noise_scale=0.0)[:, 0].numpy())
        z0.append(np.full(len(names), 0.05 * (i + 1)))
    z0 = np.stack(z0)

    sep = np.stack([fit(tgt[i], net, proto(1), names, z0=z0[i], iters=iters,
                        grad_warmup_ms=20)["z"][-1] for i in range(len(seeds))])
    bat = fit(np.concatenate(tgt, 0), net, proto(len(seeds)), names, z0=z0, iters=iters,
              grad_warmup_ms=20, n_fits=len(seeds))["z"][-1]
    np.testing.assert_allclose(sep, bat, atol=1e-10)
