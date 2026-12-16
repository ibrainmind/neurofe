"""Differentiable Jansen-Rit network for identifiability analysis and clean fitting.

Same equations as core/simulator.py (and therefore neurofe's JansenRit.forward), with
five deliberate differences that the Phase 2 ablation can switch on and off:

1. Parameters are given as *effective* values (the ones entering the equations),
   learned as log-scaled offsets z: theta = nominal * exp(z). Every parameter then
   moves on the same O(1) scale, whatever its magnitude, and there is no relu floor.
2. Delays can be fractional (linear interpolation between the two neighbouring
   1 ms samples of the delay buffer), so conduction velocity mu gets a gradient.
   `integer_delays=True` reproduces neurofe's int cast exactly.
3. Noise is optional and reproducible: `noise_seed` fixes the random stream, so
   two runs with different parameters see the same noise (common random numbers).
   That makes finite differences and trial-averaged gradients smooth.
4. A leading batch axis holds (condition x trial): each condition can have its own
   stimulation mask `ki` and pulse amplitude.
5. Coupling is one of three forms (syn_brain/docs/network_study_plan.txt, Parts N0/N3.0):
   - "laplacian" (default, what neurofe does):
       g * ( sum_j w_ij * E_j(t - d_ij)  -  d_i * E_i(t) )
     Zero drive at rest, but the self term is a high-gain negative FEEDBACK loop.
   - "non_diffusive":
       g * sum_j w_ij * S(E_j(t - d_ij))
     Neighbours send a bounded firing rate rather than an unbounded potential. But S is
     positive, so each node carries a standing drive g*d_i*S_bar that grows with g and
     with degree: raising g walks the network up its own sigmoid into saturation
     (measured: dynamics die for 6/8 teachers at drawn g), and nodes of different degree
     sit at different operating points.
   - "non_diffusive_centred":
       g * sum_j w_ij * ( S(E_j(t - d_ij)) - S_bar )
     Zero drive at rest like the Laplacian, bounded like non_diffusive, and -- because
     S_bar is a CONSTANT rather than the node's own state -- with no self-feedback loop.

Everything runs in float64 by default: finite-difference Jacobians need it.

Apart from those five, this module is meant to be numerically equivalent to core/simulator.py
(which tests/test_simulator.py pins to neurofe's JansenRit.forward). tests/test_diffsim.py
enforces that equivalence -- it exists because an undocumented sixth deviation (holding the
Laplacian self term dg @ E for the whole 1 ms sample instead of recomputing it each sub-step)
went unnoticed for the whole network study and fabricated a g-dependent ~60 Hz instability
that was mistaken for a property of Laplacian coupling. Add a case to that test before
introducing any further deliberate deviation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .params import FIXED_RAW, Y0, nominal_effective

U_BOUND = 500.0
S2O_COEF = 1e-4
DELAYS_MAX = 500

PARAM_NAMES = ("a", "b", "g", "c1", "c2", "c3", "c4", "std_in", "mu", "k")
NOMINAL_EFF = nominal_effective()


_REST_CACHE: dict = {}


def resting_state(base: dict | None = None) -> tuple[float, float, float]:
    """(P, E, I) of an isolated, undriven node at rest.

    Damped fixed-point iteration on the same clipped equations the simulator integrates;
    agrees with core/stability.quiet_fixed_point() to 6 decimals at nominal (0.001947,
    0.671926, 2.532732). Cached -- the iteration takes ~0.4 s and depends only on the
    parameter set, not on the run.
    """
    base = base or NOMINAL_EFF
    key = tuple(round(float(base[n]), 12) for n in ("a", "b", "c1", "c2", "c3", "c4"))
    if key in _REST_CACHE:
        return _REST_CACHE[key]
    vmax, v0, r = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"]
    A, Bg = FIXED_RAW["A"], FIXED_RAW["B"]

    def S(v):
        return vmax / (1 + np.exp(r * (v0 - v)))

    P = E = I = 0.0
    for _ in range(60000):
        Pn = A / base["a"] * U_BOUND * np.tanh(S(E - I) / U_BOUND)
        En = A / base["a"] * U_BOUND * np.tanh(base["c2"] * S(base["c1"] * P) / U_BOUND)
        In = Bg / base["b"] * U_BOUND * np.tanh(base["c4"] * S(base["c3"] * P) / U_BOUND)
        P, E, I = 0.98 * P + 0.02 * Pn, 0.98 * E + 0.02 * En, 0.98 * I + 0.02 * In
    _REST_CACHE[key] = (float(P), float(E), float(I))
    return _REST_CACHE[key]


def resting_rate(base: dict | None = None) -> float:
    """S(E_rest): the S_bar subtracted by `coupling_mode="non_diffusive_centred"` (0.240834
    at nominal)."""
    vmax, v0, r = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"]
    return float(vmax / (1 + np.exp(r * (v0 - resting_state(base)[1]))))


def _col(v):
    """Broadcast a parameter against the (B, N, 1) state.

    Three layouts, told apart by the NUMBER OF DIMENSIONS, never by the length -- B and N can
    coincide, so a length-L vector is inherently ambiguous and the caller must say which axis
    it means:

      0-dim tensor or python float  -> left alone; one global value, the original behaviour.
      1-D, length B                 -> (B, 1, 1): one value PER BATCH ROW. The batch axis holds
            (condition x trial), so a caller fitting several teachers lays them out
            teacher-major and passes one value per row. Worth doing because the Euler loop is
            dispatch-bound: widening the batch 8x costs only ~1.4x the wall-clock (measured),
            so batching teachers is ~5.6x more throughput.
      2-D, (N, 1)                   -> (1, N, 1): one value PER NODE, shared by every batch row.
            This is what makes a per-node (regional) parameter possible: the JR equations act
            elementwise on the (B, N, 1) state, exactly as neurofe/models/utils.py Par allows
            for an ndarray parameter. Needed for localisation -- a global parameter gives a
            subject-level summary but cannot say WHERE.
      3-D, (B, N, 1) / (1, N, 1)    -> passed through: per node AND per batch row.

    Backward compatibility: the 0-dim and 1-D branches are the original two lines, so existing
    scalar and per-batch-row callers take bit-identical code paths.
    """
    if not torch.is_tensor(v):
        return v
    if v.dim() == 0:
        return v
    if v.dim() == 1:
        return v.reshape(-1, 1, 1)                      # per batch row (unchanged)
    if v.dim() == 2:
        if v.shape[1] != 1:
            raise ValueError("a 2-D parameter must be per-node with shape (N, 1), got "
                             f"{tuple(v.shape)}")
        return v.unsqueeze(0)                           # (N, 1) -> (1, N, 1), per node
    if v.dim() == 3:
        return v
    raise ValueError(f"parameter must have 0-3 dims, got {tuple(v.shape)}")


def _is_per_node(v) -> bool:
    """True if `v` carries a node axis (the (N, 1) or (B, N, 1) layouts of _col)."""
    return torch.is_tensor(v) and v.dim() >= 2


def theta_from_z(z: torch.Tensor, names=PARAM_NAMES, base: dict | None = None) -> dict:
    """theta[name] = base[name] * exp(z[i]); base defaults to the nominal effective values."""
    base = base or NOMINAL_EFF
    return {n: base[n] * torch.exp(z[..., i]) for i, n in enumerate(names)}


def per_node(v, dtype=torch.float64) -> torch.Tensor:
    """Tag a length-N vector as PER NODE, i.e. give it the (N, 1) layout _col() expects.

    Use this rather than passing a bare 1-D tensor: a 1-D tensor means per BATCH ROW, and when
    B == N the two are indistinguishable by shape alone.

        theta["a"] = ds.per_node(a_values)        # (N,) -> (N, 1), one 'a' per node
    """
    t = v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v), dtype=dtype)
    t = t.to(dtype) if t.dtype != dtype else t
    if t.dim() == 1:
        return t.reshape(-1, 1)
    if t.dim() == 2 and t.shape[1] == 1:
        return t
    raise ValueError(f"per_node expects a length-N vector or (N, 1), got {tuple(t.shape)}")


def z_from_theta(theta: dict, names=PARAM_NAMES, base: dict | None = None) -> torch.Tensor:
    base = base or NOMINAL_EFF
    return torch.tensor([np.log(float(theta[n]) / base[n]) for n in names], dtype=torch.float64)


@dataclass
class Net:
    """Anatomy as tensors, ready for the simulator."""
    w_n: torch.Tensor       # (N, N) normalised coupling
    dist: torch.Tensor      # (N, N) mm
    lm_dm: torch.Tensor     # (C, N) de-meaned leadfield
    n: int
    c: int

    @classmethod
    def from_anatomy(cls, anat, w_bb: np.ndarray | None = None, dtype=torch.float64):
        sc = torch.tensor(anat.sc, dtype=dtype)
        w = sc if w_bb is None else torch.exp(torch.tensor(w_bb, dtype=dtype)) * sc
        w_sym = 0.5 * (w + w.T)
        w_n = torch.log1p(w_sym) / torch.linalg.norm(torch.log1p(w_sym))
        lm = torch.tensor(anat.lm, dtype=dtype)
        c = lm.shape[0]
        lm_dm = lm - lm.mean(0, keepdim=True)
        return cls(w_n=w_n, dist=torch.tensor(anat.dist, dtype=dtype), lm_dm=lm_dm,
                   n=anat.n_nodes, c=c)


@dataclass
class Protocol:
    """What the experimenter does: where and how hard to stimulate, and what to record.

    ki    : (S, N) stimulation masks, one row per condition
    amp   : (S,) pulse amplitude per condition
    pulse : (start, stop) sample indices of the pulse in the recorded window
    T     : recorded samples (1 kHz)
    warmup_ms : no-input settling time before the window
    """
    ki: np.ndarray
    amp: np.ndarray
    pulse: tuple = (110, 120)
    T: int = 400
    warmup_ms: int = 1000

    @property
    def n_cond(self) -> int:
        return self.ki.shape[0]


def run(theta: dict, net: Net, proto: Protocol, n_trials: int = 1, noise_seed: int | None = None,
        noise_scale: float = 1.0, integer_delays: bool = False, step_size: float = 1e-4,
        hidden: int = 10, grad_warmup_ms: int | None = None, state0=None, return_state=False,
        coupling_mode: str = "laplacian", rest_base: dict | None = None, clip_stats: bool = False,
        selfterm_hold: bool = False, trace_substep: bool = False, dtype=torch.float64,
        delay_interp: str = "linear", buffer_rate: int = 1):
    """Simulate every condition (x n_trials) and return EEG (S, n_trials, C, T).

    noise_scale = 0 gives a deterministic run (std_in then has no effect).
    grad_warmup_ms: if set, the first (warmup_ms - grad_warmup_ms) of the warm-up run
    without autograd and only the last grad_warmup_ms are differentiated. Starting from
    a settled state, that is enough to carry the parameter dependence of the baseline.
    state0: optional (hx, hE) to start from instead of the fixed small initial state.
    coupling_mode: "laplacian" (neurofe's default, zero mean drive), "non_diffusive"
    (g * sum_j w_ij * S(E_j delayed), a positive, degree-weighted mean drive), or
    "non_diffusive_centred" (g * sum_j w_ij * (S(E_j delayed) - S_bar), zero mean drive at
    rest without the Laplacian's self-feedback term -- see resting_rate()).
    selfterm_hold: ABLATION, default off. Freeze the Laplacian self term -d_i*E_i for the
    whole 1 ms sample instead of recomputing it each 0.1 ms sub-step. This reproduces the bug
    that was present in this module until 2026-11-27 and is kept ONLY so the artefact can be
    demonstrated through the same code path as the fix, rather than by a second implementation
    (writing a parallel copy is how the bug survived unnoticed). See
    docs/node1v2_study_plan.txt section 2, issue A.

    trace_substep: diagnostic. Also return the coupling term and E at EVERY 0.1 ms sub-step of
    the recorded window, so the sample-and-hold artefact can be shown as real data rather than
    a schematic. Returns (eeg, trace) where trace is (n_substeps, B, N) for each of the two.

    rest_base: parameter set whose resting rate defines S_bar for the centred mode. Default
    None = nominal, i.e. S_bar is a CONSTANT, not a function of the fitted theta: the student
    does not get to move the centring point while fitting, and every teacher is centred at the
    same reference. Pass a dict to centre on a specific parameter set instead.
    """
    if coupling_mode not in ("laplacian", "non_diffusive", "non_diffusive_centred",
                             "momi", "momi_centred"):
        raise ValueError("coupling_mode must be 'laplacian', 'non_diffusive', "
                         "'non_diffusive_centred', 'momi' or 'momi_centred', got "
                         f"{coupling_mode!r}")
    if delay_interp not in ("linear", "cubic"):
        raise ValueError(f"delay_interp must be 'linear' or 'cubic', got {delay_interp!r}")
    if delay_interp == "cubic" and integer_delays:
        raise ValueError("delay_interp='cubic' is meaningless with integer_delays=True")
    # buffer_rate: delay-buffer updates per ms. 1 = the legacy 1 ms buffer (neurofe
    # semantics, bit-identical); hidden/buffer_rate sub-steps run per buffer update, so the
    # delayed coupling drive is held for 1/buffer_rate ms instead of a full ms. Added
    # 2026-12-15 to test whether the mu-landscape ripple is buffer temporal quantisation.
    if not (isinstance(buffer_rate, int) and buffer_rate >= 1 and hidden % buffer_rate == 0):
        raise ValueError(f"buffer_rate must be a positive integer dividing hidden={hidden}, "
                         f"got {buffer_rate!r}")
    sub_blk = hidden // buffer_rate
    DMAX = DELAYS_MAX * buffer_rate
    S, R, N, C = proto.n_cond, n_trials, net.n, net.c
    B = S * R
    gen = None
    if noise_scale > 0:
        gen = torch.Generator().manual_seed(0 if noise_seed is None else noise_seed)

    A = torch.tensor(FIXED_RAW["A"], dtype=dtype)
    Bg = torch.tensor(FIXED_RAW["B"], dtype=dtype)
    vmax, v0, r = FIXED_RAW["vmax"], FIXED_RAW["v0"], FIXED_RAW["r"]
    cy0 = FIXED_RAW["cy0"]
    for _n in PARAM_NAMES:                       # catch a mis-shaped per-node vector here,
        _v = theta[_n]                           # not as a silent broadcast 400 steps later
        if _is_per_node(_v):
            _c = _col(_v)
            if _c.shape[-2] != N or _c.shape[-1] != 1 or _c.shape[0] not in (1, B):
                raise ValueError(f"per-node parameter {_n!r} has shape {tuple(_v.shape)}; "
                                 f"expected ({N}, 1) or (1 or {B}, {N}, 1)")
    a, b, g = (_col(theta[n]) for n in ("a", "b", "g"))
    c1, c2, c3, c4 = (_col(theta[n]) for n in ("c1", "c2", "c3", "c4"))
    std_in = _col(theta["std_in"]) * noise_scale
    if _is_per_node(theta["mu"]):
        # mu is not a node property: it enters as the PAIRWISE delay dist[i, j] / mu, so a
        # per-node mu is ambiguous between the sending and the receiving node, and either
        # reading makes the delay index tensor (B, N, N)-per-row, which the gather below
        # cannot broadcast against the (B, N, DELAYS_MAX) history buffer. Refuse loudly
        # rather than silently use row 0.
        raise NotImplementedError(
            "per-node 'mu' is not supported: mu sets the pairwise delay dist[i,j]/mu, not a "
            "node-local rate. Use a scalar or a per-batch-row (1-D) mu.")
    mu, k = _col(theta["mu"]), _col(theta["k"])
    dt = step_size

    w_n = net.w_n
    # Self term -d_i * E_i of the Laplacian. dg is diagonal, so dg @ E is exactly -deg * E
    # elementwise (checked bit-identical) and ~3x cheaper -- which matters because this is
    # recomputed on every sub-step below, as neurofe does.
    # w_n may be (N, N) shared, or (B, N, N) with one network per batch row (each row then
    # needs net.dist batched identically); sum(-1).unsqueeze(-1) gives (..., N, 1) either way
    # and is bit-identical to the former sum(1).view(-1, 1) in the 2-D case.
    deg = w_n.sum(-1).unsqueeze(-1)
    s_bar = resting_rate(rest_base) if coupling_mode == "non_diffusive_centred" else 0.0
    if coupling_mode == "momi_centred":
        _e_rest = resting_state(rest_base)[1]
        _nbr_rest = _e_rest * deg                      # (N,1): neighbour sum at rest
        momi_rest = vmax / (1 + torch.exp(r * (v0 - _nbr_rest)))
    else:
        momi_rest = 0.0
    d = net.dist / mu * buffer_rate          # delay in buffer slots; (B, N, N) if mu per-row
    if integer_delays:
        i0 = d.detach().floor().long()
        frac = None
    else:
        i0 = d.detach().floor().long().clamp(max=DMAX - 2)
        frac = d - i0.to(dtype)                          # carries the gradient wrt mu
    if i0.dim() == 2:                                    # shared mu: expand as before
        i0b = i0.unsqueeze(0).expand(B, N, N)
        i1b = (i0 + 1).unsqueeze(0).expand(B, N, N)
        frac_t = None if frac is None else frac.T
    else:                                                # per-row mu: already batched
        i0b, i1b = i0, i0 + 1
        frac_t = None if frac is None else frac.transpose(1, 2)
    if delay_interp == "cubic":
        # Catmull-Rom over the four neighbouring 1 ms samples. The linear buffer read is
        # C0 but kinked at every integer-ms crossing, so sweeping mu drags the gradient
        # across those kinks and ripples the loss landscape (DECISIONS.md 2026-12-11:
        # 77 interior local minima along mu at 201 grid points, spacing ~1.26 ms of delay).
        # Catmull-Rom is C1 in the fractional coordinate, which removes the kinks while
        # passing through the same samples. At the buffer edges the outer point is clamped
        # to its neighbour, degrading gracefully toward linear there.
        im1b = (i0b - 1).clamp(min=0)
        i2b = (i1b + 1).clamp(max=DMAX - 1)

    ki = torch.tensor(np.repeat(proto.ki, R, axis=0), dtype=dtype).unsqueeze(-1)       # (B, N, 1)
    amp = torch.tensor(np.repeat(proto.amp, R), dtype=dtype).view(B, 1, 1)

    if state0 is None:
        x = torch.zeros((6, B, N, 1), dtype=dtype)       # P, E, I, Pv, Ev, Iv
        hE = torch.zeros((B, N, DMAX), dtype=dtype)
        if coupling_mode == "non_diffusive_centred":
            # Start at the isolated-node rest, which is what the centring reference S_bar is
            # defined against. Starting from zeros instead leaves the delay buffer BELOW the
            # centring point, so the coupling opens negative, pushes E down, lowers S(E)
            # further, and runs away downward at large g -- the resting state then depends on
            # g, which is the very thing centring exists to prevent. The other two modes are
            # unaffected (their coupling is zero when the whole network sits at one value).
            P0, E0, I0 = resting_state(rest_base)
            x[0], x[1], x[2] = P0, E0, I0
            hE = hE + E0
    else:
        x, hE = state0
        x = x.repeat_interleave(R, dim=1) if x.shape[1] == S else x
        hE = hE.repeat_interleave(R, dim=0) if hE.shape[0] == S else hE
    P, E, I, Pv, Ev, Iv = x

    def delayed(hE):
        Ed0 = torch.gather(hE, 2, i0b).transpose(1, 2)
        if frac is None:
            return Ed0
        Ed1 = torch.gather(hE, 2, i1b).transpose(1, 2)
        if delay_interp == "linear":
            return Ed0 + frac_t * (Ed1 - Ed0)           # frac[i, j] -> Ed[b, j, i]
        p0 = torch.gather(hE, 2, im1b).transpose(1, 2)  # Catmull-Rom: C1 wrt frac
        p3 = torch.gather(hE, 2, i2b).transpose(1, 2)
        t = frac_t
        return 0.5 * (2 * Ed0 + (Ed1 - p0) * t + (2 * p0 - 5 * Ed0 + 4 * Ed1 - p3) * t ** 2
                      + (3 * Ed0 - p0 - 3 * Ed1 + p3) * t ** 3)

    stats = [0.0, 0] if clip_stats else None
    tr_c, tr_E, tracing = [], [], False

    def step_block(P, E, I, Pv, Ev, Iv, hE, u_amp):
        Ed = delayed(hE)
        if coupling_mode == "laplacian":
            # Only the DELAYED neighbour sum is held per ms (it is a 1 ms-sampled history
            # buffer); the instantaneous self term is recomputed every sub-step inside the
            # loop, matching neurofe/models/jansen_rit.py and core/simulator.py. Holding it
            # for the whole ms turns a high-gain negative self-loop into a delayed one and
            # fabricates a ~60 Hz divergence that scales with g -- see DECISIONS.md
            # 2026-11-27 audit and scripts/diagnose_selfterm_hold.py.
            held = (w_n * Ed).sum(2, keepdim=True)
            if selfterm_hold:            # ablation: freeze the self term for the whole ms
                held = held - deg * E
        elif coupling_mode in ("momi", "momi_centred"):
            # Momi 2023 eq. 11:  conn_j = S( sum_{k != j} a_jk x_k1(t - m_jk) )
            # The sigmoid is the OUTERMOST operation -- applied to the summed delayed input,
            # NOT per source. That is not the same as `non_diffusive`, because S is nonlinear:
            # S(sum) != sum(S). Whatever g and the neighbours do, conn_j is bounded in [0, vmax],
            # so this coupling cannot run away the way the Laplacian can.
            nbr = (w_n * Ed).sum(2, keepdim=True)
            held = vmax / (1 + torch.exp(r * (v0 - nbr)))
            if coupling_mode == "momi_centred":
                # At rest the neighbour sum is E_rest * degree, not 0, so the bare form adds a
                # standing drive that moves the operating point as g changes (Momi absorb this
                # in their separately fitted mean input p). Subtracting the resting value makes
                # the coupling transmit only departures from rest, as non_diffusive_centred does.
                held = held - momi_rest
        else:   # non_diffusive: neighbours send a firing rate (always >= 0), not a potential
            Ed_rate = vmax / (1 + torch.exp(r * (v0 - Ed)))
            if coupling_mode == "non_diffusive_centred":
                # Subtract the resting rate so the coupling transmits only DEPARTURES from
                # rest: at rest every term is S_bar - S_bar = 0, so (a) raising g no longer
                # walks the network up its own sigmoid into saturation, and (b) the operating
                # point stops depending on node degree. S_bar is a constant, so unlike the
                # Laplacian's -d_i*E_i this adds no self-feedback loop -- that loop is what
                # the 1 ms hold destabilised (DECISIONS.md 2026-11-27).
                Ed_rate = Ed_rate - s_bar
            held = (w_n * Ed_rate).sum(2, keepdim=True)
        for _ in range(sub_blk):
            if gen is not None:
                noise = std_in * torch.randn((B, N, 1), generator=gen, dtype=dtype)
            else:
                noise = 0.0
            coupling = (held - deg * E if (coupling_mode == "laplacian" and not selfterm_hold)
                        else held)
            if tracing:
                tr_c.append(coupling.detach()[..., 0].clone())
                tr_E.append(E.detach()[..., 0].clone())
            P_s = vmax / (1 + torch.exp(r * (v0 - (E - I))))
            E_s = vmax / (1 + torch.exp(r * (v0 - c1 * P)))
            I_s = vmax / (1 + torch.exp(r * (v0 - c3 * P)))
            rE = noise + g * coupling + c2 * E_s
            rP_bd = U_BOUND * torch.tanh(P_s / U_BOUND)
            rE_bd = U_BOUND * torch.tanh(rE / U_BOUND)
            if stats is not None:
                stats[0] = stats[0] + float((1 - torch.tanh(rE / U_BOUND) ** 2).mean())
                stats[1] += 1
            if u_amp is not None:
                rE_bd = rE_bd + k * ki * u_amp
            rI_bd = U_BOUND * torch.tanh(c4 * I_s / U_BOUND)
            P, E, I, Pv, Ev, Iv = (P + dt * Pv, E + dt * Ev, I + dt * Iv,
                                   Pv + dt * (A * a * rP_bd - 2 * a * Pv - a ** 2 * P),
                                   Ev + dt * (A * a * rE_bd - 2 * a * Ev - a ** 2 * E),
                                   Iv + dt * (Bg * b * rI_bd - 2 * b * Iv - b ** 2 * I))
        hE = torch.cat([E, hE[:, :, :-1]], dim=2)
        return P, E, I, Pv, Ev, Iv, hE

    def step_ms(P, E, I, Pv, Ev, Iv, hE, u_amp):
        for _blk in range(buffer_rate):
            P, E, I, Pv, Ev, Iv, hE = step_block(P, E, I, Pv, Ev, Iv, hE, u_amp)
        return P, E, I, Pv, Ev, Iv, hE

    nograd = proto.warmup_ms if grad_warmup_ms is None else proto.warmup_ms - grad_warmup_ms
    if grad_warmup_ms is None:
        nograd = 0
    with torch.no_grad():
        for _ in range(nograd):
            P, E, I, Pv, Ev, Iv, hE = step_ms(P, E, I, Pv, Ev, Iv, hE, None)
    P, E, I, Pv, Ev, Iv, hE = (t.detach() for t in (P, E, I, Pv, Ev, Iv, hE)) if nograd else (P, E, I, Pv, Ev, Iv, hE)
    for _ in range(proto.warmup_ms - nograd):
        P, E, I, Pv, Ev, Iv, hE = step_ms(P, E, I, Pv, Ev, Iv, hE, None)

    out = []
    tracing = trace_substep
    p0, p1 = proto.pulse
    for t in range(proto.T):
        u_amp = amp if p0 <= t < p1 else None
        P, E, I, Pv, Ev, Iv, hE = step_ms(P, E, I, Pv, Ev, Iv, hE, u_amp)
        out.append(S2O_COEF * cy0 * (net.lm_dm @ (E - I))[..., 0] - Y0)     # (B, C)
    eeg = torch.stack(out, dim=-1).view(S, R, C, proto.T)
    if trace_substep:
        return eeg, (torch.stack(tr_c), torch.stack(tr_E))
    if clip_stats:
        return eeg, (stats[0] / max(stats[1], 1))
    if return_state:
        return eeg, (torch.stack([P, E, I, Pv, Ev, Iv]), hE)
    return eeg


def baseline_correct(eeg: torch.Tensor, pre: int = 100) -> torch.Tensor:
    return eeg - eeg[..., :pre].mean(-1, keepdim=True)
