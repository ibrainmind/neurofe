"""Clean fitting loop (Step 2): full-window backprop through core/diffsim.py.

Differences from neurofe's JansenRit.fit, each switchable for the Step 3 ablation:
  - log-scaled parameters z (theta = nominal * exp(z)), no relu floors
  - fractional delays (mu gets a gradient)
  - warm-up before every forward pass, so each fit starts from a settled state
  - the whole 300 ms after the baseline in one backward pass (no 50 ms truncation)
  - noise-free student fitted to a noise-free teacher (R0-clean), or K-trial averages
    with common random numbers
  - several stimulation conditions in one loss
  - coupling_mode: "laplacian" (neurofe's default, zero mean drive) or
    "non_diffusive" (gives nodes a non-zero mean drive; network_study_plan.txt N0.1)
  - optionally fits MANY teachers in one loop (`n_fits`), which is the same arithmetic but
    ~5.6x more throughput: the Euler loop is dispatch-bound, so widening the batch 8x costs
    only ~1.4x the wall-clock. The fits stay independent -- their losses are summed, and the
    gradient of a sum of independent terms is each term's own gradient.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from . import diffsim as ds


def fit(target: np.ndarray, net: ds.Net, proto: ds.Protocol, names, z0=None, base=None,
        iters: int = 200, lr: float = 0.03, window=(100, 400), integer_delays=False,
        grad_warmup_ms: int | None = 200, noise_scale=0.0, n_trials=1, noise_seed=0,
        coupling_mode: str = "laplacian", log=None, log_every=10, truth_z=None,
        n_fits: int = 1, loss_mode: str = "mse", split: int = 170,
        bounds=None, delay_interp: str = "linear"):
    """Fit log-parameters `names` so the student's EEG matches `target` (S, C, T).

    Parameters not in `names` stay at `base` (default nominal). Loss is the MSE of
    baseline-corrected EEG in `window`, divided by the target's mean square.
    Returns dict with z history, loss history, final theta.

    loss_mode: "mse" is the plain relative MSE over the whole window. "per_window" normalises
    the early and late halves separately (boundary at sample `split`, absolute) and averages
    them, so each contributes equally. This matters because on this protocol the early window
    takes 92.9% of the squared-error budget while the LATE window carries nearly all of the
    loop-gain information (docs/generalization_benchmark.txt section 0) -- plain MSE therefore
    optimises mostly the part that carries least information.

    n_fits > 1 runs that many INDEPENDENT fits in one batched pass. `proto` must then hold
    n_fits blocks of the same S conditions (teacher-major), `target` must be (n_fits*S, C, T),
    and z0 must be (n_fits, len(names)). Each fit gets its own loss normalisation, and the
    summed loss is backpropagated once; because the fits share no parameters, each one's
    gradient is exactly what it would have been alone. Returns per-fit arrays.
    """
    base = dict(base or ds.NOMINAL_EFF)
    idx = [ds.PARAM_NAMES.index(n) for n in names]
    shape = (len(names),) if n_fits == 1 else (n_fits, len(names))
    z_raw = torch.zeros(shape, dtype=torch.float64) if z0 is None else torch.tensor(z0, dtype=torch.float64)
    assert tuple(z_raw.shape) == shape, f"z0 must be {shape}, got {tuple(z_raw.shape)}"
    if bounds is None:
        z_fit = z_raw                             # unconstrained, the historical behaviour
    else:
        # hard box via z = B * tanh(u): the real-data pipeline's FIX 1 (k_scaling attempt 2).
        # bounds is a per-name array of half-widths B in log units (z in [-B, +B]).
        bnd = torch.tensor(np.broadcast_to(np.asarray(bounds, float), shape).copy(),
                           dtype=torch.float64)
        u_fit = torch.arctanh((z_raw / bnd).clamp(-0.99, 0.99)).clone()
        u_fit.requires_grad_(True)
        z_fit = None                              # defined per-iteration below
    if bounds is None:
        z_fit.requires_grad_(True)
    S_per = proto.n_cond // n_fits
    opt = torch.optim.Adam([z_fit if bounds is None else u_fit], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    y = ds.baseline_correct(torch.tensor(target, dtype=torch.float64))[..., window[0]:window[1]]
    cut = split - window[0]                      # window-relative boundary

    def per_fit_ms(t):
        """Mean square per fit (or a scalar when n_fits == 1)."""
        return t.pow(2).mean() if n_fits == 1 else t.reshape(n_fits, -1).pow(2).mean(1)

    # one normalisation per fit, so a loud teacher cannot dominate the summed loss
    if loss_mode == "mse":
        scales = (per_fit_ms(y),)
    elif loss_mode == "per_window":
        assert 0 < cut < y.shape[-1], (
            f"loss_mode='per_window' needs split={split} strictly inside window {window} "
            f"(recorded length {y.shape[-1]})")
        scales = (per_fit_ms(y[..., :cut]), per_fit_ms(y[..., cut:]))
    else:
        raise ValueError(f"loss_mode must be 'mse' or 'per_window', got {loss_mode!r}")
    hist_z, hist_loss = [], []
    t0 = time.time()
    for it in range(iters):
        if bounds is not None:
            z_fit = bnd * torch.tanh(u_fit)
        z = torch.zeros(shape[:-1] + (len(ds.PARAM_NAMES),), dtype=torch.float64)
        z = z.index_copy(-1, torch.tensor(idx), z_fit)
        theta = ds.theta_from_z(z, base=base)
        if n_fits > 1:   # one value per condition row: teacher-major, S_per rows each
            theta = {k: (v.repeat_interleave(S_per) if torch.is_tensor(v) and v.dim() else v)
                     for k, v in theta.items()}
        e = ds.run(theta, net, proto, n_trials=n_trials, noise_seed=noise_seed,
                   noise_scale=noise_scale, integer_delays=integer_delays, grad_warmup_ms=grad_warmup_ms,
                   coupling_mode=coupling_mode, delay_interp=delay_interp)
        e = ds.baseline_correct(e.mean(1))[..., window[0]:window[1]]
        d = e - y
        parts = (d,) if loss_mode == "mse" else (d[..., :cut], d[..., cut:])
        loss = sum(per_fit_ms(p) / sc for p, sc in zip(parts, scales)) / len(parts)
        total = loss if n_fits == 1 else loss.sum()
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        hist_loss.append(loss.detach().numpy().copy() if n_fits > 1 else float(loss.detach()))
        if bounds is not None:            # re-read AFTER the step so the history is post-step,
            z_fit = bnd * torch.tanh(u_fit.detach())   # matching the unbounded path
        hist_z.append(z_fit.detach().numpy().copy())
        if log and (it % log_every == 0 or it == iters - 1):
            if n_fits > 1:
                ls = np.asarray(hist_loss[-1])
                msg = (f"it {it:4d} ({time.time() - t0:.0f}s) loss median {np.median(ls):.3e} "
                       f"best {ls.min():.3e} worst {ls.max():.3e}")
            else:
                msg = f"it {it:4d} loss {float(loss.detach()):.3e} ({time.time() - t0:.0f}s)"
                if truth_z is not None:
                    err = z_fit.detach().numpy() - truth_z
                    msg += "  log-err " + " ".join(f"{n}={v:+.2f}" for n, v in zip(names, err))
            log.info(msg)
    z_final = hist_z[-1]
    theta = ({n: base[n] * np.exp(z_final[..., i]) for i, n in enumerate(names)} if n_fits > 1
             else {n: base[n] * float(np.exp(z_final[i])) for i, n in enumerate(names)})
    return {"z": np.array(hist_z), "loss": np.array(hist_loss), "theta": theta,
            "seconds": time.time() - t0}
