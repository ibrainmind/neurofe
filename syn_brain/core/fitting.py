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
        n_fits: int = 1):
    """Fit log-parameters `names` so the student's EEG matches `target` (S, C, T).

    Parameters not in `names` stay at `base` (default nominal). Loss is the MSE of
    baseline-corrected EEG in `window`, divided by the target's mean square.
    Returns dict with z history, loss history, final theta.

    n_fits > 1 runs that many INDEPENDENT fits in one batched pass. `proto` must then hold
    n_fits blocks of the same S conditions (teacher-major), `target` must be (n_fits*S, C, T),
    and z0 must be (n_fits, len(names)). Each fit gets its own loss normalisation, and the
    summed loss is backpropagated once; because the fits share no parameters, each one's
    gradient is exactly what it would have been alone. Returns per-fit arrays.
    """
    base = dict(base or ds.NOMINAL_EFF)
    idx = [ds.PARAM_NAMES.index(n) for n in names]
    shape = (len(names),) if n_fits == 1 else (n_fits, len(names))
    z_fit = torch.zeros(shape, dtype=torch.float64) if z0 is None else torch.tensor(z0, dtype=torch.float64)
    assert tuple(z_fit.shape) == shape, f"z0 must be {shape}, got {tuple(z_fit.shape)}"
    z_fit.requires_grad_(True)
    S_per = proto.n_cond // n_fits
    opt = torch.optim.Adam([z_fit], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    y = ds.baseline_correct(torch.tensor(target, dtype=torch.float64))[..., window[0]:window[1]]
    # one normalisation per fit, so a loud teacher cannot dominate the summed loss
    scale = y.pow(2).mean() if n_fits == 1 else \
        y.reshape(n_fits, -1).pow(2).mean(1).reshape(n_fits, 1, 1, 1)
    hist_z, hist_loss = [], []
    t0 = time.time()
    for it in range(iters):
        z = torch.zeros(shape[:-1] + (len(ds.PARAM_NAMES),), dtype=torch.float64)
        z = z.index_copy(-1, torch.tensor(idx), z_fit)
        theta = ds.theta_from_z(z, base=base)
        if n_fits > 1:   # one value per condition row: teacher-major, S_per rows each
            theta = {k: (v.repeat_interleave(S_per) if torch.is_tensor(v) and v.dim() else v)
                     for k, v in theta.items()}
        e = ds.run(theta, net, proto, n_trials=n_trials, noise_seed=noise_seed,
                   noise_scale=noise_scale, integer_delays=integer_delays, grad_warmup_ms=grad_warmup_ms,
                   coupling_mode=coupling_mode)
        e = ds.baseline_correct(e.mean(1))[..., window[0]:window[1]]
        if n_fits == 1:
            loss = (e - y).pow(2).mean() / scale
            total = loss
        else:
            per = (e - y).reshape(n_fits, S_per, *e.shape[1:])
            per_fit = per.pow(2).mean((1, 2, 3), keepdim=True) / scale
            loss = per_fit.reshape(n_fits)
            total = loss.sum()
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        hist_loss.append(loss.detach().numpy().copy() if n_fits > 1 else float(loss.detach()))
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
