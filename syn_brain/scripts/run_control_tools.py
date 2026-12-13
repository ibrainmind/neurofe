"""Run the control-theory tools for the teacher-student network study.

Plan, rationale and expected outputs: syn_brain/docs/control_tools_plan.txt.
Every command writes syn_brain/results/control_tools/<command>[_<tag>].json.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools simcheck
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools screen --coupling laplacian --n 8
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools screen --coupling non_diffusive --g-scale 0.1 --n 8
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools invariants --fits 'syn_brain/results/recovery_clean/*N2*.json'
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools crb-free-p
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools design --teachers 0 1 2
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools titrate --teachers 0 1 2 3 4 5 6 7
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools init --teacher 4 --n-candidates 32 --keep 8
    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools closedloop-demo

Wiring into the fits (recover_clean.py):
    --amp-scale X          use the titrated amplitude scale (from `titrate`) instead of --amp-scale-by-k
    --init-json F --init-seed i   start from entry i of an `init` JSON instead of a random start
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import time

import numpy as np
import torch

from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy, pick_sites, site_weights
from syn_brain.core.params import draw_teacher
from syn_brain.core.paths import RESULTS_DIR
from syn_brain.control_tools import (closed_loop, identifiable, input_design, network_stability as nst,
                                     refsim, sysid_init)

OUT = RESULTS_DIR / "control_tools"
ALL_AMPS = (500.0, 1000.0, 2000.0)
FIT_NAMES = tuple(n for n in ds.PARAM_NAMES if n != "std_in")


def _setup(n_nodes=10):
    anat = load_anatomy(n_nodes)
    net = ds.Net.from_anatomy(anat)
    sites = pick_sites(anat, 8, seed=0)
    ki_all = np.stack([site_weights(anat, int(s))[:, 0] for s in sites])
    return anat, net, ki_all


def _teacher(seed, n_nodes=10, spread=0.5, g_scale=1.0):
    th = dict(draw_teacher(n_nodes, seed=seed, spread=spread).effective)
    th["g"] = th["g"] * g_scale
    return {k: float(v) for k, v in th.items()}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def _save(name, obj, tag=""):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}{'_' + tag if tag else ''}.json"
    json.dump(_jsonable(obj), open(path, "w"), indent=1)
    print("wrote", path)


def cmd_simcheck(a):
    """T1: does core/diffsim.py match neurofe's semantics (self term every sub-step)?"""
    _, net, ki_all = _setup(a.n_nodes)
    proto = ds.Protocol(ki=ki_all[:2], amp=np.array([1000.0, 1000.0]), T=300, warmup_ms=1000)
    rows = []
    for t in a.teachers:
        th = _teacher(t, a.n_nodes)
        for cp in ("laplacian", "non_diffusive"):
            th2 = dict(th)
            if cp == "non_diffusive":
                th2["g"] = th["g"] * 0.1
            r = refsim.compare_with_diffsim(th2, net, proto, cp)
            rows.append({"teacher": t, **r})
            print(rows[-1])
    lap = [r for r in rows if r["coupling"] == "laplacian"]
    verdict = "PASS" if all(r["diffsim_semantics"].startswith("substep") for r in lap) else "FAIL"
    _save("simcheck", {"verdict": verdict, "rows": rows,
                       "note": "PASS requires diffsim == reference with the self term updated every sub-step"}, a.tag)


def cmd_screen(a):
    """T2: certificate + simulation screen; rejected teachers re-checked at a 10x finer step."""
    _, net, ki_all = _setup(a.n_nodes)
    out, seed = [], a.seed0
    while sum(o["accept"] for o in out) < a.n and seed < a.seed0 + a.max_tries:
        th = _teacher(seed, a.n_nodes, a.spread, a.g_scale)
        t0 = time.time()
        rep = nst.screen_teacher(th, net, ki_all[0], a.coupling)
        if not rep["accept"] and rep["simulation"]["finite"]:
            fine = nst.simulation_screen(th, net, ki_all[0], a.coupling, dt=1e-5)
            rep["simulation_fine_dt"] = fine
            rep["instability"] = "euler_step" if fine["stable"] else "genuine"
        out.append({"seed": seed, "theta": th, **rep, "seconds": time.time() - t0})
        print(seed, "accept" if rep["accept"] else "reject", "certified" if rep["certified"] else "",
              rep.get("instability", ""), f"sg={rep['certificate']['sg_index']:.2f}",
              f"decay={rep['simulation']['decay_ratio']:.3g}")
        seed += 1
    _save("screen", {"coupling": a.coupling, "g_scale": a.g_scale, "spread": a.spread,
                     "accepted_seeds": [o["seed"] for o in out if o["accept"]], "rows": out},
          a.tag or f"{a.coupling}_g{a.g_scale:g}")


def cmd_invariants(a):
    """T3: report truth and fitted networks in identifiable coordinates."""
    _, net, _ = _setup(a.n_nodes)
    rows = []
    for f in sorted(glob.glob(a.fits)):
        j = json.load(open(f))
        rec = j.get("recovery") or j.get("params") or j
        try:
            truth = {n: float(rec[n]["truth"]) for n in FIT_NAMES}
            fitted = {n: float(rec[n]["fitted"]) for n in FIT_NAMES}
        except Exception:
            print("skip (format)", f)
            continue
        cp = j.get("student_coupling_mode", j.get("coupling_mode", "laplacian"))
        tcp = j.get("teacher_coupling_mode", cp)
        for th in (truth, fitted):
            th["std_in"] = float(ds.NOMINAL_EFF["std_in"])
        it, iff = identifiable.invariants(truth, net, tcp), identifiable.invariants(fitted, net, cp)
        rel = {k: (iff[k] / it[k] - 1) if it[k] not in (0, 0.0) else None for k in it}
        rows.append({"file": f, "truth": it, "fitted": iff, "rel_error": rel})
        print(f.split("/")[-1], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rel.items()})
    _save("invariants", rows, a.tag)


def cmd_crb_free_p(a):
    """T6: single-node CRBs with the tonic drive p known vs free; RICH vs excitatory-only RICH."""
    from syn_brain.core import node
    from syn_brain.scripts.jr_parameters_explainer import STUDY_POINTS, ei_params
    from syn_brain.scripts.single_node_tms import FIT, PROTOCOLS, readout
    gain = float(readout()[0])
    protos = {"SP1000": PROTOCOLS["SP1000"], "RICH": PROTOCOLS["RICH"],
              "RICH_excitatory_only": [c for c in PROTOCOLS["RICH"] if c != "EI1000"]}
    res = {}
    for name, (m, p) in STUDY_POINTS.items():
        th0 = {n: float(v) for n, v in ei_params(m).items() if n in FIT}
        th0["p"] = float(p)
        res[name] = {}
        for pn, conds in protos.items():
            def sim(th, conds=conds):
                stims = [dataclasses.replace(node.STIMS[c], tonic=float(th["p"])) for c in conds]
                with torch.no_grad():
                    y = node.simulate({n: torch.tensor([th[n]], dtype=torch.float64) for n in FIT}, stims, gain=gain)
                return y.numpy().ravel()
            row = {}
            for label, names in (("p_known", list(FIT)), ("p_free", list(FIT) + ["p"])):
                fi = identifiable.fisher(sim, th0, names, sigma=a.sigma)
                se = dict(fi["rel_se"])
                se["c1*c2"] = identifiable.delta_se(th0, names, fi["cov"], lambda t: np.log(t["c1"] * t["c2"]))
                se["c3*c4"] = identifiable.delta_se(th0, names, fi["cov"], lambda t: np.log(t["c3"] * t["c4"]))

                def lam(t, which):
                    lE, lI = sysid_init.node_loop_gains_single(t["a"], t["b"], t["c1"], t["c2"], t["c3"], t["c4"], t["p"])
                    return {"E": lE, "I": lI, "F": 1 - lE + lI}[which]
                for w in ("E", "I", "F"):
                    v = lam(th0, w)
                    se[{"E": "lamE", "I": "lamI", "F": "fold_margin"}[w]] = identifiable.delta_se(
                        th0, names, fi["cov"], lambda t, w=w: lam(t, w)) / max(abs(v), 1e-12)
                row[label] = se
            row["inflation"] = {k: row["p_free"][k] / row["p_known"][k] for k in row["p_known"] if row["p_known"][k] > 0}
            res[name][pn] = row
            print(name, pn, {k: round(v, 2) for k, v in row["inflation"].items()})
    _save("crb_free_p", {"sigma_uV": a.sigma, "gain": gain, "note": "relative SEs (log scale); "
                         "inflation = p free / p known", "results": res}, a.tag)


def cmd_design(a):
    """T5a: greedy D-optimal choice of k conditions from 8 sites x amplitudes, vs the gate design."""
    _, net, ki_all = _setup(a.n_nodes)
    amps = tuple(a.amps)
    cand = ds.Protocol(ki=np.repeat(ki_all, len(amps), axis=0), amp=np.tile(np.array(amps), 8))
    labels = [f"site{s}_amp{int(x)}" for s in range(8) for x in amps]
    gate = [labels.index(f"site{s}_amp{int(x)}") for s in range(4) for x in ALL_AMPS if f"site{s}_amp{int(x)}" in labels]
    rows = []
    for t in a.teachers:
        th = _teacher(t, a.n_nodes, g_scale=a.g_scale)
        Fl = input_design.per_condition_fisher(th, net, cand, FIT_NAMES, a.coupling, sigma=a.sigma)
        sel = input_design.greedy_d_optimal(Fl, a.k)
        Fg = sum(Fl[i] for i in gate) + 1e-9 * np.eye(len(FIT_NAMES))
        rows.append({"teacher": t, "chosen": [labels[i] for i in sel["chosen"]], "logdet_greedy": sel["logdet"][-1],
                     "logdet_gate": float(np.linalg.slogdet(Fg)[1]),
                     "rel_se_greedy": dict(zip(FIT_NAMES, sel["rel_se"])),
                     "rel_se_gate": dict(zip(FIT_NAMES, np.sqrt(np.clip(np.diag(np.linalg.pinv(Fg)), 0, None)).tolist()))})
        print(t, rows[-1]["chosen"], round(rows[-1]["logdet_greedy"] - rows[-1]["logdet_gate"], 2))
    _save("design", {"coupling": a.coupling, "k": a.k, "candidates": labels, "rows": rows}, a.tag)


def cmd_titrate(a):
    """T5b: observable amplitude calibration vs the true-k oracle (--amp-scale-by-k)."""
    _, net, ki_all = _setup(a.n_nodes)
    nominal = {k: float(v) for k, v in ds.NOMINAL_EFF.items()}
    nominal["g"] *= a.g_scale
    target = input_design.evoked_peak_fn(nominal, net, ki_all[0], a.coupling)(a.ref_amp)
    rows = []
    for t in a.teachers:
        th = _teacher(t, a.n_nodes, g_scale=a.g_scale)
        r = input_design.titrate_amplitude(input_design.evoked_peak_fn(th, net, ki_all[0], a.coupling), target)
        scale = r["amp"] / a.ref_amp
        oracle = max(1.0, ds.NOMINAL_EFF["k"] / th["k"])
        rows.append({"teacher": t, "amp_scale_titrated": scale, "amp_scale_clamped": max(1.0, scale),
                     "amp_scale_oracle_k": oracle, **r})
        print(t, f"titrated {scale:.3f} (clamped {max(1.0, scale):.3f})  oracle {oracle:.3f}")
    _save("titrate", {"coupling": a.coupling, "target_peak": target, "ref_amp": a.ref_amp, "rows": rows,
                      "use": "recover_clean.py --amp-scale <amp_scale_clamped>"}, a.tag)


def cmd_init(a):
    """T4: structured-fit (system-ID) centre + forward screening of candidate starts."""
    _, net, ki_all = _setup(a.n_nodes)
    th = _teacher(a.teacher, a.n_nodes, g_scale=a.g_scale)
    amp_scale = a.amp_scale
    train = ds.Protocol(ki=np.repeat(ki_all[:a.sites], len(ALL_AMPS), axis=0),
                        amp=np.tile(np.array(ALL_AMPS) * amp_scale, a.sites))
    tt = {n: torch.tensor(v, dtype=torch.float64) for n, v in th.items()}
    with torch.no_grad():
        target = ds.run(tt, net, train, noise_scale=0.0, coupling_mode=a.coupling)[:, 0].numpy()
    fits = []
    t_ms = np.arange(train.T, dtype=float)
    for s in range(a.sites):
        row = s * len(ALL_AMPS)                                     # lowest amplitude per site
        y = target[row] - target[row][:, :100].mean(-1, keepdims=True)
        ch = int(np.abs(y[:, 110:250]).max(1).argmax())
        f = sysid_init.fit_structured(t_ms, y[ch], 110, 10, float(train.amp[row]), n_starts=a.n_starts)
        fits.append(f)
        print("site", s, {k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()})
    good = [f for f in fits if f["stable"] and f["r2"] > 0.5]
    centre = {k: float(v) for k, v in ds.NOMINAL_EFF.items()}
    centre["g"] *= a.g_scale
    if good:
        med = {k: float(np.median([f[k] for f in good])) for k in ("a", "b", "lamE", "lamI")}
        centre = sysid_init.c_from_loop_gains(med["a"], med["b"], med["lamE"], med["lamI"], centre)
        centre.pop("_match_resid", None)
    starts = sysid_init.screen_starts(target, net, train, FIT_NAMES, centre, a.n_candidates, a.keep,
                                      a.spread, a.seed, a.coupling)
    truth_z = {n: float(np.log(th[n] / ds.NOMINAL_EFF[n])) for n in FIT_NAMES}
    for st in starts:
        st["dist_to_truth"] = float(np.sqrt(np.mean([(st["z"][n] - truth_z[n]) ** 2 for n in FIT_NAMES])))
    nominal_dist = float(np.sqrt(np.mean([truth_z[n] ** 2 for n in FIT_NAMES])))
    print("start distances to truth (log rms):", [round(s["dist_to_truth"], 3) for s in starts],
          "nominal:", round(nominal_dist, 3))
    _save("init", {"teacher": a.teacher, "coupling": a.coupling, "amp_scale": amp_scale, "sites": a.sites,
                   "structured_fits": fits, "centre": centre, "starts": starts,
                   "nominal_dist_to_truth": nominal_dist,
                   "use": "recover_clean.py --init-json <this file> --init-seed <i>"},
          a.tag or f"t{a.teacher}_{a.coupling}")


def cmd_closedloop_demo(a):
    """T7: injection points needed to separate cortex <-> sub-cortex loop gains."""
    d = closed_loop.cortex_subcortex_demo()
    for k, v in d.items():
        print(k, "rank", v["rank"], "of", len(v["names"]), "null", v["null_directions"])
    _save("closedloop_demo", d, a.tag)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--n-nodes", type=int, default=10)
        p.add_argument("--tag", default="")
        p.add_argument("--threads", type=int, default=1)
        return p

    p = common(sub.add_parser("simcheck")); p.add_argument("--teachers", type=int, nargs="+", default=list(range(8)))
    p = common(sub.add_parser("screen"))
    p.add_argument("--coupling", default="laplacian", choices=refsim.COUPLINGS)
    p.add_argument("--n", type=int, default=8); p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--spread", type=float, default=0.5); p.add_argument("--g-scale", type=float, default=1.0)
    p.add_argument("--max-tries", type=int, default=40)
    p = common(sub.add_parser("invariants")); p.add_argument("--fits", required=True)
    p = common(sub.add_parser("crb-free-p")); p.add_argument("--sigma", type=float, default=0.42)
    p = common(sub.add_parser("design"))
    p.add_argument("--teachers", type=int, nargs="+", default=[0, 1, 2]); p.add_argument("--k", type=int, default=12)
    p.add_argument("--amps", type=float, nargs="+", default=[250.0, 500.0, 1000.0, 2000.0, 4000.0])
    p.add_argument("--coupling", default="laplacian", choices=["laplacian", "non_diffusive"])
    p.add_argument("--g-scale", type=float, default=1.0); p.add_argument("--sigma", type=float, default=0.42)
    p = common(sub.add_parser("titrate"))
    p.add_argument("--teachers", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--coupling", default="laplacian", choices=["laplacian", "non_diffusive"])
    p.add_argument("--g-scale", type=float, default=1.0); p.add_argument("--ref-amp", type=float, default=1000.0)
    p = common(sub.add_parser("init"))
    p.add_argument("--teacher", type=int, required=True); p.add_argument("--sites", type=int, default=4)
    p.add_argument("--coupling", default="laplacian", choices=["laplacian", "non_diffusive"])
    p.add_argument("--g-scale", type=float, default=1.0); p.add_argument("--amp-scale", type=float, default=1.0)
    p.add_argument("--n-starts", type=int, default=16); p.add_argument("--n-candidates", type=int, default=32)
    p.add_argument("--keep", type=int, default=8); p.add_argument("--spread", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p = common(sub.add_parser("closedloop-demo"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    {"simcheck": cmd_simcheck, "screen": cmd_screen, "invariants": cmd_invariants, "crb-free-p": cmd_crb_free_p,
     "design": cmd_design, "titrate": cmd_titrate, "init": cmd_init,
     "closedloop-demo": cmd_closedloop_demo}[a.cmd](a)


if __name__ == "__main__":
    main()
