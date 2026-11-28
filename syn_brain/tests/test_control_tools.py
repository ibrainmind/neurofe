"""Checks for syn_brain/control_tools.

test_diffsim_matches_neurofe_selfterm is the REGRESSION TEST for the 2026-11-27 audit: it fails
while core/diffsim.py holds the Laplacian self term per 1 ms, and passes once dg @ E is
recomputed every sub-step (neurofe's semantics).
"""

import numpy as np

from syn_brain.core import diffsim as ds
from syn_brain.core.anatomy import load_anatomy, pick_sites, site_weights
from syn_brain.core.params import draw_teacher
from syn_brain.control_tools import closed_loop, refsim, sysid_init


def _setup():
    anat = load_anatomy(10)
    net = ds.Net.from_anatomy(anat)
    sites = pick_sites(anat, 8, seed=0)
    ki = np.stack([site_weights(anat, int(s))[:, 0] for s in sites[:2]])
    proto = ds.Protocol(ki=ki, amp=np.array([1000.0, 1000.0]), T=150, warmup_ms=200)
    return net, proto


def test_reference_matches_diffsim_non_diffusive():
    net, proto = _setup()
    th = dict(draw_teacher(10, seed=4, spread=0.5).effective)
    th["g"] = th["g"] * 0.1
    r = refsim.compare_with_diffsim(th, net, proto, "non_diffusive")
    assert r["maxdiff_substep"] < 1e-9 * max(r["eeg_max_abs"], 1.0)


def test_diffsim_matches_neurofe_selfterm():
    net, proto = _setup()
    th = draw_teacher(10, seed=4, spread=0.5).effective
    r = refsim.compare_with_diffsim(th, net, proto, "laplacian")
    assert r["diffsim_semantics"].startswith("substep"), (
        "core/diffsim.py still holds the Laplacian self term per ms; recompute dg @ E inside the "
        f"sub-step loop (see reports/DECISIONS.md 2026-11-27). {r}")


def test_closed_loop_demo_ranks():
    d = closed_loop.cortex_subcortex_demo()
    assert d["tms_only"]["rank"] == 4
    assert d["tms_plus_dbs"]["rank"] == 5


def test_structured_fit_recovers_synthetic_node():
    t = np.arange(400.0)
    y = sysid_init.pulse_response(t, 2e-4, 100.0, 50.0, 0.5, 0.8, 110, 10, 1000.0)
    f = sysid_init.fit_structured(t, y, 110, 10, 1000.0, n_starts=12, seed=1)
    assert abs(f["a"] / 100 - 1) < 1e-3 and abs(f["b"] / 50 - 1) < 1e-3
    assert abs(f["lamE"] - 0.5) < 1e-3 and abs(f["lamI"] - 0.8) < 1e-3
