"""Does the one-site effective-radius result generalise across stimulation sites?

Site 85 gave a cliff: 100% of peak sensitivity at the stimulated parcel, <1% everywhere else.
A single site proves nothing -- a hub parcel might propagate far better than a peripheral one,
which would make montage design a connectivity problem rather than a coverage problem. This
aggregates scripts/effective_radius.py over sites spanning the SC-degree distribution and asks
whether the cliff is universal and whether its height depends on degree.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.radius_summary
"""
from __future__ import annotations
import glob
import numpy as np
from scipy.stats import spearmanr
from syn_brain.core.paths import get_logger
from syn_brain.core.anatomy import load_anatomy
from syn_brain.scripts.node1v2_study import OUT


def main():
    log = get_logger("radius_summary")
    anat = load_anatomy(100)
    deg = anat.sc.sum(1)
    rows = []
    for f in sorted(glob.glob(str(OUT / "radius_site*.npz"))):
        d = np.load(f)
        s = int(d["site"]); sens = d["sens"]; rel = sens / sens.max()
        off = np.ones(len(rel), bool); off[s] = False
        rows.append(dict(site=s, deg=float(deg[s]),
                         n10=int((rel >= 0.10).sum()), n01=int((rel >= 0.01).sum()),
                         off_med=100 * float(np.median(rel[off])),
                         off_max=100 * float(rel[off].max()),
                         peak_is_site=bool(np.argmax(sens) == s),
                         ratio=float(sens[s] / np.median(sens[off]))))
    rows.sort(key=lambda r: r["deg"])
    log.info("%d sites, N=100, parameter a", len(rows))
    log.info("%-6s %-8s %-7s %-7s %-10s %-10s %-9s %s", "site", "SCdeg", ">=10%", ">=1%",
             "off-med%", "off-max%", "site/off", "peak at site?")
    for r in rows:
        log.info("%-6d %-8.3f %-7d %-7d %-10.2f %-10.2f %-9.0f %s", r["site"], r["deg"],
                 r["n10"], r["n01"], r["off_med"], r["off_max"], r["ratio"],
                 "yes" if r["peak_is_site"] else "NO")
    if len(rows) >= 4:
        dg = np.array([r["deg"] for r in rows])
        for key, lab in (("off_max", "best off-site sensitivity (% of peak)"),
                         ("ratio", "site/off-site contrast"),
                         ("n01", "nodes >=1% of peak")):
            v = np.array([r[key] for r in rows], float)
            log.info("spearman(SC degree, %-38s) = %+.2f", lab, spearmanr(dg, v).statistic)
    n10 = np.array([r["n10"] for r in rows])
    log.info("VERDICT: nodes retaining >=10%% of peak -- min %d, median %.1f, max %d across sites",
             n10.min(), float(np.median(n10)), n10.max())
    log.info("         peak sensitivity is at the stimulated parcel in %d/%d sites",
             sum(r["peak_is_site"] for r in rows), len(rows))


if __name__ == "__main__":
    main()
