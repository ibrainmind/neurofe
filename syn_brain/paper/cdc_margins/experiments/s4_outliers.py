"""S4 diagnostic: are the m_F outliers optimiser failures (local minima) or genuine posterior features?

For the teachers with |z(m_F)| > 1.645 (plus 2 covered controls), run the same LM polish against the same
noisy RK4 target but started at the TRUE parameters, and compare chi2 and m_F with the MAP from restarts.
    PYTHONPATH=. .venv/bin/python -m syn_brain.paper.cdc_margins.experiments.s4_outliers
-> results/s4_outliers.json
"""
import json
import numpy as np
from syn_brain.paper.cdc_margins.experiments import s4_precision as s4

R = json.load(open(s4.RES / "s4_posterior.json"))["rows"]
tj = json.load(open(s4.RES / "s4_teachers.json"))
d = np.load(s4.PARTS / "teachers.npz")
miss = [r["teacher"] for r in R if not r["map"]["m_F"]["covered"]]
ctrl = [r["teacher"] for r in R if r["map"]["m_F"]["covered"]][:2]
ids = miss + ctrl
gain = s4._gain()
st = s4.stims_for("RICH", s4.P_POINT)
truth_rows = d["teachers"][ids]
rows, chi2, _ = s4.lm_polish(truth_rows.copy(), d["target"][ids], gain, st)
v = s4.settled_v(rows, s4.P_POINT)
lap = s4.laplace_intervals(rows, gain, st, v)
# chi2 at the truth itself (student = Euler 0.1 ms evaluated at the teacher's parameters)
y_true = s4.run_student(truth_rows, st, gain).reshape(len(ids), -1)
chi2_truth = ((y_true - d["target"][ids].reshape(len(ids), -1)) ** 2).sum(-1) / s4.SIGMA ** 2
# discretisation bias alone: clean RK4 teacher vs Euler student at the same parameters
bias_rms = np.sqrt(((y_true - d["y_clean"][ids].reshape(len(ids), -1)) ** 2).mean(-1))
out = []
n = d["target"][0].size
for j, t in enumerate(ids):
    r = R[t]
    out.append(dict(teacher=t, role="missed" if t in miss else "control", mF_true=r["truth"]["m_F"],
                    mF_map_restarts=r["map"]["m_F"]["est"], chi2N_map_restarts=r["chi2_per_n"],
                    mF_from_truth_start=lap[j]["est"]["m_F"], se_from_truth_start=lap[j]["se"]["m_F"],
                    chi2N_from_truth_start=float(chi2[j] / n), chi2N_at_truth=float(chi2_truth[j] / n),
                    euler_vs_rk4_rms_uV=float(bias_rms[j])))
    print(out[-1], flush=True)
json.dump(dict(rows=out, meta=s4.meta()), open(s4.RES / "s4_outliers.json", "w"), indent=1)

# Part 2: discretisation bias alone. LM from the truth against the CLEAN RK4 teacher (no noise): the m_F shift
# is what the Euler 0.1 ms student's dt bias does to the estimate with infinite SNR.
rows_c, chi2_c, _ = s4.lm_polish(truth_rows.copy(), d["y_clean"][ids], gain, st)
v_c = s4.settled_v(rows_c, s4.P_POINT)
lap_c = s4.laplace_intervals(rows_c, gain, st, v_c)
for j, t in enumerate(ids):
    out[j]["mF_noise_free_fit"] = lap_c[j]["est"]["m_F"]
    out[j]["dt_bias_mF_in_SE"] = (lap_c[j]["est"]["m_F"] - out[j]["mF_true"]) / out[j]["se_from_truth_start"]
    print(t, out[j]["role"], "dt-bias m_F:", round(lap_c[j]["est"]["m_F"] - out[j]["mF_true"], 4),
          "=", round(out[j]["dt_bias_mF_in_SE"], 2), "SE", flush=True)
json.dump(dict(rows=out, meta=s4.meta()), open(s4.RES / "s4_outliers.json", "w"), indent=1)
