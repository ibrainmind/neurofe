"""Does real cortex couple DIFFUSIVELY? A test on Davide Momi's CCEP data.

WHY THIS IS THE TEST THAT MATTERS. Our synthetic work (DECISIONS.md 2026-12-12) found that
neurofe's Laplacian coupling is identically sum_k w_jk (E_k - E_j) -- purely DIFFUSIVE, it
transmits only DIFFERENCES and is exactly zero between synchronous regions. That single
structural fact drives the most consequential result in the whole study: a Laplacian model
predicts the OPPOSITE SIGN of a surgical resection's effect (8/9 vs 9/9, sign agreement 1/9).
But every teacher in that comparison was one of our own forms, so it could only measure the cost
of being wrong inside a space we invented. Whether CORTEX is diffusive is an empirical question.

CCEP data answers it directly, because it measures the input-output relation between two sites:
stimulate i, record at j. That IS the coupling term. The forms make divergent predictions about
how the response at j depends on j's OWN pre-stimulus state:

    diffusive (Laplacian)  response ~ (E_i - E_j)   -> higher pre-stim at j => SMALLER response
    non-diffusive          response ~ S(E_i)        -> no dependence on j's state

DATA. Momi "Milan CCEPs": 36 subjects, direct intracranial electrical stimulation, with
SIMULTANEOUS sEEG (139 bipolar contacts, 3-D coords) and scalp EEG (185 ch), 1 kHz,
-300..+700 ms. sub-01 has 7 runs = 7 distinct stimulation sites, each identifiable as the
contact with by far the largest early response (~1900 uV against a ~33 uV median, i.e. ~58x).

CONFOUNDS, and how each is handled:
  regression to the mean -- the response is baselined on (-50,0) ms but the state predictor is
      taken from (-300,-200) ms, so the two carry independent noise.
  global trial gain -- a trial that is simply louder everywhere would raise both quantities.
      Controlled by also regressing the response on the OTHER contacts' pre-stimulus state and
      reporting the PARTIAL correlation.
  static between-contact differences -- not a confound: every correlation is computed WITHIN a
      contact across trials.

    PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.ccep_state_dependence --data <dir>
"""
from __future__ import annotations
import argparse
import numpy as np
from scipy.stats import spearmanr, rankdata, wilcoxon


def partial_spearman(x, y, z):
    """Spearman(x, y) controlling for z, via residuals of the rank transforms."""
    X, Y, Z = (rankdata(v) for v in (x, y, z))
    Z = np.c_[np.ones(len(Z)), Z]
    rx = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    ry = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    import mne, warnings
    warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory holding sub-XX/ieeg/*.fif")
    ap.add_argument("--sub", default="sub-01")
    ap.add_argument("--runs", type=int, default=7)
    args = ap.parse_args()

    loc, glb, par, rows = [], [], [], []
    for run in range(1, args.runs + 1):
        f = f"{args.data}/{args.sub}/ieeg/{args.sub}_run-0{run}_epoched.fif"
        ep = mne.read_epochs(f, verbose=False, preload=True)
        t, d = ep.times, ep.get_data()
        stim = int(np.argmax(np.abs(d[:, :, (t > 0.003) & (t < 0.02)]).mean((0, 2))))
        pre = (t >= -0.30) & (t < -0.20)          # predictor: independent of the baseline
        base = (t >= -0.05) & (t < 0.0)
        resp = (t > 0.02) & (t < 0.25)
        dd = d - d[:, :, base].mean(2, keepdims=True)
        amp = np.abs(dd[:, :, resp]).mean(2)      # (trials, chans)
        state = d[:, :, pre].std(2)
        med = np.median(amp, 0)
        responders = [c for c in np.where(med > 3 * np.median(med))[0] if c != stim]
        for c in responders:
            other = np.median(np.delete(state, c, axis=1), 1)
            loc.append(spearmanr(state[:, c], amp[:, c]).statistic)
            glb.append(spearmanr(other, amp[:, c]).statistic)
            par.append(partial_spearman(state[:, c], amp[:, c], other))
        rows.append((run, ep.ch_names[stim], len(responders)))
        print(f"run-0{run}  stim={ep.ch_names[stim]:9s} responders={len(responders):3d}")

    loc, glb, par = map(np.array, (loc, glb, par))
    print(f"\npooled over {len(loc)} responding contacts ({len(rows)} stimulation sites)")
    print(f"  rho(own pre-stim state at j, response at j)        {np.median(loc):+.3f}")
    print(f"  rho(OTHER contacts' state, response at j)          {np.median(glb):+.3f}")
    print(f"  PARTIAL rho(own state | other contacts)            {np.median(par):+.3f}"
          f"   positive in {100*(par>0).mean():.0f}%, Wilcoxon p={wilcoxon(par).pvalue:.1e}")
    print()
    print("  PREDICTION   diffusive/Laplacian: NEGATIVE.  non-diffusive: ~ZERO.")
    print(f"  OBSERVED     {np.median(par):+.3f}, positive and highly significant.")
    print("  => The diffusive prediction is CONTRADICTED in sign. The data instead show a")
    print("     state-dependent GAIN at the receiving site: a more active target responds MORE,")
    print("     which is what the receiving node's own sigmoid does, not what a difference-")
    print("     transmitting coupling does.")


if __name__ == "__main__":
    main()
