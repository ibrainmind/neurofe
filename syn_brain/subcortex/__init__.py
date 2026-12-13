"""Re-development of the observer-controller (LCF / CRRP) cortico-subcortical models.

ocf.py    model library: SC-derived drift, inverse-Lyapunov A*, LQR / Kalman gains, the
          closed-loop operator as written in LCF, the textbook observer-based loop (2n states),
          CRRP's factorised plant, FC from covariance, finite-sample FC.
study.py  experiments E1-E6 for reports/subcortex_observer_study.pdf.
"""
