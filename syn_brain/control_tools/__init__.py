"""Control-theory tools for the teacher-student network system-identification study.

Plan and rationale: syn_brain/docs/control_tools_plan.txt.
Runner:            PYTHONPATH=. .venv/bin/python -m syn_brain.scripts.run_control_tools <command>

Modules
  refsim            reference network simulator with explicit implementation choices
                    (self-term hold vs per-sub-step, clip, coupling form incl. centred)
  network_stability network equilibrium, linearisation, delay-independent small-gain
                    certificate, simulation screen, screened teacher draws
  identifiable      per-node loop gains (identifiable coordinates), finite-difference
                    Fisher / CRB, delta-method SEs
  sysid_init        structured linear fit of evoked responses (T(s) of a JR node), ERA poles,
                    loop gains -> c's, candidate screening for restart starts
  input_design      per-condition Fisher, greedy D-optimal protocol selection, observable
                    amplitude titration (replaces the true-k oracle calibration)
  closed_loop       Fisher-rank identifiability of loop parameters for chosen injection
                    points (cortex / sub-cortex observer-controller split)
"""
