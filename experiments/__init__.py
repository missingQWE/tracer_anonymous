"""Portable E1--E5 experiment code; no datasets, weights or measurements bundled.

Examples, executed from the repository root::

    python -m experiments --experiment E1 --dry-run
    python -m experiments --experiment E3 --tasks superconductor --seeds 1 --out /path/to/new-run
    python -m experiments --experiment E5 --benchmarks 2 3 4 6 --out /path/to/new-run

E1 varies unprojected Gaussian view noise and diagnoses cross-group order preservation.
E2 compares ranking-only, L2, dropout, consistency, InfoNCE and Top-rho,
reporting LPRA, Spearman correlation and gradient stability.
E3 compares Q, Q+F, Q+S, Q+F+S and Q+F+S with pullback on one pool.
E4 compares TRACER with a cross-fitted OOD control and external DEMO priors.
E5 compares Stage I, Full and RaM-ListNet on real SOO-Bench trajectories.
"""
