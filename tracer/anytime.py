"""Numerical parity with pinned official scripts/result_gather.py.

The official implementation shifts the curve using its full-trajectory best,
prepends the offline best, uses trapezoidal area, and slices [:T]. These details
are retained explicitly; actual-update endpoints are also reported separately.
"""

import numpy as np


def calculate(offline_y, scores, checkpoints=None, weight_reference_steps=150):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or len(scores) < 50 or scores.shape[1] != 128:
        raise ValueError("Expected real per-update oracle scores [updates>=50,128]")
    actual_updates = len(scores)
    if checkpoints is None:
        checkpoints = tuple(t for t in (50, 100, 150) if t <= actual_updates)
    if not np.isfinite(scores).all() or not np.isfinite(offline_y).all():
        raise ValueError("Apply the declared invalid-record penalty before metric evaluation")
    offline_best = float(np.max(offline_y))
    raw_curve = np.r_[offline_best, np.max(scores, axis=1)]
    algorithm_best = max(float(np.max(scores)), offline_best)
    delta = max(algorithm_best - offline_best, 1e-2)
    zero_line = offline_best - delta
    shifted = raw_curve - zero_line
    result = {}
    for checkpoint in checkpoints:
        if not 2 <= checkpoint <= actual_updates:
            raise ValueError("Checkpoint out of range")
        curve = shifted[:checkpoint]
        position = np.arange(checkpoint)
        integrate = getattr(np, 'trapezoid', None) or np.trapz
        area = float(integrate(curve, position))
        offline_area = float(integrate(np.ones_like(curve) * curve[0], position))
        ideal_area = float(integrate(np.ones_like(curve) * np.max(curve), position))
        si, oi = area / ideal_area, area / offline_area
        weight = max(0., 1. - checkpoint / (weight_reference_steps + 1))
        denominator = .5 * si + .5 * oi
        weighted_denominator = weight * si + (1 - weight) * oi
        so = si * oi / denominator if denominator != 0 else None
        sow = si * oi / weighted_denominator if weighted_denominator != 0 else None
        result[checkpoint] = dict(FS=float(raw_curve[checkpoint - 1]), SI=si, OI=oi, SO=so, SOw=sow,
                weight=weight, actual_update_index=checkpoint - 1,
                FS_at_actual_update=float(raw_curve[checkpoint]),
                metric_status="DEFINED" if so is not None and sow is not None else "UNDEFINED_ZERO_AREA",
                zero_line=zero_line, offline_best=offline_best, full_trajectory_best=algorithm_best,
                actual_search_updates=actual_updates, weight_reference_steps=weight_reference_steps)
    return result
