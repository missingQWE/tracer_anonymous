"""E1: Gaussian view-noise sweep and oracle-defined Top-rho retention."""

import numpy as np

from .noise import select_anchors, perturb, retention


def diagnose(task, noise, directory, count=128):
    """Use fixed reference rows and directions; never use perturbed scores for selection."""
    if task.benchmark.native_oracle is None or task.config["evaluation"]["mode"] == "none":
        return dict(retention_status="NOT_EVALUATED")
    reference_rows = np.unique(task.data.list_indices[0])
    reference = task.evaluate(task.data.raw_x[reference_rows])
    if reference["invalid"].any():
        raise ValueError("All reference oracle scores must be valid before forming Top-rho anchors")
    anchors, threshold, anchor_scores = select_anchors(
        reference_rows, reference["optimization_score"], task.config["seed"], count=count, rho=.2)
    decoded = perturb(task.data.raw_x, task.data.x, task.data.x_mean, task.data.x_scale,
                      task.data.metadata, anchors, noise, task.config["seed"])
    np.savez(directory / "retention_inputs.npz", reference_rows=reference_rows,
             reference_scores=reference["optimization_score"], anchor_rows=anchors,
             anchor_scores=anchor_scores, threshold=threshold, decoded=decoded)
    measured = task.evaluate(decoded)
    scores = measured["optimization_score"].copy()
    scores[measured["invalid"]] = np.nan
    np.savez(directory / "retention_oracle.npz", scores=scores, invalid=measured["invalid"])
    changed = np.any(decoded != task.data.raw_x[anchors], axis=tuple(range(1, decoded.ndim)))
    return dict(retention_status="EVALUATED", noise=noise, threshold=threshold,
                changed_design_count=int(changed.sum()), **retention(scores, threshold, expected=count))
