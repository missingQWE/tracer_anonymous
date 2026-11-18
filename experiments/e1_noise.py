"""E1: unprojected Gaussian views and cross-group order preservation."""

import numpy as np

from .noise import cross_group_preservation, select_anchors, perturb, retention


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
    perturbed = perturb(task.data.raw_x, task.data.x, task.data.x_mean, task.data.x_scale,
                        task.data.metadata, reference_rows, noise, task.config["seed"])
    response = task.evaluate(perturbed)
    all_scores = response["optimization_score"].copy()
    all_scores[response["invalid"]] = np.nan
    preservation = cross_group_preservation(reference["optimization_score"], all_scores)
    positions = np.searchsorted(reference_rows, anchors)
    decoded, scores = perturbed[positions], all_scores[positions]
    np.savez(directory / "cross_group_order.npz", reference_rows=reference_rows,
             original_scores=reference["optimization_score"], perturbed_designs=perturbed,
             perturbed_scores=all_scores, invalid=response["invalid"])
    np.savez(directory / "retention_inputs.npz", reference_rows=reference_rows,
             reference_scores=reference["optimization_score"], anchor_rows=anchors,
             anchor_scores=anchor_scores, threshold=threshold, decoded=decoded)
    np.savez(directory / "retention_oracle.npz", scores=scores, invalid=response["invalid"][positions])
    changed = np.any(decoded != task.data.raw_x[anchors], axis=tuple(range(1, decoded.ndim)))
    return dict(retention_status="EVALUATED", noise=noise, threshold=threshold,
                changed_design_count=int(changed.sum()), **preservation,
                **retention(scores, threshold, expected=count))
