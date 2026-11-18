"""E2: common-neighborhood local pairwise ranking accuracy."""

import numpy as np
import torch

from .metrics import gradient_stability, lpra_from_neighbors, spearman_from_neighbors


def diagnose(task, model, directory, anchor_count=256, neighbors=16):
    data = task.data
    labels = task.oriented_offline
    top = np.argsort(labels)[-max(1, len(labels)//5):]
    anchors = np.random.RandomState(task.config["seed"]+3000).choice(top, min(anchor_count, len(top)), replace=False)
    if len(labels) <= neighbors:
        raise ValueError("LPRA needs more visible rows than the requested neighbor count")
    selected = []
    for anchor in anchors:
        if data.metadata["space"] == "discrete":
            distance = np.mean(data.raw_x != data.raw_x[anchor], axis=tuple(range(1, data.raw_x.ndim)))
        else:
            distance = np.sum((data.x-data.x[anchor])**2, axis=1)
        distance[anchor] = np.inf
        selected.append(np.argsort(distance, kind="stable")[:neighbors])
    selected = np.asarray(selected)
    with torch.no_grad():
        flat = data.x[selected].reshape(-1, data.x.shape[1])
        prediction = torch.cat([model(torch.as_tensor(flat[start:start+4096], device=task.device)).reshape(-1)
                                for start in range(0, len(flat), 4096)])
    prediction = prediction.cpu().numpy().reshape(len(anchors), neighbors)
    truth = labels[selected]
    result = lpra_from_neighbors(truth, prediction)
    spearman = spearman_from_neighbors(truth, prediction)
    np.savez(directory / "lpra_pairs.npz", anchors=anchors, neighbors=selected, truth=truth,
             prediction=prediction, valid=result["valid"], correct=result["correct"],
             per_anchor=result["per_anchor"], spearman_per_anchor=spearman["per_anchor"])
    stability, arrays = {}, {}
    samples = max(2, task.config["decision"]["stability_samples"])
    noise = np.random.RandomState(task.config["seed"] + 3001).standard_normal(
        (len(anchors), samples, data.x.shape[1])).astype(np.float32)
    for scale in (.01, .03, .05):
        perturbed = data.x[anchors, None, :] + scale * noise
        with torch.enable_grad():
            inputs = torch.as_tensor(perturbed, device=task.device).requires_grad_()
            outputs = model(inputs.reshape(-1, data.x.shape[1]))
            gradients, = torch.autograd.grad(outputs.sum(), inputs)
        measured = gradient_stability(gradients.detach())
        name = '%g' % scale
        stability[name] = {key: measured[key] for key in ("Sdir", "Smag")}
        arrays['directional_' + name] = measured["directional"].cpu().numpy()
        arrays['magnitude_' + name] = measured["magnitude"].cpu().numpy()
    np.savez(directory / "gradient_stability.npz", anchors=anchors, **arrays)
    return dict(lpra=result["value"], lpra_correct=int(result["correct"].sum()),
                lpra_denominator=int(result["valid"].sum()), lpra_anchors=len(anchors), lpra_k=neighbors,
                spearman=spearman["value"], gradient_stability=stability,
                truth_ties="not_reversals", prediction_ties="not_reversals")
