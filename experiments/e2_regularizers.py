"""E2: common-neighborhood local pairwise ranking accuracy."""

import numpy as np
import torch

from .metrics import lpra_from_neighbors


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
    np.savez(directory / "lpra_pairs.npz", anchors=anchors, neighbors=selected, truth=truth,
             prediction=prediction, valid=result["valid"], correct=result["correct"],
             per_anchor=result["per_anchor"])
    return dict(lpra=result["value"], lpra_correct=int(result["correct"].sum()),
                lpra_denominator=int(result["valid"].sum()), lpra_anchors=len(anchors), lpra_k=neighbors,
                truth_ties="excluded", prediction_ties="incorrect")
