"""E4: grouped cross-fitted OOD scores and optional external DEMO controls."""

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold

from tracer.decision import clip_to_reference, seed_all
from tracer.fuzzy import _safe_minmax_scale
from tracer.storage import atomic_json, atomic_torch
from .common import cpu


def ood_choice(task, pool, directory, epochs=100):
    seed = task.config["seed"]
    seed_all(seed+4000)
    candidates = pool["candidates"].detach().cpu().numpy()
    offline = task.data.x
    x = np.concatenate([offline, candidates]).astype(np.float32)
    origin = np.r_[np.ones(len(offline)), np.zeros(len(candidates))].astype(np.float32)
    _, groups = np.unique(x, axis=0, return_inverse=True)
    probability = np.empty(len(x), dtype=np.float32)
    folds = []
    for fold, (train, test) in enumerate(GroupKFold(3).split(x, origin, groups)):
        if np.intersect1d(groups[train], groups[test]).size:
            raise AssertionError("Identical designs must remain in the same fold")
        seed_all(seed+4100+fold)
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 64),
                              nn.ReLU(), nn.Linear(64, 1)).to(task.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
        inputs = torch.as_tensor(x[train], device=task.device)
        labels = torch.as_tensor(origin[train], device=task.device)
        if min(int((labels>.5).sum()), int((labels<=.5).sum())) == 0:
            raise ValueError("Every OOD training fold must contain both data origins")
        weights = torch.where(labels>.5, .5/(labels>.5).sum(), .5/(labels<=.5).sum())
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = (nn.functional.binary_cross_entropy_with_logits(model(inputs).reshape(-1),
                        labels, reduction="none")*weights).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite OOD cross-fit loss")
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            probability[test] = torch.sigmoid(model(torch.as_tensor(x[test], device=task.device))).reshape(-1).cpu().numpy()
        atomic_torch(directory / ("ood_fold%d.pt" % fold), dict(state_dict=model.state_dict(),
                     train_rows=train, test_rows=test))
        folds.append(dict(train_rows=len(train), test_rows=len(test), overlap_groups=0))
    support = torch.as_tensor(probability[len(offline):], device=task.device)
    final = .5*pool["evidence"]["q"]+.5*_safe_minmax_scale(support)
    order = torch.argsort(final, descending=True)
    designs = clip_to_reference(pool["candidates"][order[:128]],
                torch.as_tensor(offline, device=task.device), task.config["decision"]["clip_margin"])
    frozen = dict(normalized=designs, selected=order[:128],
                  pullback=torch.zeros(128, dtype=torch.bool, device=task.device))
    atomic_torch(directory / "recommendations.pt", dict(choices=cpu({"OOD": frozen}), frozen_before_oracle=True))
    np.savez(directory / "ood_crossfit.npz", groups=groups, origin=origin, offline_probability=probability)
    atomic_json(directory / "ood_protocol.json", dict(epochs=epochs, folds=folds,
                labels="offline versus searched origin; no candidate oracle labels",
                fusion="0.5 Q + 0.5 pool-normalized out-of-fold offline probability", pullback=False))
    return {"OOD": frozen}
