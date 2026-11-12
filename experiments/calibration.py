"""Offline-only regularizer calibration; coefficients never use candidate oracles."""

from copy import deepcopy
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from losses import get_loss_fn
from tracer.decision import seed_all
from tracer.storage import atomic_json, digest
from tracer.training import fit_surrogate
from .regularizers import auxiliary, install_dropout
from .training import arguments, make_model

DEFAULT_STRENGTHS = {"l2": {"weight_decay": .001}, "dropout": {"dropout": .1},
                     "consistency": {"coefficient": .1}, "infonce": {"coefficient": .1}}


def gradient_scale(task, method):
    config = deepcopy(task.config)
    config["seed"] = 1
    model = make_model(config, task.data, method, task.device)
    if hasattr(model, "disable_symbolic_in_fit"):
        model.disable_symbolic_in_fit(0.)
    seed_all(7001)
    x, y = next(iter(DataLoader(task.data.dataset("train"), batch_size=2)))
    x, y = x.to(task.device), y.to(task.device).reshape(len(x), -1)
    flat = x.reshape(-1, x.shape[-1])
    prediction = model(flat).reshape_as(y)
    features = model.acts[-2]
    ranking = get_loss_fn("rankcosine")(prediction, y)
    regularizer = auxiliary(method, 1.)(model, flat, y, prediction, features)
    parameters = [p for p in model.get_params() if p.requires_grad]

    def norm(loss):
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        return float(torch.sqrt(sum(g.detach().square().sum() for g in gradients if g is not None)))

    ranking_norm, unit_norm = norm(ranking), norm(regularizer)
    if not np.isfinite(unit_norm) or unit_norm <= 0 or not np.isfinite(ranking_norm):
        raise FloatingPointError("Invalid auxiliary gradient in offline calibration")
    return .1 * ranking_norm / unit_norm


def locked_regularizer(task, method, root, sources):
    if task.config["seed"] != 1:
        raise ValueError("Calibrate on seed 1, then share the locked strength across seeds")
    specification = dict(task=task.key, method=method, dataset=task.dataset_hash,
                         config=task.config["training"], model=task.config["model"],
                         pilot_lists=512, pilot_epochs=10, sources=sources)
    identity = digest(specification)
    directory = Path(root) / "calibration" / identity
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "calibration.lock")):
        path = directory / "locked.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["identity"] != identity:
                raise ValueError("Offline calibration identity mismatch")
            return saved["selected"]
        if method == "l2":
            candidates = [dict(weight_decay=v) for v in (1e-4, 1e-3, 1e-2)]
        elif method == "dropout":
            candidates = [dict(dropout=v) for v in (.05, .1, .2)]
        else:
            scale = gradient_scale(task, method)
            candidates = [dict(coefficient=scale*f) for f in (.1, 1., 10.)]
        trials = []
        for candidate in candidates:
            model = make_model(task.config, task.data, method, task.device)
            seed_all(7002)
            loaders = {}
            for split in ("train", "valid"):
                dataset = task.data.dataset(split)
                subset = Subset(dataset, range(min(512, len(dataset))))
                loaders[split] = DataLoader(subset, batch_size=min(128, len(subset)),
                    shuffle=split == "train", drop_last=True,
                    generator=torch.Generator().manual_seed(7003) if split == "train" else None)
            args = arguments(task.config, method, candidate)
            handle = install_dropout(model, candidate["dropout"]) if method == "dropout" else None
            try:
                history = fit_surrogate(model, loaders["train"], loaders["valid"], args,
                                        epochs=10, device=task.device)
            finally:
                if handle is not None:
                    handle.remove()
            trials.append(dict(candidate=candidate,
                               validation_loss=min(r["valid_loss"] for r in history)))
        winner = min(range(len(trials)), key=lambda i: (trials[i]["validation_loss"], i))
        selected = trials[winner]["candidate"]
        atomic_json(path, dict(identity=identity, specification=specification, selected=selected,
                              trials=trials, candidate_oracle_access=False))
        return selected
