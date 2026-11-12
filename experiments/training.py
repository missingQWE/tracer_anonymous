"""Migrated controlled KAN and RaM-ListNet training, using offline labels only."""

from argparse import Namespace
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from filelock import FileLock

from tracer.decision import seed_all
from tracer.storage import atomic_json, atomic_torch, digest, file_hash, load_torch
from tracer.training import TracerKAN, fit_surrogate
from .regularizers import auxiliary, install_dropout


class RaMMLP(nn.Module):
    """The two-hidden-layer ReLU surrogate used by the ListNet control."""

    def __init__(self, input_dim, hidden=(2048, 2048)):
        super().__init__()
        layers = []
        width = input_dim
        for size in hidden:
            layers.extend((nn.Linear(width, size), nn.ReLU()))
            width = size
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def make_model(config, data, method, device):
    seed_all(config["seed"])
    if method == "ram_listnet":
        return RaMMLP(data.x.shape[1]).to(device)
    m = config["model"]
    return TracerKAN(width=[data.x.shape[1], *[[n, 0] for n in m["hidden"]], 1],
                     grid=m["grid"], k=m["k"], seed=config["seed"], device=str(device)).to(device)


def arguments(config, method, extra=None):
    values = dict(config["training"])
    extra = extra or {}
    values["loss"] = "listnet" if method == "ram_listnet" else "rankcosine"
    if method != "top_rho":
        values["contrastive_weight"] = 0.
    if method == "l2":
        values["weight_decay"] = extra["weight_decay"]
    args = Namespace(**values)
    if method in ("consistency", "infonce"):
        args.auxiliary_builder = auxiliary(method, extra["coefficient"],
                                            noise=values["view_noise"])
    return args


def fit(task, method, root, sources, extra=None):
    """Share a model only when data, method, hyperparameters and code match."""
    config, data, device = task.config, task.data, task.device
    extra = extra or {}
    specification = dict(task=task.key, seed=config["seed"], data_hash=task.dataset_hash,
                         training=config["training"], model=config["model"],
                         method=method, regularizer=extra, source_hashes=sources)
    identity = digest(specification)
    directory = Path(root) / "models" / identity
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "training.lock")):
        model = make_model(config, data, method, device)
        checkpoint = directory / "model.pt"
        complete = directory / "complete.json"
        if complete.exists():
            metadata = json.loads(complete.read_text(encoding="utf-8"))
            if metadata["identity"] != identity or metadata["checkpoint_hash"] != file_hash(checkpoint):
                raise ValueError("Completed model does not match its training identity")
            saved = load_torch(checkpoint, device)
            model.load_state_dict(saved["state_dict"])
            return model.eval(), directory, metadata
        atomic_json(directory / "configuration.json", specification)
        t = config["training"]
        generator = torch.Generator().manual_seed(config["seed"] + 2)
        loaders = {split: DataLoader(data.dataset(split), batch_size=t["batch_size"],
                   shuffle=split == "train", generator=generator if split == "train" else None,
                   drop_last=t["drop_last"], num_workers=0) for split in ("train", "valid")}
        args = arguments(config, method, extra)
        resume = directory / "resume.pt"
        if resume.exists():
            state = load_torch(resume, device)
            if state["identity"] != identity:
                raise ValueError("Resume state has a different training identity")
            args.resume_state = state["state"]

        def callback(state):
            atomic_torch(resume, dict(identity=identity, state=state))
            atomic_json(directory / "progress.json", dict(epoch=state["epoch"],
                        optimizer_updates=state["optimizer_updates"], epochs=t["epochs"]))

        args.epoch_callback = callback
        handle = install_dropout(model, extra["dropout"]) if method == "dropout" else None
        try:
            history = fit_surrogate(model, loaders["train"], loaders["valid"], args,
                                    epochs=t["epochs"], device=device)
        finally:
            if handle is not None:
                handle.remove()
        atomic_torch(checkpoint, dict(identity=identity, state_dict=model.state_dict()))
        with (directory / "training.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        metadata = dict(identity=identity, checkpoint_hash=file_hash(checkpoint),
                        epochs=len(history), optimizer_updates=history[-1]["optimizer_updates"],
                        best_valid_loss=min(r["valid_loss"] for r in history))
        atomic_json(complete, metadata)
        return model.eval(), directory, metadata
