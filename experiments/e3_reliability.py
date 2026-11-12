"""E3: five selection controls on the identical model and 136-candidate pool."""

import numpy as np
import torch

from tracer.storage import atomic_json
from .metrics import pair_transitions

CHOICES = {"Q": ("q", False), "Q_F": ("qf", False), "Q_S": ("qs", False),
           "Q_F_S": ("qfs", False), "Q_F_S_PB": ("qfs", True)}


def diagnose(task, pool, frozen, directory):
    if task.benchmark.native_oracle is None or task.config["evaluation"]["mode"] == "none":
        return {}
    original = task.decode(pool["candidates"].detach().cpu().numpy())
    oracle = task.evaluate(original)
    np.savez(directory / "original_pool_oracle.npz", decoded=original, **oracle)
    decisions = {name: item["decision"] for name, item in frozen.items()}
    transitions = pair_transitions(pool["evidence"], decisions,
                    torch.as_tensor(oracle["optimization_score"], device=task.device))
    atomic_json(directory / "pair_transitions.json", dict(transitions=transitions,
                scope="same original pool; common truth and prediction ties excluded",
                pullback_pair_scope="original coordinates, not repaired coordinates"))
    return transitions
