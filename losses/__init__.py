"""Ranking objectives adapted from allRank through Offline-RaM."""

from .base import LossFunction
from .rankcosine import RankCosineLossFunction


def get_loss_fn(loss_type: str, *args, **kwargs) -> LossFunction:
    objectives = {
        "rankcosine": RankCosineLossFunction,
    }
    assert loss_type.lower() in objectives, f"{loss_type} loss not found"
    return objectives[loss_type.lower()](*args, **kwargs)
