"""Candidate evidence, selection and the original independent-reference pullback."""

import random

import numpy as np
import torch

from .fuzzy import _safe_minmax_scale, estimate_feasibility, estimate_stability
from .rules import rerank


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evidence(model, candidates, reference, score_fn, settings):
    score = score_fn(model(candidates)).reshape(-1)
    support, distance = estimate_feasibility(candidates, reference, settings["reference_size"])
    stability, deviation = estimate_stability(
        candidates, model, score_fn, settings["stability_noise"], settings["stability_samples"])
    return {"q": _safe_minmax_scale(score), "f": support, "s": stability,
            "score": score, "distance": distance, "deviation": deviation}


@torch.no_grad()
def clip_to_reference(candidates, reference, margin):
    low, high = reference.min(0).values, reference.max(0).values
    span = (high - low).clamp_min(1e-6)
    return candidates.clamp(low - margin * span, high + margin * span)


@torch.no_grad()
def select_and_repair(candidates, signals, reference, settings, seed, full):
    dims = settings["dimensions"] if full else "q"
    choice = rerank(signals, dims, keep=128)
    selected = choice["selected"]
    designs = clip_to_reference(candidates[selected], reference, settings["clip_margin"])
    repair = torch.zeros(128, dtype=torch.bool, device=designs.device)
    if full and settings["pullback"]:
        repair = (signals["f"][selected] < .55) | (signals["s"][selected] < .60)
        if repair.any():
            seed_all(seed + 1001)
            sampled = reference
            if len(sampled) > settings["reference_size"]:
                sampled = reference[torch.randperm(len(reference), device=reference.device)
                                    [:settings["reference_size"]]]
            nearest = sampled[torch.cdist(designs[repair], sampled).argmin(1)]
            designs[repair] = torch.lerp(designs[repair], nearest, settings["pullback_fraction"])
    designs = clip_to_reference(designs, reference, settings["clip_margin"])
    return designs, selected, repair
