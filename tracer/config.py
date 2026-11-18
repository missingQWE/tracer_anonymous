"""Explicit scientific settings; no hidden machine-specific defaults."""

from copy import deepcopy
import json
from pathlib import Path

DEFAULTS = {
    "seed": 1,
    "device": "auto",
    "data": {"kind": "synthetic", "space": "continuous", "path": None,
             "task": "AntMorphology-Exact-v0", "benchmark": 2,
             "soo_root": None, "library": None, "pool_size": 0,
             "low_percentile": 25, "high_percentile": 75,
             "rows": 256, "dimensions": 4, "num_classes": 4,
             "objective": "maximize", "oracle": None,
             "normalization_bounds": None},
    "training": {"epochs": 100, "num_lists": 10000, "list_length": 1000,
                 "batch_size": 128, "micro_batch_lists": 16,
                 "valid_ratio": 0.2, "drop_last": True,
                 "lr": 3e-4, "weight_decay": 1e-5,
                 "contrastive_weight": 0.1, "contrastive_top_frac": 0.2,
                 "contrastive_temperature": 0.1, "view_noise": 0.01},
    "model": {"hidden": [32, 16], "grid": 3, "k": 2},
    "search": {"stage1_steps": 80, "stage2_steps": 80,
               "stage1_lr": 0.001, "stage2_lr": 0.001,
               "contexts": 5, "context_size": 12, "radius": 0.5,
               "initial_count": 128, "refine_count": 8,
               "unconstrained_refinement": False},
    "decision": {"dimensions": "qfs", "pullback": True,
                 "pullback_fraction": 0.35, "reference_size": 4096,
                 "stability_noise": 0.03, "stability_samples": 8,
                 "clip_margin": 0.02},
    "evaluation": {"mode": "final", "checkpoints": [50, 100, 150],
                   "weight_reference_steps": 150},
}


def merge_config(values):
    result = deepcopy(DEFAULTS)
    for key, value in values.items():
        if key not in result:
            raise ValueError(f"Unknown configuration field: {key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a JSON object")
            unknown = set(value) - set(result[key])
            if unknown:
                raise ValueError(f"Unknown {key} fields: {sorted(unknown)}")
            result[key].update(value)
        else:
            result[key] = value
    if result["data"]["space"] == "discrete":
        for key, value in {"stage1_steps": 100, "stage2_steps": 100,
                           "stage1_lr": .1, "stage2_lr": .1}.items():
            if key not in values.get("search", {}):
                result["search"][key] = value
    return validate(result)


def validate(config):
    t, s, d, e = (config[key] for key in ("training", "search", "decision", "evaluation"))
    if config["data"]["kind"] not in {"synthetic", "npz", "designbench", "soo"}:
        raise ValueError("Unsupported data kind")
    if config["data"]["objective"] not in {"maximize", "minimize"}:
        raise ValueError("objective must be maximize or minimize")
    if config["data"]["space"] not in {"continuous", "discrete"}:
        raise ValueError("space must be continuous or discrete")
    for key in ("epochs", "num_lists", "list_length", "batch_size", "micro_batch_lists"):
        if not isinstance(t[key], int) or isinstance(t[key], bool) or t[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if t["lr"] <= 0 or t["weight_decay"] < 0 or t["contrastive_weight"] < 0 or t["view_noise"] < 0:
        raise ValueError("Invalid training learning rate, weight or noise")
    if not 0 < t["contrastive_top_frac"] <= 1 or t["contrastive_temperature"] <= 0:
        raise ValueError("Invalid contrastive group fraction or temperature")
    if not 0 < t["valid_ratio"] < 1:
        raise ValueError("valid_ratio must be in (0, 1)")
    for key in ("stage1_steps", "stage2_steps", "contexts", "refine_count"):
        if not isinstance(s[key], int) or s[key] < 1:
            raise ValueError(f"search.{key} must be a positive integer")
    if s["initial_count"] != 128 or s["refine_count"] != 8:
        raise ValueError("The release fixes 128 initial designs, 8 refinements and 128 deliveries")
    if s["context_size"] < 2 or s["radius"] < 0 or min(s["stage1_lr"], s["stage2_lr"]) <= 0:
        raise ValueError("Invalid search settings")
    if not isinstance(s["unconstrained_refinement"], bool):
        raise ValueError("search.unconstrained_refinement must be a boolean")
    if d["dimensions"] not in {"q", "qf", "qs", "qfs"}:
        raise ValueError("decision.dimensions must be q, qf, qs or qfs")
    if not 0 <= d["pullback_fraction"] <= 1 or d["reference_size"] < 1:
        raise ValueError("Invalid pullback fraction or reference size")
    if d["stability_noise"] < 0 or d["stability_samples"] < 1 or d["clip_margin"] < 0:
        raise ValueError("Invalid stability or clipping settings")
    if e["mode"] not in {"final", "trajectory", "none"}:
        raise ValueError("evaluation.mode must be final, trajectory or none")
    if e["weight_reference_steps"] < 1:
        raise ValueError("weight_reference_steps must be positive")
    return config


def load_config(path):
    return merge_config(json.loads(Path(path).read_text(encoding="utf-8")))
