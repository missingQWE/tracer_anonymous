"""E5: frozen SOO-Bench trajectories and the five official anytime metrics."""

import numpy as np
import torch

from tracer.anytime import calculate
from tracer.decision import evidence, seed_all
from tracer.storage import atomic_torch, load_torch
from .common import cpu, freeze_choices, score_function
from .soo_trajectory import search


def freeze(task, model, method, directory, ram_steps=150):
    reference = torch.as_tensor(task.data.x, device=task.device)
    score = score_function(model, reference)
    initial_rows = np.argsort(task.data.y.reshape(-1))[-128:]
    s = task.config["search"]
    updates = ram_steps if method == "ram_listnet" else s["stage1_steps"]+s["stage2_steps"]
    seed_all(task.config["seed"]+1000)
    frames, phases = search(model, reference[initial_rows].clone(), reference, score, method,
                    steps=updates, context_steps=s["stage1_steps"], lr=s["stage1_lr"],
                    contexts=s["contexts"], context_size=s["context_size"], radius=s["radius"],
                    refine=8, refine_lr=s["stage2_lr"])
    labels = ("RaM_ListNet",) if method == "ram_listnet" else ("TRACER_StageI", "TRACER_Full")
    records = {label: [] for label in labels}
    selections = {label: [] for label in labels}
    repairs = {label: [] for label in labels}
    for frame in frames:
        candidates = frame.to(task.device)
        if method == "ram_listnet":
            records["RaM_ListNet"].append(frame)
            selections["RaM_ListNet"].append(torch.arange(128))
            repairs["RaM_ListNet"].append(torch.zeros(128, dtype=torch.bool))
            continue
        seed_all(task.config["seed"]+1000)
        signals = evidence(model, candidates, reference, score, task.config["decision"])
        # No oracle is called by this function, including during evidence construction.
        frozen = freeze_choices(task, dict(candidates=candidates, evidence=signals),
                    {"TRACER_StageI": ("q", False), "TRACER_Full": ("qfs", True)}, directory)
        for label, item in frozen.items():
            records[label].append(item["normalized"].cpu())
            selections[label].append(item["selected"].cpu())
            repairs[label].append(item["pullback"].cpu())
    trace = dict(frames=frames, phases=phases, initial_rows=initial_rows,
                 recommendations={k: torch.stack(v) for k, v in records.items()},
                 selected_indices={k: torch.stack(v) for k, v in selections.items()},
                 pullback_masks={k: torch.stack(v) for k, v in repairs.items()},
                 frozen_before_oracle=True)
    atomic_torch(directory / "trajectory.pt", cpu(trace))


def evaluate(task, directory):
    trace = load_torch(directory / "trajectory.pt")
    if not trace["frozen_before_oracle"]:
        raise ValueError("Freeze the entire trajectory before oracle evaluation")
    rows = []
    for label, trajectory in trace["recommendations"].items():
        if task.benchmark.native_oracle is None or task.config["evaluation"]["mode"] == "none":
            rows.append(dict(method=label, status="NOT_EVALUATED", actual_updates=len(trajectory)))
            continue
        responses, decoded = [], []
        for frame in trajectory:
            raw = frame.numpy()
            bad = ~np.isfinite(raw).all(1)
            raw[bad] = task.data.x[int(task.oriented_offline.argmin())]
            designs = task.decode(raw)
            response = task.evaluate(designs)
            response["invalid"] |= bad
            response["optimization_score"][bad] = task.oriented_offline.min()
            responses.append(response)
            decoded.append(designs)
        arrays = {k: np.asarray([r[k] for r in responses]) for k in responses[0]}
        np.savez(directory / (label+".oracle.npz"), decoded=np.asarray(decoded), **arrays)
        scores = arrays["optimization_score"]
        checkpoints = [t for t in task.config["evaluation"]["checkpoints"] if 2<=t<=len(scores)]
        metrics = calculate(task.oriented_offline, scores, checkpoints,
                    task.config["evaluation"]["weight_reference_steps"]) if len(scores)>=50 else {}
        rows.append(dict(method=label, status="EVALUATED", actual_updates=len(scores), output_count=128,
                         final_pool_count=len(trace["frames"][-1]), FS_delivery=float(scores[-1].max()),
                         checkpoints=metrics, invalid_count=int(arrays["invalid"].sum()),
                         pullback_count=int(trace["pullback_masks"][label][-1].sum())))
    return rows
