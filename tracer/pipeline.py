"""A complete offline-label-only training/search/selection/evaluation pipeline."""

from argparse import Namespace
from copy import deepcopy
import csv
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.utils.data import DataLoader

from .anytime import calculate
from .benchmarks import load_benchmark
from .data import prepare_ranking_data
from .decision import evidence, seed_all, select_and_repair
from .storage import (array_hash, atomic_json, atomic_torch, digest, file_hash,
                      load_torch, public_config, source_hashes)
from .training import TracerKAN, fit_surrogate
from .trajectory import search


def device_for(name):
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu")
    return device


def prepare(config, benchmark):
    t = config["training"]
    data = prepare_ranking_data(
        benchmark.x, benchmark.y, space=benchmark.space, objective=benchmark.objective,
        num_classes=benchmark.num_classes, list_length=t["list_length"], num_lists=t["num_lists"],
        list_seed=config["seed"], split_seed=config["seed"] + 1, valid_ratio=t["valid_ratio"])
    if config["data"]["kind"] == "designbench":
        task = benchmark.task
        encoded = task.to_logits(benchmark.x) if task.is_discrete else benchmark.x
        data.x = np.ascontiguousarray(task.normalize_x(encoded).reshape(len(encoded), -1), dtype=np.float32)
        data.y = np.ascontiguousarray(task.normalize_y(benchmark.y).reshape(-1, 1), dtype=np.float32)
        zeros = np.zeros_like(encoded[:1], dtype=np.float32)
        mean = task.denormalize_x(zeros).reshape(-1)
        data.x_mean = mean.astype(np.float64)
        data.x_scale = (task.denormalize_x(np.ones_like(zeros)).reshape(-1) - mean).astype(np.float64)
        data.y_mean = np.asarray(task.denormalize_y(np.zeros((1, 1), dtype=np.float32))).reshape(1).astype(np.float64)
        data.y_scale = (np.asarray(task.denormalize_y(np.ones((1, 1), dtype=np.float32))).reshape(1) - data.y_mean).astype(np.float64)
        data.metadata["normalization_fit"] = "Design-Bench visible-data task API"
    if len(data.x) < 128:
        raise ValueError("At least 128 offline rows are required")
    if config["search"]["context_size"] > len(data.x) + 1:
        raise ValueError("Search context is larger than the offline dataset")
    return data


def train(config, data, output, identity, device):
    t, m = config["training"], config["model"]
    seed_all(config["seed"])
    model = TracerKAN(width=[data.x.shape[1], *[[v, 0] for v in m["hidden"]], 1],
                      grid=m["grid"], k=m["k"], seed=config["seed"], device=str(device)).to(device)
    checkpoint = output / "model.pt"
    if checkpoint.exists():
        expected_hash = (output / "model.sha256").read_text(encoding="utf-8").strip()
        if file_hash(checkpoint) != expected_hash:
            raise ValueError("Checkpoint file hash mismatch")
        saved = load_torch(checkpoint, device)
        if saved["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(saved["state_dict"])
        return model.eval(), saved["history"]
    generator = torch.Generator().manual_seed(config["seed"] + 2)
    loaders = {split: DataLoader(data.dataset(split), batch_size=t["batch_size"],
               shuffle=split == "train", generator=generator if split == "train" else None,
               drop_last=t["drop_last"], num_workers=0) for split in ("train", "valid")}
    args = Namespace(**t, loss="rankcosine")
    resume_path = output / "resume.pt"
    if resume_path.exists():
        saved = load_torch(resume_path, device)
        if saved["identity"] != identity:
            raise ValueError("Resume identity mismatch")
        args.resume_state = saved["state"]
    def callback(state):
        atomic_torch(resume_path, {"identity": identity, "state": state})
        atomic_json(output / "progress.json", {"phase": "training", "epoch": state["epoch"],
                    "epochs": t["epochs"], "optimizer_updates": state["optimizer_updates"]})
    args.epoch_callback = callback
    history = fit_surrogate(model, loaders["train"], loaders["valid"], args,
                            epochs=t["epochs"], device=device)
    atomic_torch(checkpoint, {"identity": identity, "state_dict": model.state_dict(), "history": history})
    (output / "model.sha256").write_text(file_hash(checkpoint) + "\n", encoding="utf-8")
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return model.eval(), history


def recommendations(config, data, model, device, output):
    model.requires_grad_(False)
    if hasattr(model, "disable_symbolic_in_fit"):
        model.disable_symbolic_in_fit(0.)
    reference = torch.as_tensor(data.x, device=device)
    score_fn = lambda values: values
    s = config["search"]
    initial_rows = np.argsort(data.y.reshape(-1))[-128:]
    seed_all(config["seed"] + 1000)
    updates = s["stage1_steps"] + s["stage2_steps"]
    frames, phases = search(
        model, reference[initial_rows].clone(), reference, score_fn,
        steps=updates, context_steps=s["stage1_steps"],
        lr=s["stage1_lr"], contexts=s["contexts"], context_size=s["context_size"],
        radius=s["radius"], refine=s["refine_count"], refine_lr=s["stage2_lr"],
        unconstrained_refinement=s["unconstrained_refinement"])
    labels = ["TRACER_StageI", "TRACER_Full"]
    collected = {label: [] for label in labels}
    selected = {label: [] for label in labels}
    repaired = {label: [] for label in labels}
    # All search frames exist before any randomized evidence or oracle query.
    for frame in frames:
        candidates = frame.to(device)
        seed_all(config["seed"] + 1000)
        signals = evidence(model, candidates, reference, score_fn, config["decision"])
        for label in labels:
            designs, indices, mask = select_and_repair(candidates, signals, reference,
                config["decision"], config["seed"], full=label == "TRACER_Full")
            collected[label].append(designs.cpu())
            selected[label].append(indices.cpu())
            repaired[label].append(mask.cpu())
    collected = {label: torch.stack(rows) for label, rows in collected.items()}
    assert all(rows.shape == (updates, 128, data.x.shape[1]) for rows in collected.values())
    trace = {"frames": frames, "phases": phases, "initial_rows": initial_rows,
             "recommendations": collected,
             "selected_indices": {k: torch.stack(v) for k, v in selected.items()},
             "repair_masks": {k: torch.stack(v) for k, v in repaired.items()},
             "frozen_before_candidate_oracle": True}
    atomic_torch(output / "recommendations.pt", trace)
    (output / "recommendations.sha256").write_text(
        file_hash(output / "recommendations.pt") + "\n", encoding="utf-8")
    decoded = {label: data.decode_designs(rows[-1].numpy()) for label, rows in collected.items()}
    np.savez(output / "designs.npz", **decoded)
    return trace


def evaluate(config, benchmark, data, trace, output):
    mode = config["evaluation"]["mode"]
    results = {}
    offline_oriented = data.raw_y.reshape(-1) * (1 if benchmark.objective == "maximize" else -1)
    for label, designs in trace["recommendations"].items():
        result = {"delivery_count": 128, "actual_search_updates": len(designs),
                  "pool_count": len(trace["frames"][-1]),
                  "pullback_count": int(trace["repair_masks"][label][-1].sum()),
                  "status": "NOT_EVALUATED"}
        if mode == "none" or benchmark.native_oracle is None:
            results[label] = result
            continue
        chosen = designs if mode == "trajectory" else designs[-1:]
        native, oriented, invalid = [], [], []
        for row in chosen:
            decoded = data.decode_designs(row.numpy())
            raw = np.asarray(benchmark.native_oracle(decoded), dtype=np.float64).reshape(-1)
            if raw.shape != (128,):
                raise ValueError("Oracle must return one scalar for each of 128 designs")
            scores = raw * (1 if benchmark.objective == "maximize" else -1)
            bad = ~np.isfinite(scores)
            scores = np.where(bad, float(offline_oriented.min()), scores)
            native.append(raw)
            oriented.append(scores)
            invalid.append(bad)
        native, oriented, invalid = map(np.asarray, (native, oriented, invalid))
        np.savez(output / (label + "_evaluation.npz"), native=native, oriented=oriented, invalid=invalid)
        result.update(status="EVALUATED", FS_delivery=float(oriented[-1].max()),
                      median_delivery=float(np.median(oriented[-1])), invalid_records=int(invalid.sum()),
                      offline_best=float(offline_oriented.max()), native_objective=benchmark.objective,
                      metric_direction="maximize", evaluated_updates=len(chosen))
        if benchmark.bounds is not None:
            low, high = benchmark.bounds
            oriented_low, oriented_high = ((low, high) if benchmark.objective == "maximize"
                                           else (-high, -low))
            normalized = (oriented[-1] - oriented_low) / (oriented_high - oriented_low)
            result["normalized_best_delivery"] = float(normalized.max())
            result["normalized_median_delivery"] = float(np.median(normalized))
            result["nScore100"] = result["normalized_best_delivery"]
            result["nScore50"] = result["normalized_median_delivery"]
            result["normalization_bounds"] = benchmark.bounds
        checkpoints = [t for t in config["evaluation"]["checkpoints"] if 2 <= t <= len(oriented)]
        if mode == "trajectory" and len(oriented) >= 50 and checkpoints:
            result["checkpoints"] = calculate(offline_oriented, oriented, checkpoints,
                                              config["evaluation"]["weight_reference_steps"])
        results[label] = result
    return results


def run(config, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        output.mkdir(exist_ok=True)
        seed_all(config["seed"])
        benchmark = load_benchmark(config)
        data = prepare(config, benchmark)
        identity_fields = {"config": public_config(config), "source_hashes": source_hashes(),
                           "data_x_hash": array_hash(data.raw_x), "data_y_hash": array_hash(data.raw_y),
                           "benchmark": benchmark.identity,
                           "normalization_bounds": benchmark.bounds,
                           "encoded_x_hash": array_hash(data.x), "encoded_y_hash": array_hash(data.y)}
        identity = digest(identity_fields)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old["identity"] != identity:
                raise ValueError("Existing output belongs to different code, data or settings; choose another --out")
        atomic_json(manifest_path, {"identity": identity, **identity_fields,
                    "data_protocol": data.metadata, "versions": {"torch": torch.__version__, "numpy": np.__version__}})
        if not (output / "data/metadata.json").exists():
            data.save(output / "data")
        device = device_for(config["device"])
        model, history = train(config, data, output, identity, device)
        frozen_path = output / "recommendations.pt"
        if frozen_path.exists():
            expected_hash = (output / "recommendations.sha256").read_text(encoding="utf-8").strip()
            if file_hash(frozen_path) != expected_hash:
                raise ValueError("Frozen recommendation file hash mismatch")
            trace = load_torch(frozen_path)
        else:
            trace = recommendations(config, data, model, device, output)
        result = {"identity": identity, "seed": config["seed"], "algorithm": "tracer",
                  "optimizer_updates": history[-1]["optimizer_updates"],
                  "candidate_oracle_after_freeze": True, "recommendations_hash": file_hash(frozen_path),
                  "results": evaluate(config, benchmark, data, trace, output)}
        atomic_json(output / "results.json", result)
        atomic_json(output / "progress.json", {"phase": "complete"})
        return result
