"""Shared data, frozen search pools, native decoding and post-hoc evaluation."""

from dataclasses import dataclass
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from tracer.benchmarks import load_benchmark
from tracer.data import RankingData
from tracer.decision import evidence, seed_all, select_and_repair
from tracer.pipeline import device_for, prepare
from tracer.rules import rerank
from tracer.storage import (array_hash, atomic_json, atomic_torch, digest,
                            file_hash, load_torch, public_config, source_hashes)
from .protocol import TF8
from .search import adam_search, context_guided_search


def scientific_sources():
    hashes = source_hashes()
    root = Path(__file__).resolve().parent
    hashes.update({"experiments/" + p.name: file_hash(p) for p in sorted(root.glob("*.py"))})
    return hashes


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(v) for v in value)
    return value


@dataclass
class Task:
    key: str
    config: dict
    benchmark: object
    data: object
    dataset_hash: str
    device: object

    @property
    def oriented_offline(self):
        sign = 1 if self.benchmark.objective == "maximize" else -1
        return self.data.raw_y.reshape(-1) * sign

    def decode(self, designs):
        x = np.asarray(designs, dtype=np.float32)
        if self.config["data"]["kind"] == "designbench" and self.benchmark.task.is_discrete:
            shape = (len(x),) + tuple(self.data.metadata["encoded_shape"])
            logits = self.benchmark.task.denormalize_x(x.reshape(shape))
            return np.asarray(self.benchmark.task.to_integers(logits))
        decoded = self.data.decode_designs(x)
        if self.config["data"]["kind"] == "soo":
            task = self.benchmark.task
            decoded = np.clip(decoded, np.asarray(task.xl), np.asarray(task.xu))
        return decoded

    def evaluate(self, decoded):
        if self.benchmark.native_oracle is None:
            raise ValueError("This diagnostic requires an actual native oracle")
        raw = np.asarray(self.benchmark.native_oracle(decoded), dtype=np.float64).reshape(-1)
        if len(raw) != len(decoded):
            raise ValueError("The oracle must return one scalar per supplied design")
        oriented = raw * (1 if self.benchmark.objective == "maximize" else -1)
        invalid = ~np.isfinite(oriented)
        return dict(oracle_raw=raw, optimization_score=np.where(invalid, self.oriented_offline.min(), oriented),
                    invalid=invalid)


def load_task(job, config, root):
    seed_all(config["seed"])
    benchmark = load_benchmark(config)
    specification = dict(task=job["task"], data=public_config(config)["data"],
                         seed=config["seed"], training_lists={k: config["training"][k] for k in
                         ("num_lists", "list_length", "valid_ratio")},
                         x_hash=array_hash(benchmark.x), y_hash=array_hash(benchmark.y),
                         benchmark=benchmark.identity)
    identity = digest(specification)
    directory = Path(root) / "data" / identity
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock"):
        if (directory / "identity.json").exists():
            saved = json.loads((directory / "identity.json").read_text(encoding="utf-8"))
            if saved["identity"] != identity or file_hash(directory / "ranking_data.npz") != saved["data_hash"]:
                raise ValueError("Frozen ranking data identity mismatch")
            data = RankingData.load(directory)
        else:
            if directory.exists():
                raise ValueError("Incomplete data freeze; choose a new output root")
            data = prepare(config, benchmark)
            data.save(directory)
            atomic_json(directory / "identity.json", dict(identity=identity,
                        specification=specification, data_hash=file_hash(directory / "ranking_data.npz")))
    return Task(job["task"], config, benchmark, data, file_hash(directory / "ranking_data.npz"),
                device_for(config["device"]))


def score_function(model, reference):
    model.eval().requires_grad_(False)
    if hasattr(model, "disable_symbolic_in_fit"):
        model.disable_symbolic_in_fit(0.)
    with torch.no_grad():
        values = torch.cat([model(part).reshape(-1) for part in reference.split(4096)])
    mean, std = float(values.mean()), max(float(values.std()), 1e-8)
    return lambda value: (value - mean) / std


def search_pool(task, model, model_directory, sources):
    """One 136-record pool for every Stage II/OOD comparison of a model."""
    settings = task.config["search"]
    specification = dict(checkpoint=file_hash(model_directory / "model.pt"),
                         dataset=task.dataset_hash, seed=task.config["seed"],
                         search=settings, decision=task.config["decision"],
                         unconstrained_refinement=task.key == TF8, sources=sources)
    identity = digest(specification)
    path = model_directory / ("pool_" + identity + ".pt")
    with FileLock(str(path) + ".lock"):
        if path.exists():
            saved = load_torch(path, task.device)
            if saved["identity"] != identity:
                raise ValueError("Cached search pool identity mismatch")
            return saved
        reference = torch.as_tensor(task.data.x, device=task.device)
        score = score_function(model, reference)
        starts = np.argsort(task.data.y.reshape(-1))[-128:]
        seed_all(task.config["seed"] + 1000)
        first = context_guided_search(reference[starts].clone(), model, score,
                    settings["stage1_lr"], settings["stage1_steps"], reference,
                    n_contexts=settings["contexts"], context_size=settings["context_size"],
                    max_radius=settings["radius"])
        with torch.no_grad():
            selected = torch.topk(score(model(first)).reshape(-1), 8).indices
        constraints = {} if task.key == TF8 else dict(lower_bound=reference.min(0).values,
                    upper_bound=reference.max(0).values, max_radius=settings["radius"])
        second = adam_search(first[selected].clone(), model, score,
                             settings["stage2_lr"], settings["stage2_steps"], **constraints)
        candidates = torch.cat([first, second])
        if candidates.shape != (136, task.data.x.shape[1]) or not torch.isfinite(candidates).all():
            raise FloatingPointError("Search must produce 136 finite candidates")
        signals = evidence(model, candidates, reference, score, task.config["decision"])
        saved = dict(identity=identity, configuration=specification, candidates=candidates,
                     stage1=first, stage2=second, initial_rows=starts, evidence=signals,
                     frozen_before_oracle=True)
        atomic_torch(path, cpu(saved))
        return saved


def freeze_choices(task, pool, choices, directory):
    """Persist every compared selection before the first candidate oracle query."""
    frozen = {}
    for name, (dimensions, pullback) in choices.items():
        settings = dict(task.config["decision"], dimensions=dimensions, pullback=pullback)
        designs, selected, mask = select_and_repair(pool["candidates"], pool["evidence"],
                    torch.as_tensor(task.data.x, device=task.device), settings,
                    task.config["seed"], full=True)
        frozen[name] = dict(normalized=designs, selected=selected, pullback=mask,
                            decision=rerank(pool["evidence"], dimensions))
    if "Q_F_S" in frozen and "Q_F_S_PB" in frozen:
        assert torch.equal(frozen["Q_F_S"]["selected"], frozen["Q_F_S_PB"]["selected"])
    atomic_torch(directory / "recommendations.pt", dict(choices=cpu(frozen), frozen_before_oracle=True))
    return frozen


def delivery_metrics(task, designs, destination):
    normalized = designs.detach().cpu().numpy()
    bad = ~np.isfinite(normalized).all(1)
    repaired = normalized.copy()
    repaired[bad] = task.data.x[int(task.oriented_offline.argmin())]
    decoded = task.decode(repaired)
    np.savez(destination.with_suffix(".frozen.npz"), normalized=normalized, decoded=decoded, invalid_design=bad)
    if task.benchmark.native_oracle is None or task.config["evaluation"]["mode"] == "none":
        return dict(status="NOT_EVALUATED", output_count=len(decoded))
    response = task.evaluate(decoded)
    response["invalid"] |= bad
    response["optimization_score"][bad] = task.oriented_offline.min()
    response["oracle_raw"][bad] = np.nan
    np.savez(destination.with_suffix(".oracle.npz"), decoded=decoded, **response)
    best = float(response["optimization_score"].max())
    result = dict(status="EVALUATED", output_count=len(decoded), best_oracle=best,
                  invalid_count=int(response["invalid"].sum()),
                  duplicate_count=len(decoded)-len(np.unique(decoded, axis=0)))
    if task.benchmark.bounds is not None:
        low, high = task.benchmark.bounds
        oriented_low, oriented_high = (low, high) if task.benchmark.objective == "maximize" else (-high, -low)
        result.update(metric_name="nScore100", metric_value=(best-oriented_low)/(oriented_high-oriented_low))
    else:
        result.update(metric_name="FS@delivery", metric_value=best)
    return result
