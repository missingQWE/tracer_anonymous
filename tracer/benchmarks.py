"""Offline datasets and optional post-search evaluation adapters."""

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from .storage import array_hash, file_hash


@dataclass
class Benchmark:
    x: np.ndarray
    y: np.ndarray
    space: str
    objective: str
    num_classes: int
    native_oracle: object = None
    task: object = None
    bounds: object = None
    identity: object = None


def synthetic_score(x, space="continuous"):
    x = np.asarray(x)
    if space == "discrete":
        target = np.arange(x.shape[1]) % 4
        return (x == target).mean(axis=1) + .01 * (x[:, 0] == x[:, -1])
    target = np.linspace(-.5, .5, x.shape[1])
    return -np.square(x - target).mean(axis=1)


def _rf_task(task_name):
    import design_bench as db
    # The fixed seed belongs to oracle construction, not model selection.
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        np.random.seed(0)
        random.seed(0)
        task = db.make(task_name)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    internal = task.oracle.internal_dataset
    identity = {"protocol": "fixed_rf_normalization_seed0_v2", "normalization_seed": 0,
                "statistics_hashes": {name: array_hash(np.asarray(getattr(internal, name)))
                    for name in ("x_mean", "x_standard_dev", "y_mean", "y_standard_dev", "dataset_visible_mask")},
                "weights_hash": file_hash(task.oracle.resource.disk_target),
                "noise_std": float(task.oracle.noise_std)}
    return task, identity


def _bounds(settings, task_name=None):
    limits = settings["normalization_bounds"]
    if limits is None and task_name:
        path = Path(__file__).with_name("score_bounds.json")
        if path.exists():
            limits = json.loads(path.read_text(encoding="utf-8")).get(task_name)
    if limits is not None:
        limits = np.asarray(limits, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[1] <= limits[0]:
            raise ValueError("normalization_bounds must contain finite native [minimum, maximum]")
        return limits.tolist()
    return None


def load_benchmark(config):
    settings = config["data"]
    kind, space = settings["kind"], settings["space"]
    direction = settings["objective"]
    classes = int(settings["num_classes"])
    if kind == "synthetic":
        rng = np.random.RandomState(0)
        shape = (settings["rows"], settings["dimensions"])
        if space == "discrete" and classes != 4:
            raise ValueError("The bundled discrete toy uses four token classes")
        x = rng.randint(0, classes, size=shape) if space == "discrete" else rng.uniform(-1, 1, size=shape)
        sign = 1 if direction == "maximize" else -1
        oracle = lambda designs: sign * synthetic_score(designs, space)
        return Benchmark(x, oracle(x), space, direction, classes, oracle,
                         bounds=_bounds(settings), identity={"kind": "synthetic", "purpose": "execution_check"})
    if kind == "npz":
        if not settings["path"]:
            raise ValueError("data.path is required for NPZ input")
        with np.load(settings["path"], allow_pickle=False) as source:
            x, y = source["x"].copy(), source["y"].copy()
        oracle_spec = settings["oracle"]
        def oracle(designs):
            module, function = oracle_spec.split(":", 1)
            return getattr(importlib.import_module(module), function)(designs)
        return Benchmark(x, y, space, direction, classes,
                         oracle if oracle_spec else None, bounds=_bounds(settings),
                         identity={"kind": "npz", "file_hash": file_hash(settings["path"])})
    if kind == "designbench":
        if direction != "maximize":
            raise ValueError("Design-Bench task outputs already use the maximization convention")
        try:
            import design_bench as db
        except ImportError as error:
            raise RuntimeError("Install the optional Design-Bench environment; see docs/INSTALL.md") from error
        name = settings["task"]
        if name == "Superconductor-RandomForest-v0":
            task, oracle_id = _rf_task(name)
        else:
            kwargs = {"dataset_kwargs": {"max_samples": 10000}} if name == "TFBind10-Exact-v0" else {}
            task, oracle_id = db.make(name, **kwargs), {"task": name}
        space = "discrete" if task.is_discrete else "continuous"
        if settings["space"] != space:
            raise ValueError("data.space does not match the selected Design-Bench task")
        return Benchmark(np.array(task.x), np.array(task.y), space, direction, classes,
                         lambda designs: np.asarray(task.predict(designs)).reshape(-1),
                         task=task, bounds=_bounds(settings, name),
                         identity={"kind": "designbench", "task": name, "oracle": oracle_id})
    if kind == "soo":
        if direction != "minimize" or settings["space"] != "continuous":
            raise ValueError("GTOPX configurations declare continuous inputs and native minimization")
        if settings["benchmark"] not in {2, 3, 4, 6}:
            raise ValueError("Only unconstrained GTOPX2/3/4/6 are supported")
        root = settings["soo_root"] or os.environ.get("SOO_BENCH_ROOT")
        if root:
            sys.path.insert(0, str(Path(root).resolve()))
        try:
            from soo_bench.Taskdata import OfflineTask
            import soo_bench.Taskunit as unit
        except ImportError as error:
            raise RuntimeError("Set SOO_BENCH_ROOT to a full external SOO-Bench checkout") from error
        from ctypes import CDLL, POINTER, c_double, c_long
        task = OfflineTask("gtopx_data", benchmark=int(settings["benchmark"]),
                           seed=config["seed"], use_cache=False)
        if task.con_num > 0:
            raise ValueError("This release supports unconstrained GTOPX2/3/4/6")
        task.sample_bound(num=settings["pool_size"] or task.var_num * 1000,
                          low=settings["low_percentile"], high=settings["high_percentile"])
        native_name = "gtopx.dll" if os.name == "nt" else "gtopx.so"
        library_path = Path(settings["library"]) if settings["library"] else Path(unit.__file__).with_name(native_name)
        library = CDLL(str(library_path.resolve()))
        function = library.gtopx
        function.argtypes = [c_long, POINTER(c_double), POINTER(c_double), POINTER(c_double)]
        function.restype = None
        def oracle(designs):
            values = []
            for row in designs:
                design = np.clip(row, np.asarray(task.xl), np.asarray(task.xu))
                output, constraint = (c_double * 1)(), (c_double * 1)()
                function(c_long(task.benchmark), output, constraint,
                         (c_double * task.var_num)(*map(float, design)))
                values.append(output[0])
            return np.asarray(values)
        # SOO-Bench stores -native for these minimization problems. Convert
        # back here; the shared preprocessing applies orientation once.
        return Benchmark(np.array(task.x), -np.array(task.y), "continuous", "minimize", classes,
                         oracle, task=task, bounds=_bounds(settings),
                         identity={"kind": "soo", "benchmark": settings["benchmark"],
                                   "library_hash": file_hash(library_path),
                                   "percentiles": [settings["low_percentile"], settings["high_percentile"]]})
    raise ValueError("Unsupported data source")
