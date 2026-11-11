"""Portable artifacts and content identities without host/user metadata."""

import hashlib
import json
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(array):
    value = np.ascontiguousarray(array)
    h = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_torch(path, value):
    import torch
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".writing")
    torch.save(value, temporary)
    temporary.replace(path)


def load_torch(path, device="cpu"):
    import torch
    # Resume states contain the NumPy/Python RNG state as well as tensors.
    return torch.load(path, map_location=device, weights_only=False)


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for folder in ("tracer", "kan", "losses"):
        paths.extend(sorted((root / folder).glob("*.py")))
    paths.extend(sorted((root / "tracer").glob("*.json")))
    return {p.relative_to(root).as_posix(): file_hash(p) for p in paths}


def public_config(config):
    import copy
    result = copy.deepcopy(config)
    for key in ("path", "library", "soo_root"):
        value = result["data"].get(key)
        if value:
            result["data"][key] = Path(value).name
    return result
