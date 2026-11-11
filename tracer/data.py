"""Construct random ranking lists without materializing repeated features.

Only existing offline labels are used to construct lists.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def to_logits(x: np.ndarray, num_classes: int = 4,
              soft_interpolation: float = 0.6) -> np.ndarray:
    """Design-Bench's smoothed, reference-class logits for integer sequences."""
    x = np.asarray(x)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Discrete x must be a finite [N, sequence_length] array")
    if num_classes < 2 or not 0 < soft_interpolation < 1:
        raise ValueError("Require num_classes >= 2 and 0 < interpolation < 1")
    if not np.array_equal(x, np.rint(x)):
        raise ValueError("Discrete x contains non-integer tokens")
    if np.any(x < 0) or np.any(x >= num_classes):
        raise ValueError("Discrete tokens are outside [0, num_classes)")
    one_hot = np.eye(num_classes, dtype=np.float32)[x.astype(np.int64)]
    prior = np.full_like(one_hot, 1.0 / num_classes)
    log_p = np.log(soft_interpolation * one_hot + (1 - soft_interpolation) * prior)
    return (log_p[..., 1:] - log_p[..., :1]).astype(np.float32)


def sample_list_indices(n_rows: int, list_length: int, num_lists: int,
                        seed: int) -> np.ndarray:
    """Sample independent lists with CPU torch.randperm and a local RNG."""
    if not 2 <= list_length <= n_rows:
        raise ValueError("Require 2 <= list_length <= available offline rows")
    if num_lists < 2:
        raise ValueError("Require at least two lists for train/validation")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.empty((num_lists, list_length), dtype=torch.int64)
    for i in range(num_lists):
        indices[i] = torch.randperm(n_rows, generator=generator)[:list_length]
    return indices.numpy()


@dataclass
class RankingData:
    raw_x: np.ndarray
    raw_y: np.ndarray
    x: np.ndarray
    y: np.ndarray
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    list_indices: np.ndarray
    train_list_ids: np.ndarray
    valid_list_ids: np.ndarray
    metadata: Dict

    def dataset(self, split: str) -> "IndexedRankingDataset":
        if split not in ("train", "valid"):
            raise ValueError("split must be train or valid")
        ids = self.train_list_ids if split == "train" else self.valid_list_ids
        return IndexedRankingDataset(self.x, self.y, self.list_indices, ids)

    def decode_designs(self, x: np.ndarray) -> np.ndarray:
        """Undo training transforms before calling an oracle in physical space."""
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected finite [batch, flattened_input_dim] designs")
        restored = x * self.x_scale + self.x_mean
        if self.metadata["space"] == "continuous":
            return restored.reshape((len(x),) + tuple(self.metadata["raw_shape"]))
        logits = restored.reshape((len(x),) + tuple(self.metadata["encoded_shape"]))
        return np.pad(logits, ((0, 0), (0, 0), (1, 0))).argmax(-1).astype(np.int32)

    def save(self, output: Path) -> None:
        """Save arrays plus protocol metadata; refuse to replace an existing run."""
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        arrays = {key: value for key, value in vars(self).items() if key != "metadata"}
        np.savez(output / "ranking_data.npz", **arrays)
        (output / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, output: Path) -> "RankingData":
        output = Path(output)
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        with np.load(output / "ranking_data.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        return cls(metadata=metadata, **arrays)


class IndexedRankingDataset(Dataset):
    """DataLoader returns x [B, m, d] and scalar labels [B, m, 1]."""

    def __init__(self, x, y, indices, list_ids):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.indices = torch.from_numpy(indices)
        self.list_ids = torch.from_numpy(list_ids)

    def __len__(self):
        return len(self.list_ids)

    def __getitem__(self, index):
        rows = self.indices[self.list_ids[index]]
        return self.x[rows], self.y[rows]


def prepare_ranking_data(x, y, *, space: str, objective: str = "maximize",
                         num_classes: int = 4, soft_interpolation: float = 0.6,
                         list_length: int = 1000, num_lists: int = 10000,
                         list_seed: int = 1, split_seed: int = 2,
                         valid_ratio: float = 0.2, normalize_x: bool = True,
                         normalize_y: bool = True,
                         source: Optional[Dict] = None) -> RankingData:
    """Normalize visible data, sample lists, then split the lists.

    Validation lists share the original sample pool with training lists.
    This is not a held-out-design evaluation.
    """
    raw_x = np.array(x, copy=True)
    raw_y = np.array(y, dtype=np.float64, copy=True)
    if raw_x.ndim != 2 or raw_x.shape[1] < 1 or len(raw_x) < 2:
        raise ValueError("x must have shape [N >= 2, d >= 1]")
    if raw_y.shape not in ((len(raw_x),), (len(raw_x), 1)):
        raise ValueError("y must have shape [N] or [N, 1]; multi-objective y is unsupported")
    raw_y = raw_y.reshape(-1, 1)
    if not np.isfinite(raw_x).all() or not np.isfinite(raw_y).all():
        raise ValueError("Offline x and y must contain only finite values")
    if objective not in ("maximize", "minimize"):
        raise ValueError("objective must be maximize or minimize")
    if space == "discrete":
        encoded = to_logits(raw_x, num_classes, soft_interpolation)
    elif space == "continuous":
        encoded = raw_x.astype(np.float64)
    else:
        raise ValueError("space must be continuous or discrete")

    features = encoded.reshape(len(raw_x), -1).astype(np.float64)
    scores = raw_y if objective == "maximize" else -raw_y
    if np.std(scores) == 0:
        raise ValueError("All offline labels are identical; no ranking signal")
    x_mean = features.mean(0) if normalize_x else np.zeros(features.shape[1])
    x_scale = features.std(0) if normalize_x else np.ones(features.shape[1])
    x_scale = np.where(x_scale == 0, 1.0, x_scale)
    y_mean = scores.mean(0) if normalize_y else np.zeros(1)
    y_scale = scores.std(0) if normalize_y else np.ones(1)
    x_normalized = np.ascontiguousarray((features - x_mean) / x_scale, dtype=np.float32)
    y_normalized = np.ascontiguousarray((scores - y_mean) / y_scale, dtype=np.float32)
    if not np.isfinite(x_normalized).all() or not np.isfinite(y_normalized).all():
        raise ValueError("Normalization overflowed; check the input scale")

    if not 0 < valid_ratio < 1:
        raise ValueError("valid_ratio must be between 0 and 1")
    valid_size = int(valid_ratio * num_lists)
    if valid_size < 1 or num_lists - valid_size < 1:
        raise ValueError("Too few lists for the requested validation ratio")
    indices = sample_list_indices(len(raw_x), list_length, num_lists, list_seed)
    generator = torch.Generator(device="cpu").manual_seed(split_seed)
    permutation = torch.randperm(num_lists, generator=generator).numpy()
    train_ids, valid_ids = permutation[:num_lists - valid_size], permutation[num_lists - valid_size:]
    metadata = {
        "protocol": "random_lists_then_list_split", "space": space,
        "objective_input": objective, "objective_training": "maximize",
        "raw_shape": list(raw_x.shape[1:]), "encoded_shape": list(encoded.shape[1:]),
        "num_classes": num_classes if space == "discrete" else None,
        "soft_interpolation": soft_interpolation if space == "discrete" else None,
        "n_rows": len(raw_x), "input_dim": features.shape[1],
        "list_length": list_length, "num_lists": num_lists,
        "list_seed": list_seed, "split_seed": split_seed,
        "valid_ratio": valid_ratio, "normalize_x": normalize_x, "normalize_y": normalize_y,
        "train_lists": len(train_ids), "valid_lists": len(valid_ids),
        "normalization_fit": "all_visible_offline_rows",
        "validation_scope": "held_out_lists_from_shared_rows",
        "within_list_sampling": "without_replacement_of_row_indices",
        "cross_list_sampling": "independent; overlap_allowed",
        "numpy_version": np.__version__, "torch_version": torch.__version__,
        "source": source or {},
    }
    return RankingData(raw_x, raw_y, x_normalized, y_normalized, x_mean, x_scale,
                       y_mean, y_scale, indices, train_ids, valid_ids, metadata)
