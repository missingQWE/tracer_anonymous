from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


@dataclass
class FuzzyRerankDiagnostics:
    surrogate_score: torch.Tensor
    quality: torch.Tensor
    feasibility: torch.Tensor
    stability: torch.Tensor
    trust: torch.Tensor
    final_score: torch.Tensor
    selected_indices: torch.Tensor
    hard_pass_mask: torch.Tensor
    preferred_count: int
    fallback_count: int


def _safe_minmax_scale(values: torch.Tensor) -> torch.Tensor:
    values = values.float()
    min_value = values.min()
    max_value = values.max()
    span = max_value - min_value
    if span.abs() < 1e-8:
        return torch.full_like(values, 0.5)
    return (values - min_value) / span


def _trimf(values: torch.Tensor, a: float, b: float, c: float) -> torch.Tensor:
    values = values.float()
    left = (values - a) / max(b - a, 1e-8)
    right = (c - values) / max(c - b, 1e-8)
    membership = torch.minimum(left, right)
    return membership.clamp(0.0, 1.0)


def _trapmf(values: torch.Tensor, a: float, b: float, c: float, d: float) -> torch.Tensor:
    """Evaluate a trapezoid, including closed left and right shoulders."""
    values = values.float()
    if a == b:
        left = (values >= a).to(dtype=values.dtype)
    else:
        left = (values - a) / max(b - a, 1e-8)
    if c == d:
        right = (values <= d).to(dtype=values.dtype)
    else:
        right = (d - values) / max(d - c, 1e-8)
    membership = torch.minimum(torch.minimum(left, torch.ones_like(values)), right)
    return membership.clamp(0.0, 1.0)


def _sample_reference_data(reference_data: torch.Tensor, max_reference_size: int) -> torch.Tensor:
    if reference_data.shape[0] <= max_reference_size:
        return reference_data

    indices = torch.randperm(reference_data.shape[0], device=reference_data.device)[
        :max_reference_size
    ]
    return reference_data[indices]


@torch.no_grad()
def estimate_feasibility(
    candidates: torch.Tensor,
    reference_data: torch.Tensor,
    max_reference_size: int = 4096,
    distance_batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sampled_reference = _sample_reference_data(reference_data, max_reference_size)
    min_distances = []

    for candidate_batch in candidates.split(distance_batch_size):
        distances = torch.cdist(candidate_batch, sampled_reference)
        min_distances.append(distances.min(dim=1).values)

    min_distances = torch.cat(min_distances, dim=0)
    feasibility = 1.0 - _safe_minmax_scale(min_distances)
    return feasibility.clamp(0.0, 1.0), min_distances


@torch.no_grad()
def estimate_stability(
    candidates: torch.Tensor,
    forward_model: nn.Module,
    score_fn,
    noise_scale: float = 0.03,
    noise_samples: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if noise_samples <= 1 or noise_scale <= 0:
        base = torch.ones(candidates.shape[0], device=candidates.device)
        return base, torch.zeros_like(base)

    candidate_count, input_dim = candidates.shape
    expanded = candidates.unsqueeze(1).repeat(1, noise_samples, 1)
    perturbation = torch.randn_like(expanded) * noise_scale
    perturbed = expanded + perturbation

    predictions = forward_model(perturbed.reshape(-1, input_dim))
    scores = score_fn(predictions)
    if scores.dim() == 1:
        scores = scores.unsqueeze(-1)
    scores = scores.reshape(candidate_count, noise_samples, -1).mean(dim=-1)

    local_std = scores.std(dim=1, unbiased=False)
    stability = 1.0 - _safe_minmax_scale(local_std)
    return stability.clamp(0.0, 1.0), local_std


def fuzzy_trust_score(
    quality: torch.Tensor,
    feasibility: torch.Tensor,
    stability: torch.Tensor,
) -> torch.Tensor:
    q_low = _trapmf(quality, 0.0, 0.0, 0.20, 0.45)
    q_mid = _trimf(quality, 0.20, 0.50, 0.80)
    q_high = _trapmf(quality, 0.55, 0.75, 1.0, 1.0)

    f_poor = _trapmf(feasibility, 0.0, 0.0, 0.20, 0.45)
    f_ok = _trimf(feasibility, 0.20, 0.50, 0.80)
    f_good = _trapmf(feasibility, 0.55, 0.75, 1.0, 1.0)

    s_unstable = _trapmf(stability, 0.0, 0.0, 0.20, 0.45)
    s_normal = _trimf(stability, 0.20, 0.50, 0.80)
    s_stable = _trapmf(stability, 0.55, 0.75, 1.0, 1.0)

    rules = [
        (torch.minimum(torch.minimum(q_high, f_good), s_stable), 0.95),
        (torch.minimum(torch.minimum(q_high, f_ok), s_stable), 0.86),
        (torch.minimum(torch.minimum(q_high, f_good), s_normal), 0.82),
        (torch.minimum(torch.minimum(q_mid, f_good), s_stable), 0.74),
        (torch.minimum(torch.minimum(q_mid, f_ok), s_normal), 0.58),
        (torch.minimum(q_high, f_poor), 0.46),
        (torch.minimum(q_high, s_unstable), 0.38),
        (torch.minimum(q_mid, f_poor), 0.34),
        (torch.minimum(q_low, f_good), 0.32),
        (torch.minimum(q_low, s_unstable), 0.16),
    ]

    numerator = torch.zeros_like(quality)
    denominator = torch.zeros_like(quality)
    for activation, consequent in rules:
        numerator = numerator + activation * consequent
        denominator = denominator + activation

    fallback = 0.15 * q_low + 0.50 * q_mid + 0.85 * q_high
    return torch.where(denominator > 1e-8, numerator / denominator, fallback).clamp(
        0.0, 1.0
    )


@torch.no_grad()
def fuzzy_rerank_candidates(
    candidates: torch.Tensor,
    forward_model: nn.Module,
    score_fn,
    reference_data: torch.Tensor,
    top_k: int,
    alpha: float = 0.40,
    beta: float = 0.60,
    max_reference_size: int = 4096,
    distance_batch_size: int = 256,
    noise_scale: float = 0.03,
    noise_samples: int = 8,
    min_feasibility: float = 0.55,
    min_stability: float = 0.60,
    min_trust: float = 0.28,
    safety_floor: float = 0.25,
) -> Tuple[torch.Tensor, FuzzyRerankDiagnostics]:
    predictions = forward_model(candidates)
    surrogate_score = score_fn(predictions)
    if surrogate_score.dim() == 1:
        surrogate_score = surrogate_score.unsqueeze(-1)
    surrogate_score = surrogate_score.mean(dim=-1)

    quality = _safe_minmax_scale(surrogate_score)
    feasibility, _ = estimate_feasibility(
        candidates=candidates,
        reference_data=reference_data,
        max_reference_size=max_reference_size,
        distance_batch_size=distance_batch_size,
    )
    stability, _ = estimate_stability(
        candidates=candidates,
        forward_model=forward_model,
        score_fn=score_fn,
        noise_scale=noise_scale,
        noise_samples=noise_samples,
    )

    trust = fuzzy_trust_score(
        quality=quality,
        feasibility=feasibility,
        stability=stability,
    )

    alpha = max(alpha, 0.0)
    beta = max(beta, 0.0)
    weight_sum = alpha + beta
    if weight_sum <= 1e-8:
        alpha, beta, weight_sum = 0.40, 0.60, 1.0

    base_score = (alpha * quality + beta * trust) / weight_sum
    safety_gate = torch.sqrt((feasibility * stability).clamp(min=0.0))
    final_score = base_score * (safety_floor + (1.0 - safety_floor) * safety_gate)

    hard_pass_mask = (
        (feasibility >= min_feasibility)
        & (stability >= min_stability)
        & (trust >= min_trust)
    )

    keep_count = min(max(top_k, 1), candidates.shape[0])
    sorted_indices = torch.argsort(final_score, descending=True)
    preferred_indices = sorted_indices[hard_pass_mask[sorted_indices]]
    fallback_indices = sorted_indices[~hard_pass_mask[sorted_indices]]

    preferred_count = min(int(preferred_indices.numel()), keep_count)
    fallback_count = max(keep_count - preferred_count, 0)
    selected_indices = torch.cat(
        [
            preferred_indices[:preferred_count],
            fallback_indices[:fallback_count],
        ],
        dim=0,
    )

    if selected_indices.numel() < keep_count:
        extra_indices = sorted_indices[: keep_count - selected_indices.numel()]
        selected_indices = torch.cat([selected_indices, extra_indices], dim=0)

    selected_indices = selected_indices[:keep_count]

    diagnostics = FuzzyRerankDiagnostics(
        surrogate_score=surrogate_score[selected_indices],
        quality=quality[selected_indices],
        feasibility=feasibility[selected_indices],
        stability=stability[selected_indices],
        trust=trust[selected_indices],
        final_score=final_score[selected_indices],
        selected_indices=selected_indices,
        hard_pass_mask=hard_pass_mask[selected_indices],
        preferred_count=preferred_count,
        fallback_count=fallback_count,
    )
    return candidates[selected_indices], diagnostics


def summarize_fuzzy_diagnostics(diagnostics: FuzzyRerankDiagnostics) -> Dict[str, float]:
    return {
        "fuzzy/quality_mean": diagnostics.quality.mean().item(),
        "fuzzy/feasibility_mean": diagnostics.feasibility.mean().item(),
        "fuzzy/stability_mean": diagnostics.stability.mean().item(),
        "fuzzy/trust_mean": diagnostics.trust.mean().item(),
        "fuzzy/final_score_mean": diagnostics.final_score.mean().item(),
        "fuzzy/hard_pass_rate": diagnostics.hard_pass_mask.float().mean().item(),
        "fuzzy/preferred_count": float(diagnostics.preferred_count),
        "fuzzy/fallback_count": float(diagnostics.fallback_count),
    }
