"""Migrated context-guided and Adam search operators."""

from copy import deepcopy
from typing import Callable
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

def adam_search(x_init: torch.Tensor, forward_model: nn.Module, score_fn: Callable[[torch.Tensor], torch.Tensor], x_opt_lr: float=0.001, x_opt_step: int=100, lower_bound: torch.Tensor=None, upper_bound: torch.Tensor=None, max_radius: float=None) -> torch.Tensor:
    x = x_init.clone().detach()
    x_reference = x.clone()
    x.requires_grad_(True)
    x_opt = torch.optim.Adam(params=[x], lr=x_opt_lr)
    if (lower_bound is None) != (upper_bound is None):
        raise ValueError('lower_bound and upper_bound must be provided together')
    if lower_bound is not None:
        lower_bound = lower_bound.to(device=x.device, dtype=x.dtype)
        upper_bound = upper_bound.to(device=x.device, dtype=x.dtype)
    if max_radius is not None and max_radius < 0:
        raise ValueError('max_radius must be non-negative')
    for _ in tqdm(range(x_opt_step), desc='Searching x with Adam'):
        x_opt.zero_grad(set_to_none=True)
        objective = -score_fn(forward_model(x)).reshape(-1).sum()
        x_grad, = torch.autograd.grad(objective, x)
        x.grad = x_grad
        x_opt.step()
        with torch.no_grad():
            if max_radius is not None:
                difference = x - x_reference
                difference_norm = torch.norm(difference.reshape(difference.shape[0], -1), dim=1)
                scale = torch.clamp(float(max_radius) / difference_norm.clamp_min(1e-12), max=1.0)
                shape = (len(x),) + (1,) * (x.ndim - 1)
                x.copy_(x_reference + difference * scale.reshape(shape))
            if lower_bound is not None:
                x.copy_(torch.maximum(torch.minimum(x, upper_bound), lower_bound))
    return x.detach()

def context_guided_search(x_init: torch.Tensor, forward_model: torch.nn.Module, score_fn, x_opt_lr: float, x_opt_step: int, context_data: torch.Tensor, n_contexts: int=5, context_size: int=10, max_radius: float=1.0) -> torch.Tensor:
    """Optimize candidates against randomly sampled ranking contexts.

    Context points are fixed, so their surrogate scores are cached once.
    Candidate scores, ranking comparisons, and radius projection are batched.
    This has the same objective and sampling semantics as the legacy search
    while avoiding repeated surrogate calls inside Python loops.
    """
    if x_opt_step < 1:
        raise ValueError('x_opt_step must be at least 1')
    if n_contexts < 1:
        raise ValueError('n_contexts must be at least 1')
    if context_size < 2:
        raise ValueError('context_size must be at least 2')
    if context_size - 1 > len(context_data):
        raise ValueError('context_size exceeds the available context data')
    if max_radius < 0:
        raise ValueError('max_radius must be non-negative')
    device = next(forward_model.parameters()).device
    context_data = context_data.to(device)
    x_reference = x_init.clone().detach().to(device)
    lower_bound = torch.amin(context_data, dim=0)
    upper_bound = torch.amax(context_data, dim=0)
    x = x_reference.clone()
    x.requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=x_opt_lr)
    context_score_parts = []
    with torch.no_grad():
        for start in range(0, len(context_data), 4096):
            prediction = forward_model(context_data[start:start + 4096])
            context_score_parts.append(score_fn(prediction).reshape(-1).detach())
    context_scores = torch.cat(context_score_parts)
    for step in tqdm(range(x_opt_step), desc='Context-guided search'):
        lr_scale = 0.1 + 0.9 * (step / max(x_opt_step - 1, 1))
        for param_group in optimizer.param_groups:
            param_group['lr'] = x_opt_lr * lr_scale
        sampled_indices = np.empty((x.shape[0], n_contexts, context_size - 1), dtype=np.int64)
        for candidate_index in range(x.shape[0]):
            for context_index in range(n_contexts):
                sampled_indices[candidate_index, context_index] = np.random.choice(len(context_data), size=context_size - 1, replace=False)
        sampled_indices = torch.as_tensor(sampled_indices, device=device)
        optimizer.zero_grad(set_to_none=True)
        candidate_scores = score_fn(forward_model(x)).reshape(-1)
        sampled_context_scores = context_scores[sampled_indices]
        average_score = torch.sigmoid(candidate_scores[:, None, None] - sampled_context_scores).mean()
        x_grad, = torch.autograd.grad(-average_score, x)
        x.grad = x_grad
        optimizer.step()
        with torch.no_grad():
            difference = x - x_reference
            difference_norm = torch.norm(difference.reshape(difference.shape[0], -1), dim=1)
            projection_scale = torch.clamp(max_radius / difference_norm.clamp_min(1e-12), max=1.0)
            projection_shape = (len(x),) + (1,) * (x.ndim - 1)
            x.copy_(x_reference + difference * projection_scale.reshape(projection_shape))
            x.copy_(torch.maximum(torch.minimum(x, upper_bound), lower_bound))
    return x.detach()

def two_stage_search(x_init: torch.Tensor, forward_model: torch.nn.Module, score_fn, context_data: torch.Tensor, context_search_fn, x_opt_lr_stage1: float, x_opt_step_stage1: int, n_contexts: int=5, context_size: int=10, max_radius: float=1.0, adam_search_fn=None, topk_for_stage2: int=10, x_opt_lr_stage2: float=None, x_opt_step_stage2: int=None):
    """Search context endpoints, refine their top candidates, then concatenate both pools."""
    device = next(forward_model.parameters()).device
    x_init = x_init.to(device)
    context_data = context_data.to(device)
    x_stage1 = context_search_fn(x_init=x_init, forward_model=forward_model, score_fn=score_fn, x_opt_lr=x_opt_lr_stage1, x_opt_step=x_opt_step_stage1, context_data=context_data, n_contexts=n_contexts, context_size=context_size, max_radius=max_radius)
    with torch.no_grad():
        pred1 = forward_model(x_stage1)
        scores1 = score_fn(pred1).view(-1)
    k = min(topk_for_stage2, x_stage1.shape[0])
    topk_idx = torch.topk(scores1, k=k).indices
    x_init_stage2 = x_stage1[topk_idx].detach().clone()
    if x_opt_lr_stage2 is None:
        x_opt_lr_stage2 = x_opt_lr_stage1 * 1.5
    if x_opt_step_stage2 is None:
        x_opt_step_stage2 = x_opt_step_stage1 * 2
    x_stage2 = adam_search(x_init=deepcopy(x_init_stage2), forward_model=forward_model, score_fn=score_fn, x_opt_lr=x_opt_lr_stage2, x_opt_step=x_opt_step_stage2, lower_bound=torch.amin(context_data, dim=0), upper_bound=torch.amax(context_data, dim=0), max_radius=max_radius)
    x_final = torch.cat([x_stage1, x_stage2], dim=0)
    return (x_final, x_stage1, x_stage2)
