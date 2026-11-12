"""Real anytime search trajectories; oracle evaluation is a separate phase.

RaM retains its current default 80 Adam updates. TRACER retains its 80 context
updates followed by 80 updates of eight refinement designs, for 160 total.
Before refinement starts the pool contains 128 searched endpoints; afterward
it contains frozen context endpoints plus eight searched refinement endpoints.
"""

import numpy as np
import torch


def _radius_clip(x, initial, radius, low, high):
    with torch.no_grad():
        difference = x - initial
        norm = torch.norm(difference.reshape(len(x), -1), dim=1)
        scale = torch.clamp(radius / norm.clamp_min(1e-12), max=1.)
        x.copy_(initial + difference * scale.reshape((len(x),) + (1,) * (x.ndim - 1)))
        x.copy_(torch.maximum(torch.minimum(x, high), low))


def search(model, initial, reference, score_fn, method, steps=None, context_steps=80,
           lr=.001, contexts=5, context_size=12, radius=.5, refine=8, refine_lr=None):
    if steps is None:
        steps = 80 if method == "ram_listnet" else 160
    frames, phases = [], []
    if method == "ram_listnet":
        x = initial.clone().detach().requires_grad_()
        optimizer = torch.optim.Adam([x], lr=lr)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            x.grad, = torch.autograd.grad(-score_fn(model(x)).reshape(-1).sum(), x)
            optimizer.step()
            frames.append(x.detach().cpu().clone())
            phases.append("ram_adam")
        return frames, phases
    if method != "top_rho" or not 1 <= context_steps < steps:
        raise ValueError("Unsupported trajectory configuration")
    low, high = reference.min(0).values, reference.max(0).values
    with torch.no_grad():
        context_scores = torch.cat([score_fn(model(batch)).reshape(-1) for batch in reference.split(4096)])
    x = initial.clone().detach().requires_grad_()
    optimizer = torch.optim.Adam([x], lr=lr)
    for step in range(context_steps):
        scale = .1 + .9 * step / max(context_steps - 1, 1)
        optimizer.param_groups[0]["lr"] = lr * scale
        indices = np.empty((len(x), contexts, context_size - 1), dtype=np.int64)
        for candidate in range(len(x)):
            for context in range(contexts):
                indices[candidate, context] = np.random.choice(len(reference), context_size - 1, replace=False)
        indices = torch.as_tensor(indices, device=x.device)
        optimizer.zero_grad(set_to_none=True)
        scores = score_fn(model(x)).reshape(-1)
        objective = -torch.sigmoid(scores[:, None, None] - context_scores[indices]).mean()
        x.grad, = torch.autograd.grad(objective, x)
        optimizer.step()
        _radius_clip(x, initial, radius, low, high)
        frames.append(x.detach().cpu().clone())
        phases.append("tracer_context")
    first = x.detach().clone()
    with torch.no_grad():
        selected = torch.topk(score_fn(model(first)).reshape(-1), min(refine, len(first))).indices
    start = first[selected].detach().clone()
    second = start.clone().requires_grad_()
    optimizer = torch.optim.Adam([second], lr=lr if refine_lr is None else refine_lr)
    for step in range(steps - context_steps):
        optimizer.zero_grad(set_to_none=True)
        second.grad, = torch.autograd.grad(-score_fn(model(second)).reshape(-1).sum(), second)
        optimizer.step()
        _radius_clip(second, start, radius, low, high)
        frames.append(torch.cat([first, second.detach()]).cpu().clone())
        phases.append("tracer_refinement")
    return frames, phases
