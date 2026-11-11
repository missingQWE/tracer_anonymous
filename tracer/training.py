"""Offline-label-only Adam training with ranking and Top-rho objectives."""

from copy import deepcopy
import random

import numpy as np

import torch

from kan.MultKAN import MultKAN, supcon_from_lists_fast
from losses import get_loss_fn


class TracerKAN(MultKAN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("auto_save", False)
        super().__init__(*args, **kwargs)

    def fit(self, train_loader, validate_loader, iid_loader, x_elites, y_elites,
            args, opt="adam", steps=100, **kwargs):
        if opt.lower() != "adam":
            raise ValueError("The TRACER training protocol uses Adam")
        if kwargs.get("update_grid", False):
            raise ValueError("The TRACER protocol freezes the KAN grid")
        args.view_noise = getattr(self, "tracer_view_noise", getattr(args, "view_noise", 0.01))
        args.micro_batch_lists = getattr(self, "tracer_micro_batch_lists",
                                        getattr(args, "micro_batch_lists", args.batch_size))
        return fit_surrogate(self, train_loader, validate_loader, args,
                             epochs=steps, device=kwargs.get("device"))


def fit_surrogate(model, train_loader, valid_loader, args, epochs=100, device=None):
    """Train the TRACER surrogate with listwise offline validation.

    Micro-batches split whole lists and accumulate the mean batch gradient.
    Validation labels are offline labels. Candidate oracle values are absent.
    """
    device = torch.device(device) if device else next(model.parameters()).device
    if hasattr(model, "disable_symbolic_in_fit"):
        # Match MultKAN.fit: skip the identically zero symbolic branch and
        # inspection-only activation statistics when no spline penalty is used.
        # Penultimate differentiable features remain in model.acts.
        model.disable_symbolic_in_fit(0.)
    loss_fn = get_loss_fn(args.loss)
    parameters = model.get_params() if hasattr(model, "get_params") else model.parameters()
    optimizer = torch.optim.Adam(parameters, lr=float(args.lr),
                                 weight_decay=float(args.weight_decay))
    auxiliary_builder = getattr(args, "auxiliary_builder", None)
    if len(train_loader) == 0 or len(valid_loader) == 0:
        raise ValueError("Training and validation must contain at least one batch")
    weight = float(getattr(args, "contrastive_weight", 0.1))
    noise = float(getattr(args, "view_noise", 0.01))
    top_frac = float(getattr(args, "contrastive_top_frac", 0.2))
    temperature = float(getattr(args, "contrastive_temperature", 0.1))
    micro_size = int(getattr(args, "micro_batch_lists", args.batch_size))
    if micro_size < 1:
        raise ValueError("micro_batch_lists must be positive")
    history, best_loss, best_state = [], float("inf"), None
    optimizer_updates, start_epoch = 0, 0
    resume = getattr(args, "resume_state", None)
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        history = resume["history"]
        best_loss, best_state = resume["best_loss"], resume["best_model"]
        optimizer_updates, start_epoch = resume["optimizer_updates"], resume["epoch"]
        torch.set_rng_state(resume["torch_rng"].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in resume["cuda_rng"]])
        np.random.set_state(resume["numpy_rng"])
        random.setstate(resume["python_rng"])
        if train_loader.generator is not None:
            train_loader.generator.set_state(resume["loader_rng"].cpu())
    for epoch in range(start_epoch, int(epochs)):
        model.train()
        train_sum, train_lists = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_lists = len(x)
            for offset in range(0, batch_lists, micro_size):
                x_part = x[offset:offset + micro_size].to(device)
                y_part = y[offset:offset + micro_size].to(device).reshape(len(x_part), -1)
                flat = x_part.reshape(-1, x_part.shape[-1])
                prediction = model(flat).reshape(len(x_part), -1)
                loss = loss_fn(prediction, y_part)
                if auxiliary_builder is not None:
                    loss = loss + auxiliary_builder(model, flat, y_part, prediction, model.acts[-2])
                if weight != 0:
                    first_features = model.acts[-2]
                    model(flat + noise * torch.randn_like(flat))
                    second_features = model.acts[-2]
                    contrastive = supcon_from_lists_fast(
                        torch.nn.functional.normalize(first_features, dim=1),
                        torch.nn.functional.normalize(second_features, dim=1),
                        y_part, top_frac=top_frac, temperature=temperature,
                    )
                    loss = loss + weight * contrastive
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                (loss * len(x_part) / batch_lists).backward()
                train_sum += loss.detach().item() * len(x_part)
                train_lists += len(x_part)
            optimizer.step()
            optimizer_updates += 1
            batch_callback = getattr(args, "batch_callback", None)
            if batch_callback is not None:
                batch_callback(epoch + 1, optimizer_updates, train_sum / train_lists)
        model.eval()
        valid_sum, valid_lists = 0.0, 0
        with torch.no_grad():
            for x, y in valid_loader:
                for offset in range(0, len(x), micro_size):
                    x_part = x[offset:offset + micro_size].to(device)
                    y_part = y[offset:offset + micro_size].to(device).reshape(len(x_part), -1)
                    prediction = model(x_part.reshape(-1, x_part.shape[-1])).reshape(len(x_part), -1)
                    value = loss_fn(prediction, y_part)
                    if not torch.isfinite(value):
                        raise FloatingPointError("Non-finite offline validation loss")
                    valid_sum += value.item() * len(x_part)
                    valid_lists += len(x_part)
        valid_loss = valid_sum / valid_lists
        history.append(dict(epoch=epoch + 1, train_loss=train_sum / train_lists,
                            valid_loss=valid_loss, optimizer_updates=optimizer_updates))
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = deepcopy(model.state_dict())
        callback = getattr(args, "epoch_callback", None)
        if callback is not None:
            callback({"epoch": epoch + 1, "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "history": history,
                      "best_loss": best_loss, "best_model": best_state,
                      "optimizer_updates": optimizer_updates, "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                      "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
                      "loader_rng": train_loader.generator.get_state() if train_loader.generator is not None else None})
    if best_state is None:
        raise ValueError("At least one training epoch is required")
    model.load_state_dict(best_state)
    model.eval()
    model.tracer_training_history = history
    model.tracer_optimizer_config = dict(lr=float(args.lr),
                                           weight_decay=float(args.weight_decay),
                                           epochs=int(epochs), optimizer_updates=optimizer_updates)
    return history
