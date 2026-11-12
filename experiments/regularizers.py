"""Offline-only regularizer objectives for the controlled KAN comparison."""

import torch
import torch.nn.functional as F


def install_dropout(model, probability):
    def hook(module, inputs):
        return (F.dropout(inputs[0], p=probability, training=model.training),) + inputs[1:]
    return model.act_fun[-1].register_forward_pre_hook(hook)


def auxiliary(method, coefficient, noise=.01, temperature=.1):
    def objective(model, flat, y, prediction, features):
        second = model(flat + noise * torch.randn_like(flat))
        if method == "consistency":
            return coefficient * F.mse_loss(prediction, second.reshape_as(prediction))
        if method != "infonce":
            raise ValueError(method)
        batch, length = y.shape
        first = F.normalize(features, dim=-1).reshape(batch, length, -1)
        second_features = F.normalize(model.acts[-2], dim=-1).reshape(batch, length, -1)
        z = torch.cat([first, second_features], 1)
        logits = z @ z.transpose(1, 2) / temperature
        mask = torch.eye(length * 2, dtype=torch.bool, device=z.device)[None]
        logits = logits.masked_fill(mask, -torch.inf)
        labels = (torch.arange(length * 2, device=z.device) + length) % (length * 2)
        return coefficient * F.cross_entropy(logits.reshape(-1, length * 2), labels.repeat(batch))
    return objective
