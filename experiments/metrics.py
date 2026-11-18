"""Paper-defined local-order, gradient-stability and pair diagnostics."""

import numpy as np
import torch
from scipy.stats import rankdata


def spearman_from_neighbors(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError('Expected matching [anchors,K] arrays')
    actual, predicted = rankdata(truth, axis=1), rankdata(prediction, axis=1)
    actual = actual - actual.mean(1, keepdims=True)
    predicted = predicted - predicted.mean(1, keepdims=True)
    denominator = np.linalg.norm(actual, axis=1) * np.linalg.norm(predicted, axis=1)
    values = np.divide((actual * predicted).sum(1), denominator,
                       out=np.full(len(truth), np.nan), where=denominator > 0)
    return dict(value=float(np.nanmean(values)) if np.isfinite(values).any() else None,
                per_anchor=values)


def gradient_stability(gradients, epsilon=1e-8):
    if gradients.ndim != 3 or gradients.shape[1] < 2:
        raise ValueError('Expected gradients [anchors,perturbations>=2,dimensions]')
    norms = gradients.norm(dim=-1)
    mean_gradient = gradients.mean(dim=1)
    direction = ((gradients * mean_gradient[:, None]).sum(-1) /
                 (norms * mean_gradient.norm(dim=-1)[:, None] + epsilon)).mean(1)
    magnitude = 1. - norms.std(1, unbiased=False) / (norms.mean(1) + epsilon)
    return dict(Sdir=float(direction.mean()), Smag=float(magnitude.mean()),
                directional=direction, magnitude=magnitude)

def lpra_from_neighbors(truth, prediction):
    """Eq. (41): all neighbor pairs count; ties are not reversals."""
    truth, prediction = (np.asarray(truth), np.asarray(prediction))
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError('Expected matching [anchors,K] arrays')
    if truth.shape[1] < 2 or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('LPRA needs at least two finite neighbor scores per anchor')
    i, j = np.triu_indices(truth.shape[1], 1)
    actual = truth[:, i] - truth[:, j]
    predicted = prediction[:, i] - prediction[:, j]
    valid = np.ones_like(actual, dtype=bool)
    correct = actual * predicted >= 0
    denominator = valid.sum(1)
    per_anchor = np.divide(correct.sum(1), denominator, out=np.full(len(truth), np.nan), where=denominator > 0)
    return dict(value=float(np.nanmean(per_anchor)) if (denominator > 0).any() else None, per_anchor=per_anchor, valid=valid, correct=correct, denominator=denominator, pair_i=i, pair_j=j)

def pair_transitions(evidence, decisions, oracle):
    n = len(oracle)
    i, j = torch.triu_indices(n, n, 1, device=evidence['q'].device)
    actual = torch.sign(oracle[i] - oracle[j])
    before = torch.sign(evidence['q'][i] - evidence['q'][j])
    valid = (actual != 0) & (before != 0)
    afters = {}
    for name, decision in decisions.items():
        hard = decision['hard'].to(torch.int32)
        sign_hard = torch.sign(hard[i] - hard[j])
        sign_score = torch.sign(decision['final'][i] - decision['final'][j])
        afters[name] = torch.where(sign_hard != 0, sign_hard, sign_score)
        valid &= afters[name] != 0
    result = {}
    for name, after in afters.items():
        a, b = (before[valid] == actual[valid], after[valid] == actual[valid])
        result[name] = {'C_to_C': int((a & b).sum()), 'C_to_W': int((a & ~b).sum()), 'W_to_C': int((~a & b).sum()), 'W_to_W': int((~a & ~b).sum()), 'denominator': int(valid.sum())}
        assert sum((result[name][key] for key in ['C_to_C', 'C_to_W', 'W_to_C', 'W_to_W'])) == int(valid.sum())
    return result
