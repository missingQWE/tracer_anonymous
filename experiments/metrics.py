"""Tie-aware local and candidate-pair ranking diagnostics."""

import numpy as np
import torch

def lpra_from_neighbors(truth, prediction):
    """All pairs AMONG K neighbors; macro average over valid anchors.

    This matches kan_local_ranking_diag.local_pairwise_ranking_accuracy and
    diagnose. The anchor is excluded from its own neighbor set.
    """
    truth, prediction = (np.asarray(truth), np.asarray(prediction))
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError('Expected matching [anchors,K] arrays')
    i, j = np.triu_indices(truth.shape[1], 1)
    actual = truth[:, i] - truth[:, j]
    predicted = prediction[:, i] - prediction[:, j]
    valid = actual != 0
    correct = (actual * predicted > 0) & valid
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
