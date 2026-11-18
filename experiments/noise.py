"""Oracle-defined Top-rho anchors and exact fixed-direction perturbations."""

import numpy as np

NOISES = (0., .005, .01, .03, .05, .1, .2, .3)

def select_anchors(reference_rows, scores, seed, count=128, rho=0.2):
    rows = np.asarray(reference_rows)
    scores = np.asarray(scores).reshape(-1)
    if len(rows) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('All reference designs need finite scores from the same oracle')
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Reference designs must have unique row indices')
    size = max(1, int(round(len(rows) * rho)))
    if size < count:
        raise ValueError('Not enough top-rho reference designs')
    top = np.lexsort((rows, scores))[-size:]
    selected = np.random.RandomState(seed + 2000).choice(top, count, replace=False)
    return (rows[selected], float(scores[top].min()), scores[selected].copy())

def perturb(raw_x, normalized, mean, scale, metadata, anchors, noise, seed):
    original = np.asarray(raw_x)[anchors]
    if noise == 0:
        return original.copy()
    unit = np.random.RandomState(seed + 2001).standard_normal(normalized[anchors].shape).astype(np.float32)
    delta = np.float32(noise) * unit
    if metadata['space'] == 'continuous':
        changed = original.reshape(len(anchors), -1).astype(np.float64) + delta * scale
        return changed.reshape(original.shape).astype(original.dtype)
    changed = normalized[anchors] + delta
    logits = (changed * scale + mean).reshape((len(anchors),) + tuple(metadata['encoded_shape']))
    decoded = np.pad(logits, ((0, 0), (0, 0), (1, 0))).argmax(-1)
    return decoded.astype(original.dtype)

def cross_group_preservation(original, perturbed, rho=.2):
    original, perturbed = np.asarray(original).reshape(-1), np.asarray(perturbed).reshape(-1)
    if original.shape != perturbed.shape or not np.isfinite(original).all():
        raise ValueError('Expected matching original and perturbed oracle scores')
    top_count = max(1, int(round(len(original) * rho)))
    if top_count >= len(original):
        raise ValueError('Cross-group comparisons require a nonempty remaining group')
    order = np.lexsort((np.arange(len(original)), original))
    high, low = order[-top_count:], order[:-top_count]
    positives = np.concatenate([original[high], perturbed[high]])
    negatives = np.concatenate([original[low], perturbed[low]])
    valid = np.isfinite(positives[:, None]) & np.isfinite(negatives[None, :])
    preserved = valid & (positives[:, None] >= negatives[None, :])
    count, total = int(preserved.sum()), preserved.size
    return dict(cross_group_order_preservation=count / total,
                cross_group_order_preservation_percent=100. * count / total,
                cross_group_preserved_count=count, cross_group_pair_count=total,
                cross_group_invalid_pairs=int((~valid).sum()))


def retention(scores, threshold, expected=128):
    values = np.asarray(scores).reshape(-1)
    if len(values) != expected or not np.isfinite(threshold):
        raise ValueError('Incorrect anchor count or nonfinite threshold')
    valid = np.isfinite(values)
    passed = valid & (values >= threshold)
    return dict(top_rho_retention=float(passed.sum()) / expected, retention_count=int(passed.sum()), retention_denominator=expected, invalid_count=int((~valid).sum()))
