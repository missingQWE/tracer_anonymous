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
    size = max(1, int(len(rows) * rho))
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
        flat = np.asarray(raw_x).reshape(len(raw_x), -1)
        changed = original.reshape(len(anchors), -1).astype(np.float64) + delta * scale
        changed = np.clip(changed, flat.min(0), flat.max(0))
        return changed.reshape(original.shape).astype(original.dtype)
    changed = np.clip(normalized[anchors] + delta, normalized.min(0), normalized.max(0))
    logits = (changed * scale + mean).reshape((len(anchors),) + tuple(metadata['encoded_shape']))
    decoded = np.pad(logits, ((0, 0), (0, 0), (1, 0))).argmax(-1)
    return decoded.astype(original.dtype)

def retention(scores, threshold, expected=128):
    values = np.asarray(scores).reshape(-1)
    if len(values) != expected or not np.isfinite(threshold):
        raise ValueError('Incorrect anchor count or nonfinite threshold')
    valid = np.isfinite(values)
    passed = valid & (values >= threshold)
    return dict(top_rho_retention=float(passed.sum()) / expected, retention_count=int(passed.sum()), retention_denominator=expected, invalid_count=int((~valid).sum()))
