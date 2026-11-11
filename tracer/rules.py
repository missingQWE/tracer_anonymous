import torch
from .fuzzy import _trimf, _trapmf, fuzzy_trust_score

RULES = [('high', 'good', 'stable', 0.95), ('high', 'ok', 'stable', 0.86), ('high', 'good', 'normal', 0.82), ('mid', 'good', 'stable', 0.74), ('mid', 'ok', 'normal', 0.58), ('high', 'poor', None, 0.46), ('high', None, 'unstable', 0.38), ('mid', 'poor', None, 0.34), ('low', 'good', None, 0.32), ('low', None, 'unstable', 0.16)]

def projected_trust(evidence, dims):
    memberships = {}
    labels = {'q': ('low', 'mid', 'high'), 'f': ('poor', 'ok', 'good'), 's': ('unstable', 'normal', 'stable')}
    for dimension in dims:
        value = evidence[dimension]
        low, mid, high = labels[dimension]
        memberships[dimension] = {low: _trapmf(value, 0.0, 0.0, 0.2, 0.45), mid: _trimf(value, 0.2, 0.5, 0.8), high: _trapmf(value, 0.55, 0.75, 1.0, 1.0)}
    merged = {}
    for q, f, s, weight in RULES:
        terms = dict(q=q, f=f, s=s)
        key = tuple(((name, terms[name]) for name in dims if terms[name] is not None))
        merged.setdefault(key, []).append(weight)
    numerator = torch.zeros_like(evidence['q'])
    denominator = torch.zeros_like(numerator)
    for terms, weights in merged.items():
        activation = torch.ones_like(numerator)
        for dimension, name in terms:
            activation = torch.minimum(activation, memberships[dimension][name])
        numerator += activation * (sum(weights) / len(weights))
        denominator += activation
    q = memberships['q']
    fallback = 0.15 * q['low'] + 0.5 * q['mid'] + 0.85 * q['high']
    return torch.where(denominator > 1e-08, numerator / denominator.clamp_min(1e-08), fallback).clamp(0, 1)

@torch.no_grad()
def rerank(evidence, dims, keep=128):
    q = evidence['q']
    if dims == 'q':
        trust, final, hard = (q, q, torch.ones_like(q, dtype=torch.bool))
    else:
        trust = fuzzy_trust_score(q, evidence['f'], evidence['s']) if dims == 'qfs' else projected_trust(evidence, dims)
        parts = [evidence[name] for name in dims if name != 'q']
        gate = torch.stack(parts).prod(0).clamp_min(0).pow(1.0 / len(parts))
        final = (0.4 * q + 0.6 * trust) * (0.25 + 0.75 * gate)
        hard = trust >= 0.28
        if 'f' in dims:
            hard &= evidence['f'] >= 0.55
        if 's' in dims:
            hard &= evidence['s'] >= 0.6
    order = torch.argsort(final, descending=True)
    order = torch.cat([order[hard[order]], order[~hard[order]]])
    return {'selected': order[:keep], 'order': order, 'final': final, 'hard': hard, 'trust': trust}
