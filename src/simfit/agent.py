"""LLM-agent slot (Day 2, optional). Replace `propose` with a real LLM call.

An agent sees the history [(params, error), ...] and returns the next parameter dict.
`heuristic_agent` is an offline stand-in: it perturbs the best point so far. It lets you
test the whole pipeline without any API key.
"""
import numpy as np


def heuristic_agent(history, bounds, keys, rng):
    if not history:
        return {k: rng.uniform(*bounds[k]) for k in keys}
    best = min(history, key=lambda h: h[1])[0]
    return {k: float(np.clip(best[k] + rng.normal(0, 0.1 * (bounds[k][1] - bounds[k][0])), *bounds[k])) for k in keys}


def make_agent_method(propose=heuristic_agent):
    def method(obj, bounds, keys, budget, rng):
        history = []
        for _ in range(budget):
            p = propose(history, bounds, keys, rng)
            history.append((p, obj([p[k] for k in keys])))
    return method
