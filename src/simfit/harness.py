"""Runs one method on one task under a hard simulation budget and records everything."""
import numpy as np
from .sims.wilson_cowan import BOUNDS, KEYS, simulate
from .scoring import summary_stats, error, param_distance, SOLVED_AT


class BudgetExceeded(Exception):
    pass


class Objective:
    """Wraps the simulator. Every call costs 1 budget unit and is logged in the transcript."""

    def __init__(self, task, budget):
        self.task, self.budget = task, budget
        self.transcript = []

    def __call__(self, vec):
        if len(self.transcript) >= self.budget:
            raise BudgetExceeded
        p = {k: float(min(max(v, BOUNDS[k][0]), BOUNDS[k][1])) for k, v in zip(KEYS, vec)}
        e = error(summary_stats(simulate(p, seed=self.task["sim_seed"])), self.task["target"])
        self.transcript.append({"params": p, "error": e})
        return e


def run(method_fn, method_name, task, budget, seed=0):
    obj = Objective(task, budget)
    rng = np.random.default_rng(seed)
    try:
        method_fn(obj, BOUNDS, KEYS, budget, rng)
    except BudgetExceeded:
        pass
    tr = obj.transcript
    best = min(tr, key=lambda r: r["error"])
    curve = np.minimum.accumulate([r["error"] for r in tr]).tolist()
    return {
        "method": method_name, "task_id": task["task_id"], "seed": seed, "budget": budget,
        "n_sims": len(tr), "best_error": best["error"], "best_params": best["params"],
        "solved": best["error"] <= SOLVED_AT,
        "param_dist": param_distance(best["params"], task["true_params"], BOUNDS, KEYS),
        "curve": curve, "transcript": tr,
    }
