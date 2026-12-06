"""Create calibration tasks with a planted ground truth, and save/load them."""
import json
from pathlib import Path
import numpy as np
from .sims.wilson_cowan import BOUNDS, KEYS, simulate
from .scoring import summary_stats


def make_tasks(n=24, seed=123):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        true = {k: float(rng.uniform(*BOUNDS[k])) for k in KEYS}
        sim_seed = int(rng.integers(1, 10**6))
        target = summary_stats(simulate(true, seed=sim_seed)).tolist()
        tasks.append({"task_id": i, "true_params": true, "sim_seed": sim_seed, "target": target})
    return tasks


def save_tasks(tasks, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(tasks, indent=1))


def load_tasks(path):
    return json.loads(Path(path).read_text())
