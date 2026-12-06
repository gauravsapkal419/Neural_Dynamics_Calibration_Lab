"""Run every method on every task. Usage: python scripts/run_benchmark.py [budget] [n_tasks]"""
import json, sys
from pathlib import Path
from simfit.tasks import load_tasks
from simfit.harness import run
from simfit.optimizers import METHODS
from simfit.agent import make_agent_method
from simfit.runcard import make_runcard

budget = int(sys.argv[1]) if len(sys.argv) > 1 else 60
n_tasks = int(sys.argv[2]) if len(sys.argv) > 2 else 24
tasks = load_tasks("tasks/tasks_v1.json")[:n_tasks]
methods = dict(METHODS); methods["agent_stub"] = make_agent_method()

records = []
for name, fn in methods.items():
    for t in tasks:
        try:
            records.append(run(fn, name, t, budget, seed=t["task_id"]))
        except ImportError as e:
            print(f"skipping {name}: {e}"); break
    print("done", name)

Path("results").mkdir(exist_ok=True)
Path("results/records.json").write_text(json.dumps({"runcard": make_runcard(budget=budget, n_tasks=len(tasks)), "records": records}))
print("saved results/records.json")
