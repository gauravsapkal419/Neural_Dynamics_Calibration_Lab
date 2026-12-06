"""Day 1 warm-up: one target, random search, plot. Works as a script or notebook cell."""
import numpy as np, matplotlib.pyplot as plt
from simfit.tasks import make_tasks
from simfit.harness import run
from simfit.optimizers import random_search
from simfit.sims.wilson_cowan import simulate

task = make_tasks(1, seed=7)[0]
res = run(random_search, "random", task, 60)
print("best error:", round(res["best_error"], 2), "| solved:", res["solved"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(simulate(task["true_params"], task["sim_seed"])[:1000], label="target")
ax[0].plot(simulate(res["best_params"], task["sim_seed"])[:1000], label="best attempt"); ax[0].legend()
ax[1].plot(res["curve"]); ax[1].set_xlabel("simulations used"); ax[1].set_ylabel("best error so far")
plt.tight_layout(); plt.show()
