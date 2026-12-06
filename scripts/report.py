"""Summarise results with bootstrap CIs and plot solve-rate and convergence."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from simfit.stats import bootstrap_ci

data = json.loads(Path("results/records.json").read_text())
by = defaultdict(list)
for r in data["records"]:
    by[r["method"]].append(r)

print(f"{'method':12s} {'solve rate':>10s}  95% CI          median best err   param dist")
for m, rs in by.items():
    rs = sorted(rs, key=lambda r: r["task_id"])
    mean, lo, hi = bootstrap_ci([float(r["solved"]) for r in rs])
    print(f"{m:12s} {mean:10.2f}  [{lo:.2f}, {hi:.2f}]   {np.median([r['best_error'] for r in rs]):10.2f}   {np.mean([r['param_dist'] for r in rs]):.3f}")

Path("figures").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
for m, rs in by.items():
    L = min(len(r["curve"]) for r in rs)
    ax.plot(np.median([r["curve"][:L] for r in rs], axis=0), label=m)
ax.set_yscale("log"); ax.set_xlabel("simulations used"); ax.set_ylabel("median best error"); ax.legend()
fig.tight_layout(); fig.savefig("figures/convergence.png", dpi=150)
print("saved figures/convergence.png")
