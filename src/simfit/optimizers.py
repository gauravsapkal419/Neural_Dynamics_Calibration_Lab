"""Search methods. Each has the signature f(objective, bounds, keys, budget, rng)."""
import numpy as np


def random_search(obj, bounds, keys, budget, rng):
    for _ in range(budget):
        obj([rng.uniform(*bounds[k]) for k in keys])


def nelder_mead(obj, bounds, keys, budget, rng):
    from scipy.optimize import minimize
    x0 = [rng.uniform(*bounds[k]) for k in keys]
    minimize(obj, x0, method="Nelder-Mead", options={"maxfev": budget, "xatol": 1e-3, "fatol": 1e-3})


def tpe(obj, bounds, keys, budget, rng):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(1e9)))
    study = optuna.create_study(sampler=sampler)
    def f(trial):
        return obj([trial.suggest_float(k, *bounds[k]) for k in keys])
    study.optimize(f, n_trials=budget)


def cma_es(obj, bounds, keys, budget, rng):
    import cma
    lo = np.array([bounds[k][0] for k in keys]); hi = np.array([bounds[k][1] for k in keys])
    to_p = lambda z: lo + np.clip(z, 0, 1) * (hi - lo)
    es = cma.CMAEvolutionStrategy(rng.uniform(0.2, 0.8, len(keys)), 0.3,
                                  {"seed": int(rng.integers(1, 10**6)), "verbose": -9, "bounds": [0, 1]})
    while True:
        zs = es.ask()
        es.tell(zs, [obj(to_p(z)) for z in zs])


METHODS = {"random": random_search, "nelder_mead": nelder_mead, "tpe": tpe, "cma_es": cma_es}
