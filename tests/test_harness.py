import numpy as np
from simfit.tasks import make_tasks
from simfit.harness import run
from simfit.optimizers import random_search, nelder_mead
from simfit.replay import replay_record
from simfit.scoring import error

def test_error_zero_for_identical():
    assert error([1, 2, 3], [1, 2, 3]) == 0

def test_budget_is_enforced():
    t = make_tasks(1, seed=1)[0]
    assert run(nelder_mead, "nm", t, 15)["n_sims"] <= 15
    assert run(random_search, "r", t, 10)["n_sims"] == 10

def test_true_params_score_zero():
    from simfit.harness import Objective
    from simfit.sims.wilson_cowan import KEYS
    t = make_tasks(1, seed=1)[0]
    assert Objective(t, 5)([t["true_params"][k] for k in KEYS]) < 1e-9

def test_replay_reproduces():
    t = make_tasks(1, seed=2)[0]
    r = run(random_search, "r", t, 8)
    assert abs(replay_record(r, t) - r["best_error"]) < 1e-9
