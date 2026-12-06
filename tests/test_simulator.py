import numpy as np, pytest
from simfit.sims.wilson_cowan import simulate, BOUNDS, KEYS

MID = {k: sum(BOUNDS[k]) / 2 for k in KEYS}

def test_same_seed_same_output():
    assert np.array_equal(simulate(MID, 1, T=1), simulate(MID, 1, T=1))

def test_different_seed_differs():
    assert not np.array_equal(simulate(MID, 1, T=1), simulate(MID, 2, T=1))

def test_length_and_range():
    x = simulate(MID, 0, T=1)
    assert len(x) == 1000 and x.min() >= 0 and x.max() <= 1

def test_out_of_bounds_rejected():
    with pytest.raises(ValueError):
        simulate({**MID, "drive": 99})
