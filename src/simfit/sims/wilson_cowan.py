"""Wilson-Cowan model: one excitatory (E) and one inhibitory (I) population."""
import numpy as np

KEYS = ["w_ee", "w_ei", "w_ie", "w_ii", "drive", "tau_i", "noise"]
BOUNDS = {
    "w_ee": (5.0, 20.0),    # E -> E coupling
    "w_ei": (5.0, 20.0),    # I -> E (inhibition of E)
    "w_ie": (5.0, 20.0),    # E -> I coupling
    "w_ii": (0.0, 8.0),     # I -> I (inhibition of I)
    "drive": (0.0, 3.0),    # external input to E
    "tau_i": (4.0, 30.0),   # I time constant, ms
    "noise": (0.0, 0.1),    # noise strength
}
DT = 1.0      # ms
TAU_E = 8.0   # ms


def _sig(x, a=1.0, th=4.0):
    return 1.0 / (1.0 + np.exp(-a * (x - th)))


def check_params(p):
    for k in KEYS:
        lo, hi = BOUNDS[k]
        if k not in p or not (lo <= p[k] <= hi):
            raise ValueError(f"parameter {k}={p.get(k)} outside [{lo}, {hi}]")


def simulate(p, seed=0, T=4.0):
    """Return E-population activity sampled every 1 ms. Deterministic for a given seed."""
    check_params(p)
    n = int(T * 1000 / DT)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(n)
    E, I = 0.1, 0.1
    out = np.empty(n)
    for t in range(n):
        dE = (-E + _sig(p["w_ee"] * E - p["w_ei"] * I + p["drive"] * 4)) / TAU_E
        dI = (-I + _sig(p["w_ie"] * E - p["w_ii"] * I)) / p["tau_i"]
        E = min(max(E + DT * dE + p["noise"] * np.sqrt(DT) * xi[t] * 0.1, 0.0), 1.0)
        I = min(max(I + DT * dI, 0.0), 1.0)
        out[t] = E
    return out
