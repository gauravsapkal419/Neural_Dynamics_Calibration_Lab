"""Summary statistics and the error between two sets of statistics."""
import numpy as np

STAT_NAMES = ["peak_freq_hz", "log_band_power", "mean_activity"]
SCALES = np.array([2.0, 0.5, 0.05])   # what counts as "close" for each statistic
SOLVED_AT = 1.0


def summary_stats(x, fs=1000.0, band=(2.0, 80.0)):
    x = np.asarray(x, float)
    mean = x.mean()
    d = x - mean
    spec = np.abs(np.fft.rfft(d * np.hanning(len(d)))) ** 2
    f = np.fft.rfftfreq(len(d), 1 / fs)
    m = (f >= band[0]) & (f <= band[1])
    peak = f[m][np.argmax(spec[m])]
    logp = np.log10(spec[m].sum() + 1e-12)
    return np.array([peak, logp, mean])


def error(stats, target):
    """Largest scaled difference across statistics. <= 1.0 means solved."""
    return float(np.max(np.abs(np.asarray(stats) - np.asarray(target)) / SCALES))


def param_distance(a, b, bounds, keys):
    """Mean normalised distance between two parameter sets (0 = identical)."""
    d = [abs(a[k] - b[k]) / (bounds[k][1] - bounds[k][0]) for k in keys]
    return float(np.mean(d))
