"""Read the reference profiles and measure the distance to the mean of the participating codes."""

import re

import numpy as np


def read_profile(path):
    """Returns the positions (m) and {code: values}. `CNRS_SP1` and `CNRS-SP1` are the same."""
    lines = path.read_text(encoding="utf-8").splitlines()
    names = re.findall(r"([A-Za-z0-9_-]+) \(", lines[0])[1:]  # the first is the position
    data = np.array([line.split() for line in lines[1:] if line.strip()], dtype=float)
    codes = {name.replace("_", "-"): data[:, i + 1] for i, name in enumerate(names)}
    return data[:, 0], codes


def distance(x, ours_x, ours, reference, codes) -> tuple[float, float]:
    """d(MINOR) and the largest d(code), with d = mean |values - mean| / max |mean|."""
    used = np.array([reference[name] for name in codes])
    mean = used.mean(axis=0)
    scale = np.abs(mean).max()

    def d(values):
        return float(np.abs(values - mean).mean() / scale)

    return d(np.interp(x, ours_x, ours)), max(d(values) for values in used)
