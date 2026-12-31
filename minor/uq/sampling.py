"""Latin hypercube sampling and sensitivity by standardised regression coefficients."""

import numpy as np


def latin_hypercube(ranges: dict, samples: int, seed: int = 0) -> dict:
    """Uniform in each range {name: (low, high)}, one value in each of `samples` strata."""
    if samples < 2:
        raise ValueError(f"need at least 2 samples, got {samples}")
    generator = np.random.default_rng(seed)
    result = {}
    for name, (low, high) in ranges.items():
        if not low < high:
            raise ValueError(f"range of {name} must have low < high, got {low}, {high}")
        position = (generator.permutation(samples) + generator.random(samples)) / samples
        result[name] = low + (high - low) * position
    return result


def regression_coefficients(samples: dict, output) -> tuple[dict, float]:
    """{name: coefficient} of a linear fit of standardised values, and its R^2.

    With independent inputs and R^2 near 1 the squares are the shares of the variance.
    """
    y = np.asarray(output, dtype=float)
    if not y.std() > 0:
        raise ValueError("the output does not vary")
    x = np.stack([(v - v.mean()) / v.std() for v in samples.values()], axis=1)
    target = (y - y.mean()) / y.std()
    coefficients = np.linalg.lstsq(x, target, rcond=None)[0]
    r2 = 1 - ((target - x @ coefficients) ** 2).sum() / (target**2).sum()
    return dict(zip(samples, map(float, coefficients), strict=True)), float(r2)
