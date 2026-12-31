"""Uncertainty and sensitivity of the coupled MSRE at 10 MW. Writes results.toml.

    PYTHONPATH=. uv run python validation/uncertainty/run.py

Ranges are uniform. Only the salt density has an uncertainty in the sources of this repository;
the others are assumed, so the intervals show what those assumptions imply.
"""

from pathlib import Path

import numpy as np

from minor.coupling.msre import solve_msre_coupled
from minor.uq.sampling import latin_hypercube, regression_coefficients

HERE = Path(__file__).parent
SAMPLES, SEED = 200, 1
HALF_WIDTH = {  # relative
    "density": 0.01,  # salt file (ORNL-4865)
    "heat_capacity": 0.05,  # assumed
    "viscosity": 0.20,  # assumed: the correlation is borrowed from the coolant salt
    "conductance": 0.20,  # assumed
    "flow": 0.03,  # assumed
    "production": 0.005,  # assumed, stands for nuclear data
    "absorption": 0.005,  # assumed, stands for nuclear data
    "delayed_fraction": 0.05,  # assumed
}
RANGES = {name: (1 - h, 1 + h) for name, h in HALF_WIDTH.items()}
OUTPUTS = ("keff", "circulation_loss_pcm", "outlet_temperature_K", "max_graphite_temperature_K")


def model(factors: dict) -> list:
    moving = solve_msre_coupled(39, 59, factors=factors)
    static = solve_msre_coupled(39, 59, factors=factors, moving_precursors=False)
    return [
        moving.k, (1 / moving.k - 1 / static.k) * 1e5, moving.outlet_temperature,
        moving.graphite_temperature.max(),
    ]


def main():
    samples = latin_hypercube(RANGES, SAMPLES, SEED)
    values = np.array([
        model({name: float(v[i]) for name, v in samples.items()}) for i in range(SAMPLES)
    ])
    lines = [
        "# Written by run.py. interval_95: 2.5 and 97.5 % points. src: standardised regression",
        "# coefficients, listed from the largest down to 0.1.",
        f"samples = {SAMPLES}",
    ]
    for name, column in zip(OUTPUTS, values.T, strict=True):
        src, r2 = regression_coefficients(samples, column)
        low, high = np.percentile(column, [2.5, 97.5])
        leading = sorted((p for p in src if abs(src[p]) >= 0.1), key=lambda p: -abs(src[p]))
        lines += [
            f"\n[{name}]",
            f"mean = {column.mean():.6g}",
            f"interval_95 = [{low:.6g}, {high:.6g}]",
            f"r2 = {r2:.3f}",
            "src = {" + ", ".join(f"{p} = {src[p]:.2f}" for p in leading) + "}",
        ]
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
