"""Run the MSRE pump start-up and coastdown benchmark with the L1 loop model.

    uv run python validation/msre_pump/run.py

The power is held, so the output is the control rod reactivity that keeps the reactor
critical while the flow follows the benchmark's table. Writes results.toml.
"""

import tomllib
from pathlib import Path

import numpy as np

from minor.core.fields import Field, Mesh
from minor.neutronics.point_kinetics_1d import PointKinetics1D

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "minor/data/benchmarks/msre_pump.toml"
# ENDF/B-VII.1 adjoint weighted data used by the benchmark authors (Elhareef et al.)
BENCHMARK_DELAYED = (
    (0.000225, 0.001249, 0.001170, 0.002671, 0.001093, 0.000468),
    (0.01334, 0.03274, 0.12078, 0.30282, 0.84966, 2.85376),
)


def _one(name, value):
    return Field(name, [value], Mesh("core", [1.0]))


def reactivity(test, cells=200, dt=0.1, max_substep=0.01, delayed=None, stop_after=None):
    """Rod reactivity at the measured times, from the steady state before the transient."""
    module = PointKinetics1D(
        "msre", cells=cells, power=10.0, hold_power=True, max_substep=max_substep
    )
    if delayed is not None:
        module.fractions, module.decay = (np.array(values) for values in delayed)
    times, fractions = np.array(test["flow_time"]), np.array(test["flow_fraction"])

    def inputs(time):
        flow = np.interp(time, times, fractions)
        if stop_after is not None and time > stop_after:
            flow = 0.0
        return {
            "fuel_temperature": _one("fuel_temperature", module.inlet),
            "graphite_temperature": _one("graphite_temperature", module.inlet),
            "flow_fraction": _one("flow_fraction", flow),
        }

    state, fields = module.solve_steady(inputs(0.0))
    computed = [fields["reactivity"].values[0]]
    steps = round(1 / dt)  # the measurements are 1 s apart
    for second in range(1, len(test["time"])):
        for step in range(steps):
            state, fields = module.advance(state, inputs(second - 1 + (step + 0.5) * dt), dt)
        computed.append(fields["reactivity"].values[0])
    return np.array(computed)


def run(**options):
    data = tomllib.loads(DATA.read_text())
    out = {"mean_error_pcm": {}, "bias_pcm": {}, "computed": {}}
    for name in ("startup", "coastdown"):
        used = {k: v for k, v in options.items() if k != "stop_after" or name == "coastdown"}
        computed = reactivity(data[name], **used)
        difference = (computed - np.array(data[name]["reactivity"])) * 1e5
        out["computed"][name] = computed
        out["mean_error_pcm"][name] = float(np.mean(np.abs(difference)))
        out["bias_pcm"][name] = float(np.mean(difference))
    return out


def main():
    variants = {
        "reference": {},
        "cells_100": {"cells": 100},
        "cells_400": {"cells": 400},
        "half_time_step": {"dt": 0.05, "max_substep": 0.005},
        "benchmark_delayed_data": {"delayed": BENCHMARK_DELAYED},
        "flow_stops_after_20_s": {"stop_after": 20.0},
    }
    lines = ["# Written by run.py. Mean absolute difference from the benchmark, pcm."]
    for label, options in variants.items():
        result = run(**options)
        head = "" if label == "reference" else f"{label}."
        for key in ("mean_error_pcm", "bias_pcm"):
            lines.append(f"\n[{head}{key}]")
            lines += [
                f"{name} = {value:.2f}"
                for name, value in result[key].items()
                if label != "flow_stops_after_20_s" or name == "coastdown"
            ]
        if label == "reference":
            lines.append("\n[reference.computed_pcm]  # every fourth measured time")
            for name, values in result["computed"].items():
                lines.append(f"{name} = [{', '.join(f'{v * 1e5:.1f}' for v in values[::4])}]")
    text = "\n".join(lines) + "\n"
    (HERE / "results.toml").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
