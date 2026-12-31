"""Run a transient from the steady state of a configuration file."""

import math
from pathlib import Path

import numpy as np

from minor.core.config import load_config
from minor.core.fields import Field
from minor.core.registry import build_modules
from minor.coupling.picard import picard
from minor.steady import run_steady

# (relaxation, iterations). At L1 a long step with strong feedback overshoots from one
# iteration to the next; taking part of each change then converges.
L0_ATTEMPTS = ((1.0, 100),)
L1_ATTEMPTS = ((1.0, 30), (0.5, 100), (0.2, 200))


class _Step:
    """One module over one time step, always from the same old state, so Picard can repeat it."""

    def __init__(self, module, state, extra, dt):
        self.module, self.state, self.extra, self.dt = module, state, extra, dt
        self.inputs, self.outputs = module.inputs, module.outputs
        self.optional_inputs = getattr(module, "optional_inputs", frozenset())

    def solve_steady(self, inputs):
        return self.module.advance(self.state, {**inputs, **self.extra}, self.dt)


class Simulation:
    """A transient that is advanced one time step at a time, from the steady state."""

    def __init__(self, path: Path, modules=None):
        config = load_config(path)
        self.modules = build_modules(config) if modules is None else modules
        start = run_steady(path, self.modules)
        self.states, self.fields = start.states, dict(start.fields)
        self.tolerance = config.coupling.get("tolerance", 1e-6)
        self.time = 0.0

    def has(self, field: str) -> bool:
        """Whether a module reads this optional field."""
        return any(field in getattr(m, "optional_inputs", ()) for m in self.modules.values())

    def step(self, dt: float, time: float | None = None, **disturbances: float):
        """Advance by `dt` with disturbances named as fields. A failed step changes nothing."""
        time = self.time + dt if time is None else time
        mesh = self.fields["power"].mesh
        extra = {name: Field(name, [value], mesh) for name, value in disturbances.items()}
        steps = {
            slot: _Step(module, self.states[slot], extra, dt)
            for slot, module in self.modules.items()
        }
        loop = any(getattr(m, "level", None) == "L1" for m in self.modules.values())
        attempts = L1_ATTEMPTS if loop else L0_ATTEMPTS
        for attempt in attempts:
            try:
                result = picard(steps, self.fields, self.tolerance, *attempt)
                break
            except RuntimeError as error:
                if attempt == attempts[-1]:
                    raise RuntimeError(f"at t = {time:g} s with dt = {dt:g} s: {error}") from error
        self.states, self.fields, self.time = result.states, dict(result.fields), time


def run_transient(
    path: Path,
    duration: float,
    dt: float,
    reactivity=None,
    modules=None,
    flow=None,
    sink=None,
    pump=None,
):
    """Return arrays over time of every field the modules produce.

    A field with one value gives shape (steps,), a profile gives (steps, cells).

    Disturbances are functions of time, evaluated at the end of each step:
    `reactivity` is inserted on top of the value that held the steady state, `flow` is the
    fraction of full pump flow and `sink` the fraction of the full heat sink. Where the flow
    follows from the momentum balance, give the pump speed `pump` instead of `flow`.
    """
    if not (0 < dt <= duration < math.inf):
        raise ValueError(f"time step must be in (0, duration] s with a finite duration, got {dt}")
    count = round(duration / dt)
    if not math.isclose(count * dt, duration, rel_tol=1e-9):
        raise ValueError(f"duration {duration} s is not a whole number of time step {dt} s")
    given = {
        "inserted_reactivity": reactivity,
        "flow_fraction": flow,
        "sink_fraction": sink,
        "pump_fraction": pump,
    }
    disturbances = {name: function for name, function in given.items() if function is not None}
    simulation = Simulation(path, modules)
    if sink is not None and not simulation.has("sink_fraction"):
        raise ValueError(
            f"{path}: no module has a heat sink to change, use lumped_plant or loop_1d"
        )
    if flow is not None and simulation.has("pump_fraction"):
        raise ValueError(f"{path}: the flow is computed here, change it with pump, not flow")
    if pump is not None and not simulation.has("pump_fraction"):
        raise ValueError(f'{path}: no module has a pump, set flow = "momentum" or use flow')
    times = [0.0]
    series = {name: [field.values] for name, field in simulation.fields.items()}
    for index in range(1, count + 1):
        time = index * dt
        now = {name: function(time) for name, function in disturbances.items()}
        simulation.step(dt, time=time, **now)
        times.append(time)
        for name, values in series.items():
            values.append(simulation.fields[name].values)
    arrays = {name: np.array(values) for name, values in series.items()}
    arrays = {name: a[:, 0] if a.shape[1] == 1 else a for name, a in arrays.items()}
    return {"time": np.array(times), **arrays}
