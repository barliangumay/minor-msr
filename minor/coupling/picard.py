"""Steady-state coupling by Picard (fixed-point) iteration."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from minor.core.fields import Field, Fields
from minor.core.module import PhysicsModule, State


@dataclass(frozen=True)
class SteadyResult:
    states: dict[str, State]
    fields: Fields
    iterations: int


def picard(
    modules: Mapping[str, PhysicsModule],
    guess: Fields,
    tolerance: float = 1e-6,
    relaxation: float = 1.0,
    max_iterations: int = 100,
) -> SteadyResult:
    """Solve the modules in order, each with the newest fields, until no field changes.

    `tolerance` is the largest relative change of any value between two iterations.
    """
    if not tolerance > 0:
        raise ValueError(f"tolerance must be > 0, got {tolerance}")
    if not 0 < relaxation <= 1:
        raise ValueError(f"relaxation must be in (0, 1], got {relaxation}")
    fields, states = dict(guess), {}
    for iteration in range(1, max_iterations + 1):
        change = 0.0
        for slot, module in modules.items():
            missing = module.inputs - fields.keys()
            if missing:
                raise ValueError(f"{slot} needs an initial guess for {sorted(missing)}")
            # optional inputs are passed once another module has produced them
            optional = getattr(module, "optional_inputs", frozenset()) & fields.keys()
            given = {name: fields[name] for name in module.inputs | optional}
            states[slot], produced = module.solve_steady(given)
            for name, new in produced.items():
                old = fields.get(name)
                if old is None:
                    change, fields[name] = np.inf, new
                    continue
                scale = np.maximum(np.abs(new.values), np.abs(old.values))
                step = np.abs(new.values - old.values)
                change = max(change, float(np.max(step / np.where(scale > 0, scale, 1))))
                values = old.values + relaxation * (new.values - old.values)
                fields[name] = Field(name, values, new.mesh, new.std)
        if change <= tolerance:
            return SteadyResult(states, fields, iteration)
    raise RuntimeError(
        f"Picard did not converge after {max_iterations} iterations, last change {change:.3g}"
    )
