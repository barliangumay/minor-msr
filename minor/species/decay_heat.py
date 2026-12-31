"""L0 decay heat: groups of stored energy, well mixed in the whole salt."""

import math

import numpy as np

from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import register
from minor.data.fission import load_fission_products
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt


class DecayHeat:
    """Split fission power into the part released at once and the heat of fission products.

    The steady state assumes a very long operation at that power.
    """

    inputs = frozenset({"power"})
    outputs = frozenset({"prompt_power", "decay_power"})

    def __init__(self, reactor: str | None = None, mesh=None):
        """`mesh` is the one cell of the core of a plant that has no reactor file."""
        groups = load_fission_products()["decay_heat"]
        self.mesh = mesh or core_mesh(load_reactor(reactor), load_salt("msre_fuel"))
        self.fraction = groups["fraction"]
        self.decay = groups["decay_constant"]

    def _result(self, power, stored):
        prompt = (1 - self.fraction.sum()) * power
        decay = np.atleast_1d(np.dot(self.decay, stored))
        return {"stored": stored}, {
            "prompt_power": Field("prompt_power", prompt, self.mesh),
            "decay_power": Field("decay_power", decay, self.mesh),
        }

    def solve_steady(self, inputs):
        power = inputs["power"].values
        return self._result(power, self.fraction * power / self.decay)

    def advance(self, state, inputs, dt):
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        power = inputs["power"].values
        stored = (state["stored"] + dt * self.fraction * power) / (1 + dt * self.decay)
        return self._result(power, stored)


class ConstantAfterheat:
    """Heat of fission products left from earlier operation, held constant over a run.

    For a test that starts after a history that is not known: the value is an assumption.
    """

    inputs = frozenset({"power"})
    outputs = frozenset({"decay_power"})

    def __init__(self, reactor: str, power: float):
        if not 0 <= power < math.inf:
            raise ValueError(f"afterheat must be finite and >= 0 W, got {power}")
        self.mesh = core_mesh(load_reactor(reactor), load_salt("msre_fuel"))
        self.power = float(power)

    def _result(self):
        return {}, {"decay_power": Field("decay_power", [self.power], self.mesh)}

    def solve_steady(self, inputs):
        return self._result()

    def advance(self, state, inputs, dt):
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        return self._result()


register("decay_heat", "groups", DecayHeat)
register("decay_heat", "constant", ConstantAfterheat)
