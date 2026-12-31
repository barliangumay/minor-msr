"""Contract that every physics module satisfies."""

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from minor.core.fields import Fields

State = Mapping[str, np.ndarray]


class PhysicsModule(Protocol):
    inputs: frozenset[str]
    outputs: frozenset[str]

    def solve_steady(self, inputs: Fields) -> tuple[State, Fields]: ...

    def advance(self, state: State, inputs: Fields, dt: float) -> tuple[State, Fields]:
        """Advance one time step without modifying `state`, so the step can be repeated."""
        ...
