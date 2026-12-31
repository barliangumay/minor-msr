import numpy as np
import pytest

from minor.core.fields import Field, Mesh
from minor.testing import check_module_contract
from tests.dummies import ConstantPower, ConstantPowerDensity, HeatedSalt


def power(value):
    return {"power": Field("power", np.array([value]), Mesh("core", np.array([1.0])))}


def test_good_modules_pass():
    check_module_contract(ConstantPower(1e6), {})
    check_module_contract(ConstantPowerDensity(1e6), {})
    check_module_contract(HeatedSalt(1e-5), power(1e6))


class MutatesState(HeatedSalt):
    def advance(self, state, inputs, dt):
        state["T"][:] += 1.0
        return state, self.solve_steady(inputs)[1]


class WrongOutputs(HeatedSalt):
    outputs = frozenset({"graphite_temperature"})


class DriftsFromSteady(HeatedSalt):
    def advance(self, state, inputs, dt):
        new = {"T": state["T"] + 1.0}
        field = Field("fuel_temperature", new["T"], Mesh("core", np.array([1.0])))
        return new, {"fuel_temperature": field}


class Unrepeatable(HeatedSalt):
    calls = 0

    def advance(self, state, inputs, dt):
        type(self).calls += 1
        new = {"T": state["T"] + self.calls}
        field = Field("fuel_temperature", new["T"], Mesh("core", np.array([1.0])))
        return new, {"fuel_temperature": field}


@pytest.mark.parametrize(
    "cls, reason",
    [
        (MutatesState, "mutated"),
        (WrongOutputs, "outputs"),
        (DriftsFromSteady, "steady"),
        (Unrepeatable, "repeatable"),
    ],
)
def test_bad_modules_fail(cls, reason):
    with pytest.raises(AssertionError, match=reason):
        check_module_contract(cls(1e-5), power(1e6))


MESH = Mesh("core", np.array([1.0]))


class WrongFieldName(HeatedSalt):
    def _fields(self, temperature):
        return {"fuel_temperature": Field("graphite_temperature", temperature, MESH)}


class MeshChanges(HeatedSalt):
    def advance(self, state, inputs, dt):
        new, fields = super().advance(state, inputs, dt)
        mesh = Mesh("core", np.array([2.0]))
        return new, {
            "fuel_temperature": Field("fuel_temperature", fields["fuel_temperature"].values, mesh)
        }


class DropsInput(HeatedSalt):
    def advance(self, state, inputs, dt):
        result = super().advance(state, inputs, dt)
        inputs.pop("power", None)
        return result


class ReadsUndeclared(HeatedSalt):
    def solve_steady(self, inputs):
        inputs["reactivity"]
        return super().solve_steady(inputs)


@pytest.mark.parametrize(
    "cls, reason",
    [
        (WrongFieldName, "named"),
        (MeshChanges, "steady"),
        (DropsInput, "inputs"),
        (ReadsUndeclared, "declared"),
    ],
)
def test_contract_holes_closed(cls, reason):
    extra = Field("reactivity", np.array([0.0]), MESH)
    with pytest.raises(AssertionError, match=reason):
        check_module_contract(cls(1e-5), {**power(1e6), "reactivity": extra})


class TinyDrift(HeatedSalt):
    """Zero steady state; a time step leaves round-off error."""

    def solve_steady(self, inputs):
        return {"T": np.zeros(1)}, self._fields(np.zeros(1))

    def advance(self, state, inputs, dt):
        new = state["T"] * 0.5 + 1e-18
        return {"T": new}, self._fields(new)


def test_roundoff_around_zero_passes():
    check_module_contract(TinyDrift(1e-5), power(1e6))
