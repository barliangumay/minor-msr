"""L0 and L1 coefficients generated from the R-Z (L2) solution."""

from importlib.resources import files
from pathlib import Path

import pytest

from minor.core.fields import Field, Mesh
from minor.coupling.coefficients import from_l2, reactor_text, temperature_weights
from minor.data.reactor import load_reactor, parse_reactor
from minor.neutronics.point_kinetics import PointKineticsDrift
from minor.neutronics.point_kinetics_1d import PointKinetics1D
from minor.steady import run_steady
from minor.thermal.loop_1d import Loop1D
from minor.thermal.lumped import LumpedLoop

CASES = Path(__file__).parents[1] / "minor" / "data" / "cases"


@pytest.fixture(scope="module")
def l2():
    return from_l2(39, 59)


def test_coefficients_and_power_shares(l2):
    assert -1e-4 < l2["fuel_temperature_coefficient"] < -5e-5
    assert -8e-5 < l2["graphite_temperature_coefficient"] < -3e-5
    shares = l2["fission_fraction"]
    assert sum(shares.values()) == pytest.approx(1.0)
    # ORNL-TM-730 table 3.3 gives 0.891 of the fissions in the core
    assert shares["core"] == pytest.approx(0.89, abs=0.05)
    assert min(shares.values()) > 0


def test_the_generated_reactor_file_loads(l2):
    text = reactor_text("msre", l2)
    data = parse_reactor(text)
    value = data["fuel_temperature_coefficient"]
    assert value.value == pytest.approx(l2["fuel_temperature_coefficient"], rel=1e-3)
    assert value.source == "L2" and "MINOR L2" in text
    base = load_reactor("msre")
    assert data["thermal_power"].value == base["thermal_power"].value
    assert load_reactor("msre_l2")["fuel_temperature_coefficient"].value == pytest.approx(
        l2["fuel_temperature_coefficient"], rel=0.02
    )


@pytest.mark.parametrize("case", ["msre_plant.toml", "msre_loop.toml"])
def test_the_generated_reactor_runs_at_both_levels(case, tmp_path):
    text = (CASES / case).read_text(encoding="utf-8").replace('"msre"', '"msre_l2"')
    path = tmp_path / case
    path.write_text(text, encoding="utf-8")
    power = run_steady(path).fields["power"].values
    assert power.sum() > 0


def test_kinetics_data_are_generated_too(l2):
    data = load_reactor("msre_l2")
    assert data["generation_time"].value == pytest.approx(l2["generation_time"], rel=0.02)
    assert data["generation_time"].source == "L2"
    assert data["delayed_fractions"].value == pytest.approx(l2["delayed_fractions"], rel=0.02)
    assert data["decay_constants"].value == pytest.approx(l2["decay_constants"], rel=1e-4)


def test_temperature_weights_match_the_parts_of_the_power_defect():
    w = temperature_weights(39, 59)
    # paper 1, section 3.2, table 13: the field gives 154 and 254 pcm, its mean times the coefficient 130 and 177
    assert w["fuel_temperature_weight"] == pytest.approx(154 / 130, rel=0.05)
    assert w["graphite_temperature_weight"] == pytest.approx(254 / 177, rel=0.05)
    for name in ("fuel", "graphite"):
        radial = w[f"{name}_temperature_radial_weight"]
        assert 1.0 < radial < 1.1 * w[f"{name}_temperature_weight"]


def _reactivity(module, fuel, graphite, inlet=None):
    """External reactivity that holds these temperatures steady."""
    mesh = Mesh("core", [1.0])
    given = {"fuel_temperature": fuel, "graphite_temperature": graphite}
    if inlet is not None:
        given["inlet_temperature"] = inlet
    fields = {name: Field(name, [value], mesh) for name, value in given.items()}
    return module.solve_steady(fields)[1]["reactivity"].values[0]


def test_l0_gives_the_power_defect_of_l2(tmp_path):
    text = (CASES.parents[2] / "cases/msre_l0.toml").read_text(encoding="utf-8")
    needed = []
    for power in (0.0, 1e7):
        path = tmp_path / f"{power:.0f}.toml"
        path.write_text(
            text.replace('"msre"', '"msre_l2"')
            + f"\n[neutronics.point_kinetics_drift]\npower = {power}\n",
            encoding="utf-8",
        )
        needed.append(run_steady(path).fields["reactivity"].values[0])
    assert (needed[1] - needed[0]) * 1e5 == pytest.approx(409, rel=0.1)


@pytest.mark.parametrize("module", [PointKineticsDrift, PointKinetics1D])
def test_a_uniform_temperature_change_is_not_weighted(module):
    kinetics = module("msre_l2")
    data = load_reactor("msre_l2")
    ref = data["core_inlet_temperature"].value
    inlet = ref + 10 if module is PointKineticsDrift else None
    change = _reactivity(kinetics, ref + 10, ref + 10, inlet) - _reactivity(kinetics, ref, ref)
    total = sum(data[f"{n}_temperature_coefficient"].value for n in ("fuel", "graphite"))
    assert change == pytest.approx(-10 * total)


def test_a_reactor_without_weights_uses_the_mean():
    kinetics = PointKineticsDrift("msre")
    data = load_reactor("msre")
    ref = data["core_inlet_temperature"].value
    change = _reactivity(kinetics, ref + 10, ref) - _reactivity(kinetics, ref, ref)
    assert change == pytest.approx(-10 * data["fuel_temperature_coefficient"].value)


def _cold_inlet(thermal, kinetics, steps=600, dt=0.1):
    """Lowest power over the design power after the inlet drops by 10 K, from steady state."""
    cold = load_reactor("msre_l2")["core_inlet_temperature"].value - 10
    mesh = Mesh("core", [1.0])
    heat = {"power": Field("power", [1e7], mesh)}
    held = {"inlet_temperature": Field("inlet_temperature", [cold + 10], mesh)}
    takes = thermal.optional_inputs
    state, temperatures = thermal.solve_steady(
        heat | {k: v for k, v in held.items() if k in takes}
    )
    inputs = temperatures | held
    core, _ = kinetics.solve_steady(inputs)
    held = {"inlet_temperature": Field("inlet_temperature", [cold], mesh)}
    if "inlet_temperature" not in takes:
        thermal.inlet = cold
    power, lowest = heat, 1.0
    for _ in range(steps):
        state, temperatures = thermal.advance(
            state, power | {k: v for k, v in held.items() if k in takes}, dt
        )
        core, out = kinetics.advance(core, temperatures | held, dt)
        power = {"power": out["power"]}
        lowest = min(lowest, out["power"].values[0] / 1e7)
    return lowest


@pytest.mark.parametrize("level", ["L0", "L1"])
def test_colder_salt_at_the_inlet_never_lowers_the_power(level):
    """The weights belong to the rise made by heat, not to a front of cold salt."""
    if level == "L0":
        pair = LumpedLoop("msre_l2"), PointKineticsDrift("msre_l2", power=1e7)
    else:
        pair = (
            Loop1D("msre_l2", inlet="prescribed"),
            PointKinetics1D("msre_l2", power=1e7),
        )
    assert _cold_inlet(*pair) > 0.999


def test_l1_gives_the_power_defect_of_l2(tmp_path):
    text = (CASES / "msre_loop.toml").read_text(encoding="utf-8").replace('"msre"', '"msre_l2"')
    text = text.replace('xenon = "two_region"\n', "")  # temperatures only
    needed = []
    for power in (0.0, 1e7):
        path = tmp_path / f"{power:.0f}.toml"
        path.write_text(
            text + f"\n[neutronics.point_kinetics_1d]\npower = {power}\n"
            '\n[thermal.loop_1d]\ninlet = "prescribed"\n',  # the design inlet at both powers
            encoding="utf-8",
        )
        needed.append(run_steady(path).fields["reactivity"].values[0])
    assert (needed[1] - needed[0]) * 1e5 == pytest.approx(409, rel=0.1)


@pytest.mark.parametrize("bad", [0.0, -1.422])
def test_a_weight_that_is_not_positive_is_refused(bad):
    text = (files("minor.data") / "reactors" / "msre_l2.toml").read_text(encoding="utf-8")
    weight = load_reactor("msre_l2").weight("graphite_temperature_weight")
    assert f"value = {weight}" in text
    with pytest.raises(ValueError, match="above 0"):
        parse_reactor(text.replace(f"value = {weight}", f"value = {bad}"))


@pytest.mark.parametrize("case", ["msre_plant.toml", "msre_loop.toml"])
def test_the_packaged_cases_use_the_computed_coefficients(case):
    assert 'reactor = "msre_l2"' in (CASES / case).read_text(encoding="utf-8")
