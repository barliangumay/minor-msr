import numpy as np
import pytest

from minor.core.fields import Field
from minor.coupling.plant import Plant, first_guess, msre_kinetics, msre_thermal
from minor.neutronics.point_kinetics_1d import PointKinetics1D
from minor.testing import check_module_contract
from minor.thermal.loop_1d import Loop1D


def loss(kinetics, fields, share):
    flows = Field("pipe_flow_rate", share * fields["pipe_flow_rate"].values, fields["pipe_flow_rate"].mesh)
    return kinetics.solve_steady(fields | {"pipe_flow_rate": flows})[1]["reactivity"].values[0]


def test_delayed_neutrons_lost_as_in_the_line_model():
    thermal = msre_thermal()
    kinetics = msre_kinetics(thermal.fuel, thermal.core)
    fields = first_guess(thermal, 1e7)
    check_module_contract(kinetics, fields, dt=0.5)
    old = PointKinetics1D("msre")
    parts = [old.solve_steady({
        "fuel_temperature": Field("fuel_temperature", np.full(old.mesh.volumes.size, 900.0), old.mesh),
        "graphite_temperature": Field("graphite_temperature", [900.0], old.power_mesh),
        "flow_fraction": Field("flow_fraction", [share], old.power_mesh)})[1]["reactivity"].values[0]
        for share in (1.0, 0.0)]
    still = loss(kinetics, fields, 0.0)
    assert loss(kinetics, fields, 1.0) - still == pytest.approx(parts[0] - parts[1], abs=2e-5)
    # salt at rest loses nothing: only the feedback is left
    assert still + kinetics._feedback(fields) == pytest.approx(0, abs=1e-12)


def test_the_steady_plant_stays_and_a_pump_trip_brings_neutrons_back():
    thermal = msre_thermal(cells=100)
    plant = Plant({"thermal": thermal, "neutronics": msre_kinetics(thermal.fuel, thermal.core)},
                  first_guess(thermal, 1e7))
    for _ in range(20):
        plant.step(5.0)
    assert plant.fields["power"].values[0] == pytest.approx(1e7, rel=1e-6)
    old = Plant({"thermal": Loop1D("msre", cells=100), "neutronics": PointKinetics1D("msre", cells=100)},
                first_guess(thermal, 1e7) | first_line_guess())
    powers = []
    for _ in range(50):
        plant.step(0.5, pump_drive=0.0)
        share = plant.fields["mass_flow_rate"].values[0] / 169.747
        old.step(0.5, flow_fraction=share)
        powers.append([p.fields["power"].values[0] for p in (plant, old)])
    powers = np.array(powers) / 1e7
    assert share < 0.35
    assert powers[-1, 0] < 0.9 < 1.02 < powers[:, 0].max()  # neutrons come back, then the core heats
    assert np.max(np.abs(powers[:, 0] - powers[:, 1])) < 0.01


def first_line_guess():
    """For the modules that know one line of pipe only."""
    old = Loop1D("msre", cells=100)
    power = Field("power", [1e7], old.flow_mesh)
    return {"power": power} | old.solve_steady({"power": power})[1]
