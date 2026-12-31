"""Coupled MSRE steady state on the R-Z grid."""

import tomllib
from importlib.resources import files

import numpy as np
import pytest

from minor.coupling.msre import solve_msre_coupled
from minor.data.loop import load_loop
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt

DATA = load_reactor("msre")
NR, NZ = 39, 59


@pytest.fixture(scope="module")
def zero_power():
    return solve_msre_coupled(NR, NZ, power=0.0)


@pytest.fixture(scope="module")
def at_power():
    return solve_msre_coupled(NR, NZ, power=1e7)


def test_circulation_loss_is_near_the_measured_one(zero_power):
    # MINOR is about 11 % high, 2 sigma: recorded in validation/msre_diffusion
    static = solve_msre_coupled(NR, NZ, power=0.0, moving_precursors=False)
    loss = (1 / zero_power.k - 1 / static.k) * 1e5
    # rod worth that held the MSRE critical after the pump had started, at 1200 gpm
    pump = tomllib.loads((files("minor.data") / "benchmarks" / "msre_pump.toml").read_text())
    plateau = np.array(pump["startup"]["reactivity"][-20:])
    sigma = np.mean(pump["startup"]["sigma"][-20:])
    assert loss == pytest.approx(plateau.mean() * 1e5, abs=3 * sigma * 1e5)


def test_outlet_temperature_closes_the_energy_balance(at_power):
    mass_flow = DATA["fuel_mass_flow_rate"].value
    rise = 1e7 / (mass_flow * load_salt("msre_fuel").heat_capacity(908.15))
    assert at_power.outlet_temperature - 908.15 == pytest.approx(rise, rel=1e-6)
    assert at_power.core_flow + at_power.bypass_flow == pytest.approx(at_power.total_flow)
    assert 0 < at_power.bypass_flow < 0.2 * at_power.total_flow


def test_heating_lowers_k_and_graphite_is_hotter_than_salt(zero_power, at_power):
    assert at_power.k < zero_power.k
    grid, z = at_power.grid, at_power.grid.y - 0.34267
    core = np.outer((z > 0) & (z < 1.66), grid.x < 0.65)  # inside the graphite
    assert (at_power.graphite_temperature[core] > at_power.salt_temperature[core]).all()
    assert (at_power.power * at_power.grid.volumes).sum() == pytest.approx(1e7)
    assert np.isfinite(at_power.delayed_source).all() and at_power.delayed_source.min() >= 0


@pytest.mark.parametrize("power", [-1.0, np.nan])
def test_bad_power_is_rejected(power):
    with pytest.raises(ValueError, match="power"):
        solve_msre_coupled(8, 12, power=power)


@pytest.mark.parametrize("nr, nz", [(39, 59), (50, 75)])
def test_without_a_stay_outside_every_precursor_decays_in_the_vessel(nr, nz):
    core = solve_msre_coupled(nr, nz, power=0.0, outside_time=0.0)
    decayed = (core.delayed_source * core.grid.volumes).sum() * core.k
    assert decayed / np.sum(DATA["delayed_fractions"].value) == pytest.approx(1.0, abs=2e-5)


def test_salt_volumes_are_those_of_the_loop_data(zero_power):
    parts = {p.name: p.volume for p in load_loop("msre").parts}
    volume = zero_power.salt_fraction * zero_power.grid.volumes
    z = zero_power.grid.y - 0.34267
    assert volume[z < 0].sum() == pytest.approx(parts["lower_plenum"], rel=0.05)
    assert volume[z > 1.66724].sum() == pytest.approx(parts["upper_plenum"], rel=0.05)
    circuit = volume.sum() + zero_power.outside_time * zero_power.total_flow
    assert circuit == pytest.approx(sum(parts.values()), rel=1e-12)


def test_a_longer_stay_outside_costs_more_reactivity():
    k = [solve_msre_coupled(39, 59, power=0.0, outside_time=t).k for t in (0.0, 4.5, 16.0)]
    assert k[0] - k[1] > 1e-5 and k[1] - k[2] > 1e-4


def test_a_mesh_without_a_downcomer_column_is_rejected():
    with pytest.raises(ValueError, match="nr"):
        solve_msre_coupled(8, 12, power=0.0)


def test_factors_scale_the_data_and_unknown_ones_are_rejected(at_power):
    same = solve_msre_coupled(NR, NZ, factors={"heat_capacity": 1.0})
    assert same.k == pytest.approx(at_power.k, rel=1e-12)
    more = solve_msre_coupled(NR, NZ, factors={"heat_capacity": 1.25})
    assert more.outlet_temperature - 908.15 == pytest.approx(
        (at_power.outlet_temperature - 908.15) / 1.25, rel=1e-9
    )
    fission = solve_msre_coupled(NR, NZ, power=0.0, factors={"production": 1.01})
    plain = solve_msre_coupled(NR, NZ, power=0.0)
    assert fission.k / plain.k == pytest.approx(1.01, rel=1e-4)
    with pytest.raises(ValueError, match="factor"):
        solve_msre_coupled(NR, NZ, factors={"colour": 2.0})


def test_one_percent_more_absorption_costs_about_one_percent_of_k():
    plain = solve_msre_coupled(NR, NZ, power=0.0)
    more = solve_msre_coupled(NR, NZ, power=0.0, factors={"absorption": 1.01})
    # k = production / (absorption + leakage): never more than 1 % for 1 % absorption
    assert 0.99 - 1e-3 < more.k / plain.k < 0.995
