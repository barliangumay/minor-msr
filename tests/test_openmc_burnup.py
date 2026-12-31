"""The OpenMC side of the burnup of MINOR-SMR."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minor.adapters.openmc_msre import load_spec
from minor.adapters.openmc_smr import enriched
from minor.design.burnup import BARN, Rates, keff, start_salt

openmc = pytest.importorskip("openmc")
if "OPENMC_CROSS_SECTIONS" not in os.environ:
    pytest.skip("needs OPENMC_CROSS_SECTIONS", allow_module_level=True)

from minor.adapters.openmc_burnup import coefficients, model_of, transport, with_salt  # noqa: E402

DESIGN = {"salt_fraction": 0.35, "diameter": 300.0, "pitch": 1.5, "enrichment": 0.07}


def salt_of(model):
    return next(m for m in model.materials if m.name == "salt").get_nuclide_atom_densities()


def test_fresh_salt_is_that_of_the_design_model():
    spec = load_spec()
    before = salt_of(model_of(spec, DESIGN)[0])
    model, _ = model_of(spec, DESIGN)
    with_salt(model, start_salt(enriched(spec, 0.07), 12.0), 12.0)
    after = salt_of(model)
    assert set(after) == set(before)
    for name, density in before.items():
        assert after[name] == pytest.approx(density, rel=2e-3), name


def test_only_nuclides_that_matter_go_to_transport():
    spec = load_spec()
    salt = start_salt(enriched(spec, 0.07), 12.0) | {
        "Sm149": 1e22, "Nd143": 1e10, "Pu239": 1.0, "Cs140_m1": 1e25}
    micro = {("Sm149", "(n,gamma)"): 5e4 * BARN, ("Nd143", "(n,gamma)"): 300 * BARN,
             ("U238", "(n,gamma)"): 3 * BARN}
    rates = Rates(micro, micro, {}, 1.0, (1.0, 0.0))
    model, _ = model_of(spec, DESIGN)
    hot = with_salt(model, salt, 12.0, 0.9, rates).get_nuclide_atom_densities()
    assert "Sm149" in hot and "Pu239" in hot
    assert "Nd143" not in hot and "Cs140_m1" not in hot
    assert hot["Sm149"] == pytest.approx(0.9 * 1e22 / 12.0 * 1e-30)


@pytest.mark.skipif("OPENMC_CHAIN_FILE" not in os.environ, reason="needs OPENMC_CHAIN_FILE")
def test_small_run_gives_two_groups_in_the_right_order():
    spec = load_spec()
    salt = start_salt(enriched(spec, 0.07), 12.0)
    found = transport(spec, DESIGN, salt, 12.0, os.environ["OPENMC_CHAIN_FILE"],
                      ["U235", "U238", "Li6", "F19"], particles=500, batches=12, inactive=4, seed=1)
    rates = found["rates"]
    fission = ("U235", "fission")
    assert 200 * BARN < rates.thermal[fission] < 500 * BARN
    assert 5 * BARN < rates.epithermal[fission] < 60 * BARN
    capture = ("U238", "(n,gamma)")  # about 2 b at thermal energy, resonances above
    assert 1 * BARN < rates.thermal[capture] < 3 * BARN < rates.epithermal[capture]
    assert rates.thermal["Li6", "(n,t)"] > 10 * rates.epithermal["Li6", "(n,t)"]
    assert keff(salt, rates) == pytest.approx(found["keff"], rel=1e-9)
    assert rates.ratio(salt) == pytest.approx(found["thermal_flux_ratio"], rel=1e-9)
    assert 2.3 < rates.nu["U235"] < 2.6
    # what the salt does not take: tallied, and as the balance needs it for this keff
    lost = rates.neutrons(salt)[2]
    assert lost > 0 and found["outside_tallied"] > 0


def test_coefficients_are_negative_if_heat_lowers_keff(monkeypatch):
    found = iter([(1.05, 0.001), (1.04, 0.001), (1.02, 0.002)])

    class Result:
        def __init__(self, _):
            value, error = next(found)
            self.keff = SimpleNamespace(nominal_value=value, std_dev=error)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(openmc, "StatePoint", Result)
    monkeypatch.setattr(openmc.Model, "run", lambda *_, **__: None)
    spec = load_spec()
    out = coefficients(spec, DESIGN, start_salt(enriched(spec, 0.07), 12.0), 12.0, None, change=200.0)
    assert out["salt_coefficient"] == pytest.approx((1 / 1.05 - 1 / 1.04) / 200)
    assert out["total_coefficient"] == pytest.approx((1 / 1.05 - 1 / 1.02) / 200)
    assert out["salt_coefficient_sigma"] == pytest.approx(
        np.hypot(0.001 / 1.05**2, 0.001 / 1.04**2) / 200)


def test_scaled_solver_keeps_the_feed():
    """The solver of the check with OpenMC alone, on a system that defeats the unscaled one."""
    def load(path):
        path = Path(__file__).parents[1] / "studies" / path
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    if "OPENMC_CHAIN_FILE" not in os.environ:
        pytest.skip("needs OPENMC_CHAIN_FILE")
    check, example = load("minor_smr_burnup/check.py"), load("openmc_rounding/reproduce.py")
    matrix, start, at = example.system()
    burnt = check.scaled(matrix, start, example.BURNT * example.YEAR)
    burnt[-1] = 1.0
    t, loss = 0.05 * example.YEAR, -matrix[at, at]
    exact = burnt[at] * np.exp(-loss * t) - example.FEED["U238"] * np.expm1(-loss * t) / loss
    found = check.scaled(matrix, burnt, t)
    assert found[-1] == pytest.approx(1.0, rel=1e-9)
    assert found[at] == pytest.approx(exact, rel=1e-6)
