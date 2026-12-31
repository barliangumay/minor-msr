import warnings
from importlib.resources import files

import numpy as np
import pytest

from minor.data.salt import SaltRangeWarning, load_salt, parse_salt


def test_trends_are_physical():
    s = load_salt("msre_fuel")
    T = np.array([880.0, 920.0])
    rho, mu = s.density(T), s.viscosity(T)
    assert rho[1] < rho[0] and mu[1] < mu[0]
    assert np.all(rho > 1500) and np.all(rho < 3500)


def test_reproduces_source_value():
    s = load_salt("msre_fuel")
    # ORNL-4865 p. 8: 139.9 lb/ft3 at 650 C, precision 1%
    assert s.density(923.15) == pytest.approx(139.9 * 16.018463, rel=0.01)
    # ORNL-TM-728 p. 8, partially enriched uranium fuel column, at 1200 F
    T = (1200 - 32) / 1.8 + 273.15
    assert s.heat_capacity(T) == pytest.approx(0.47 * 4186.8, rel=0.001)
    assert s.viscosity(T) == pytest.approx(20 * 0.45359237 / 0.3048 / 3600, rel=0.001)
    assert s.liquidus == pytest.approx(707.15)


def test_output_matches_input_shape():
    s = load_salt("msre_fuel")
    assert isinstance(s.heat_capacity(900.0), float)
    assert s.conductivity(np.full((2, 3), 900.0)).shape == (2, 3)


def test_in_range_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_salt("msre_fuel").density(900.0)


def test_out_of_range_warns_but_computes():
    s = load_salt("msre_fuel")
    with pytest.warns(SaltRangeWarning, match="density"):
        assert s.density(3000.0) != 0


@pytest.mark.parametrize("bad", [0.0, -5.0, np.nan])
def test_unphysical_temperature_rejected(bad):
    with pytest.raises(ValueError, match="temperature"):
        load_salt("msre_fuel").density(bad)


@pytest.mark.parametrize(
    "old, new",
    [
        ('form = "arrhenius"', 'form = "cubic"'),
        ('unit = "Pa s"', 'unit = "cP"'),
        ('source = "TM-728, p. 8"', 'source = "lain"'),
    ],
)
def test_broken_property_rejected(old, new):
    text = (files("minor.data") / "salts" / "msre_fuel.toml").read_text()
    head, _, tail = text.partition("[viscosity]")
    assert old in tail
    with pytest.raises(ValueError, match="viscosity"):
        parse_salt(head + "[viscosity]" + tail.replace(old, new, 1))


@pytest.mark.parametrize(
    "old, new",
    [
        ('unit = "K"', 'unit = "C"'),
        ('unit = "K"\n', ""),
    ],
)
def test_liquidus_unit_checked(old, new):
    text = (files("minor.data") / "salts" / "msre_fuel.toml").read_text(encoding="utf-8")
    assert old in text
    with pytest.raises(ValueError, match="liquidus"):
        parse_salt(text.replace(old, new, 1))


@pytest.mark.parametrize(
    "old, new",
    [
        ("T_max = 973.15", "T_max = 700.0"),
        ("b = -0.513", "b = [-0.513, 1.0]"),
        ("uncertainty = 0.01", "uncertainty = -0.01"),
    ],
)
def test_bad_density_values_rejected(old, new):
    text = (files("minor.data") / "salts" / "msre_fuel.toml").read_text(encoding="utf-8")
    head, _, tail = text.partition("[density]")
    assert old in tail
    with pytest.raises(ValueError, match="density"):
        parse_salt(head + "[density]" + tail.replace(old, new, 1))
