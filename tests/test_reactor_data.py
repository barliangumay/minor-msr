import re
from importlib.resources import files

import pytest

from minor.data.reactor import REQUIRED_UNITS, load_reactor, parse_reactor


def test_msre_is_complete_and_sourced():
    r = load_reactor("msre")
    assert set(REQUIRED_UNITS) <= set(r.quantities)
    for name, q in r.quantities.items():
        assert q.source.split(",")[0] in r.sources, name


def test_msre_is_self_consistent():
    r = load_reactor("msre")

    def q(name):
        return r[name].value

    assert len(q("delayed_fractions")) == len(q("decay_constants")) == 6
    flow = q("fuel_mass_flow_rate")
    assert q("fuel_mass_core") / flow == pytest.approx(q("core_residence_time"), rel=0.1)
    assert q("fuel_mass_loop") / flow == pytest.approx(q("loop_residence_time"), rel=0.1)
    assert q("core_outlet_temperature") > q("core_inlet_temperature")
    assert q("fuel_temperature_coefficient") < 0


def block(text):
    return re.search(r"\[quantities\.thermal_power\]\n(?:[^\[\n].*\n)+", text).group(0)


@pytest.mark.parametrize(
    "old, new",
    [
        (r'unit = "W"', 'unit = "MW"'),
        (r"source = .*\n", ""),
        (r"source = .*\n", 'source = "tidak-ada, p. 1"\n'),
        (r"uncertainty = .*\n", ""),
        (r"uncertainty = .*\n", 'uncertainty = "kecil"\n'),
        (r"value = .*\n", "value = nan\n"),
        (r"(?s).*", ""),
    ],
)
def test_broken_quantity_rejected(old, new):
    text = (files("minor.data") / "reactors" / "msre.toml").read_text()
    good = block(text)
    broken = re.sub(old, new, good, count=1)
    assert broken != good
    with pytest.raises(ValueError, match="thermal_power"):
        parse_reactor(text.replace(good, broken))


def msre_text():
    return (files("minor.data") / "reactors" / "msre.toml").read_text(encoding="utf-8")


def test_unknown_quantity_rejected():
    extra = """
[quantities.pump_flow]
value = 1200.0
unit = "gpm"
uncertainty = "not_reported"
source = "TM-728, p. 66"
"""
    with pytest.raises(ValueError, match="pump_flow"):
        parse_reactor(msre_text() + extra)


@pytest.mark.parametrize(
    "name, key, new",
    [
        ("thermal_power", "value", "[1e7, 2e7]"),
        ("delayed_fractions", "value", "[0.001, 0.002, 0.001, 0.002, 0.001]"),
        ("decay_constants", "value", "1.0"),
        ("thermal_power", "uncertainty", "-3.0"),
    ],
)
def test_bad_value_shape_rejected(name, key, new):
    text = msre_text()
    start = text.index(f"[quantities.{name}]")
    head, tail = text[:start], text[start:]
    broken = re.sub(rf"(?m)^{key} = .*$", f"{key} = {new}", tail, count=1)
    assert broken != tail
    with pytest.raises(ValueError, match=name):
        parse_reactor(head + broken)
