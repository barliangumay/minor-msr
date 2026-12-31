import pytest

from minor.core import registry
from minor.core.config import load_config
from minor.core.registry import build_modules, register
from tests.dummies import ConstantPower, ConstantPowerDensity, HeatedSalt


@pytest.fixture(autouse=True)
def dummy_registry():
    saved = dict(registry._REGISTRY)
    register("neutronics", "constant", ConstantPower)
    register("neutronics", "density", ConstantPowerDensity)
    register("thermal", "heated", HeatedSalt)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(saved)


BASE = """
reactor = "msre"
[modules]
neutronics = "{name}"
thermal = "heated"
[neutronics.constant]
level = 1e6
[neutronics.density]
level = 1e6
[thermal.heated]
resistance = 1e-5
"""


def build(tmp_path, text):
    path = tmp_path / "case.toml"
    path.write_text(text)
    return build_modules(load_config(path))


@pytest.mark.parametrize("name, expected", [("constant", 1e6), ("density", 2e6)])
def test_swap_by_config_only(tmp_path, name, expected):
    modules = build(tmp_path, BASE.format(name=name))
    _, out = modules["neutronics"].solve_steady({})
    assert out["power"].values[0] == pytest.approx(expected)
    _, thermal = modules["thermal"].solve_steady(out)
    assert thermal["fuel_temperature"].values[0] == pytest.approx(900 + 1e-5 * expected)


def test_misspelled_slot_rejected(tmp_path):
    with pytest.raises(ValueError, match="neutronic'"):
        build(tmp_path, BASE.format(name="constant").replace("neutronics = ", "neutronic = "))


def test_unknown_module_lists_choices(tmp_path):
    with pytest.raises(ValueError, match="constant.*density"):
        build(tmp_path, BASE.format(name="typo"))


def test_unknown_top_level_key_rejected(tmp_path):
    with pytest.raises(ValueError, match="reactr"):
        build(tmp_path, 'reactr = "x"\n' + BASE.format(name="constant"))


@pytest.mark.parametrize("missing", ['reactor = "msre"\n', "[modules]\n"])
def test_required_keys(tmp_path, missing):
    text = 'reactor = "msre"\n' if missing == "[modules]\n" else "[modules]\n"
    with pytest.raises(ValueError, match=missing.split()[0].strip("[]")):
        build(tmp_path, text)


def test_unknown_option_names_module(tmp_path):
    with pytest.raises(ValueError, match="neutronics.constant"):
        build(tmp_path, BASE.format(name="constant").replace("level", "levl", 1))


def test_missing_input_rejected(tmp_path):
    text = 'reactor = "msre"\n[modules]\nthermal = "heated"\n[thermal.heated]\nresistance = 1e-5\n'
    with pytest.raises(ValueError, match="power"):
        build(tmp_path, text)


def test_duplicate_output_rejected(tmp_path):
    register("xenon", "also_power", ConstantPower)
    text = (
        BASE.format(name="constant").replace(
            'thermal = "heated"', 'thermal = "heated"\nxenon = "also_power"'
        )
        + "[xenon.also_power]\nlevel = 1.0\n"
    )
    with pytest.raises(ValueError, match="power"):
        build(tmp_path, text)


def test_double_registration_rejected():
    with pytest.raises(ValueError, match="constant"):
        register("neutronics", "constant", ConstantPower)


def test_unknown_slot_registration_rejected():
    with pytest.raises(ValueError, match="neutronic"):
        register("neutronic", "x", ConstantPower)


@pytest.mark.parametrize(
    "extra, match",
    [
        ("[neutronics.pp]\nlevel = 5.0\n", "neutronics.pp"),
        ("[xenon]\nlevel = 5.0\n", "xenon.level"),
        ("[coupling]\ntolerence = 1e-6\n", "tolerence"),
    ],
)
def test_misspelled_settings_rejected(tmp_path, extra, match):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, BASE.format(name="constant") + extra)


@pytest.mark.parametrize(
    "text, match",
    [
        ('reactor = "msree"\n[modules]\n', "msre"),
        ("reactor = 3\n[modules]\n", "reactor"),
        ('reactor = "msre"\nneutronics = "p"\n[modules]\n', "neutronics"),
        ('reactor = "msre"\nmodules = "p"\n', "modules"),
        ('reactor = "msre"\n[modules]\nneutronics = ["p"]\n', "neutronics"),
        ('reactor = "msre\n', "case.toml"),
    ],
)
def test_malformed_config_gives_clear_error(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, text)
