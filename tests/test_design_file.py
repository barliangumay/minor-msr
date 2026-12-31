"""The design file of MINOR-SMR: each number of the design exists once."""

import importlib.util
import tomllib
from pathlib import Path

import pytest

from minor.data.salt import load_salt
from minor.design.reference import load_design
from minor.design.smr import load_limits

ROOT = Path(__file__).parents[1]


def test_the_reference_core_is_the_long_life_pick_of_the_burnup_study():
    picks = tomllib.loads((ROOT / "studies/minor_smr_burnup/cores.toml").read_text())["design"]
    core = load_design()["core"]
    assert set(core) == {"diameter", "salt_fraction", "pitch", "enrichment"}
    assert core == {name: picks["long_life"][name] for name in core}


def test_the_design_file_names_a_coolant_that_stays_liquid_and_below_the_fuel():
    design, limits = load_design(), load_limits()
    coolant = design["coolant"]
    assert coolant["salt"] == "nabf4_naf_coolant"
    assert load_salt(coolant["salt"]).liquidus < coolant["cold_temperature"]
    assert coolant["cold_temperature"] < coolant["hot_temperature"] < limits["outlet_temperature"]


def test_the_design_file_repeats_no_quantity_of_the_limits_file():
    data = tomllib.loads((ROOT / "minor/data/minor_smr_design.toml").read_text())
    names = {name for table in ("core", "coolant") for name in data[table]}
    assert not names & set(load_limits())


def test_the_burnup_study_takes_the_reference_core_from_the_design_file():
    # by path: another study also has a run.py
    path = ROOT / "studies/minor_smr_burnup/run.py"
    spec = importlib.util.spec_from_file_location("burnup_run", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    core = load_design()["core"]
    assert {name: run.designs()["long_life"][name] for name in core} == core


def test_a_value_without_a_listed_source_is_refused():
    text = (ROOT / "minor/data/minor_smr_design.toml").read_text()
    with pytest.raises(ValueError, match="source"):
        load_design(text.replace('source = "assumed', 'source = "nowhere', 1))
