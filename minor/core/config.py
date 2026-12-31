"""Read the TOML configuration. Misspelled keys are rejected, not ignored."""

import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

SLOTS = ("neutronics", "thermal", "xenon", "decay_heat")
_TOP_KEYS = ("reactor", "modules", "coupling", *SLOTS)
_COUPLING_KEYS = ("method", "tolerance")


@dataclass(frozen=True)
class Config:
    reactor: str
    modules: dict[str, str]  # slot -> module name
    options: dict[str, dict]  # slot -> options of the selected module
    coupling: dict
    tables: dict[str, dict] = field(default_factory=dict)  # every [slot.module] table


def _table(path: Path, value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{path}: {name!r} must be a table, got {value!r}")
    return value


def load_config(path: Path) -> Config:
    with open(path, "rb") as file:
        try:
            data = tomllib.load(file)
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"{path}: invalid TOML: {error}") from error
    for key in data:
        if key not in _TOP_KEYS:
            raise ValueError(f"{path}: unknown key {key!r}, expected one of {list(_TOP_KEYS)}")
    for key in ("reactor", "modules"):
        if key not in data:
            raise ValueError(f"{path}: missing required key {key!r}")
    reactors = sorted(
        entry.name.removesuffix(".toml") for entry in (files("minor.data") / "reactors").iterdir()
    )
    if data["reactor"] not in reactors:
        raise ValueError(f"{path}: unknown reactor {data['reactor']!r}, expected one of {reactors}")
    modules = _table(path, data["modules"], "modules")
    for slot, name in modules.items():
        if slot not in SLOTS:
            raise ValueError(f"{path}: unknown slot {slot!r}, expected one of {list(SLOTS)}")
        if not isinstance(name, str):
            raise ValueError(f"{path}: module for {slot} must be a name, got {name!r}")
    tables = {slot: _table(path, data[slot], slot) for slot in SLOTS if slot in data}
    for slot, table in tables.items():
        for name, options in table.items():
            _table(path, options, f"{slot}.{name}")
    coupling = _table(path, data.get("coupling", {}), "coupling")
    for key in coupling:
        if key not in _COUPLING_KEYS:
            raise ValueError(
                f"{path}: unknown coupling key {key!r}, expected one of {list(_COUPLING_KEYS)}"
            )
    # tables of unselected modules are ignored on purpose, so methods can be switched
    options = {slot: tables.get(slot, {}).get(name, {}) for slot, name in modules.items()}
    return Config(data["reactor"], modules, options, coupling, tables)
