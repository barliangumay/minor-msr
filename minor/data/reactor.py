"""Reactor data. Every number needs an SI unit, an uncertainty and a source."""

import math
import tomllib
from dataclasses import dataclass
from importlib.resources import files

REQUIRED_UNITS = {
    "thermal_power": "W",
    "fuel_mass_flow_rate": "kg/s",
    "core_inlet_temperature": "K",
    "core_outlet_temperature": "K",
    "core_residence_time": "s",
    "loop_residence_time": "s",
    "fuel_mass_core": "kg",
    "fuel_mass_loop": "kg",
    "graphite_mass": "kg",
    "graphite_heat_capacity": "J/(kg K)",
    "graphite_heat_fraction": "1",
    "graphite_fuel_conductance": "W/K",
    "fuel_temperature_coefficient": "1/K",
    "graphite_temperature_coefficient": "1/K",
    "generation_time": "s",
    "delayed_fractions": "1",
    "decay_constants": "1/s",
    "coolant_salt_temperature": "K",
    "fuel_salt_volume": "m^3",
    "stripper_flow": "m^3/s",
    "stripping_efficiency": "1",
    "xenon_mass_transfer_coefficient": "m/s",
    "graphite_wetted_area": "m^2",
    "xenon_burnout_rate": "1/s",
    "salt_to_graphite_flux_ratio": "1",
    "xenon_reactivity_coefficient": "1",
    "u235_absorptions_per_fission": "1",
}


# how much more a temperature field counts than its mean, see coupling/coefficients.py; 1 if absent
OPTIONAL_UNITS = {
    "fuel_temperature_weight": "1",
    "graphite_temperature_weight": "1",
    "fuel_temperature_radial_weight": "1",
    "graphite_temperature_radial_weight": "1",
}

LIST_QUANTITIES = ("delayed_fractions", "decay_constants")


@dataclass(frozen=True)
class Quantity:
    value: float | tuple[float, ...]
    unit: str
    uncertainty: float | tuple[float, ...] | None  # None: not reported by the source
    source: str


@dataclass(frozen=True)
class Reactor:
    name: str
    quantities: dict[str, Quantity]
    sources: dict[str, str]
    loop: str | None = None  # loop data file, the reactor file name if not given

    def __getitem__(self, name: str) -> Quantity:
        return self.quantities[name]

    def weight(self, name: str) -> float:
        """An importance weight of `OPTIONAL_UNITS`, 1 where the file gives none."""
        return self.quantities[name].value if name in self.quantities else 1.0


def number(raw, what: str) -> float | tuple[float, ...]:
    items = raw if isinstance(raw, list) else [raw]
    if not items or not all(type(x) in (int, float) and math.isfinite(x) for x in items):
        raise ValueError(f"{what}: expected a finite number or list of numbers, got {raw!r}")
    return tuple(map(float, items)) if isinstance(raw, list) else float(raw)


def check_source(entry: dict, sources: dict, what: str) -> tuple:
    """Rule shared by reactor and salt data: return (uncertainty, source)."""
    for key in ("uncertainty", "source"):
        if key not in entry:
            raise ValueError(f"{what}: missing {key!r}")
    source = entry["source"]
    if source.split(",")[0] not in sources:
        raise ValueError(f"{what}: source {source!r} is not listed in [sources] {list(sources)}")
    raw = entry["uncertainty"]
    if raw == "not_reported":
        return None, source
    uncertainty = number(raw, f"{what} uncertainty")
    if any(u < 0 for u in (uncertainty if isinstance(uncertainty, tuple) else (uncertainty,))):
        raise ValueError(f"{what}: uncertainty must be >= 0, got {raw!r}")
    return uncertainty, source


def parse_reactor(text: str) -> Reactor:
    data = tomllib.loads(text)
    sources = data["sources"]
    quantities = {}
    for name, entry in data["quantities"].items():
        for key in ("value", "unit"):
            if key not in entry:
                raise ValueError(f"{name}: missing {key!r}")
        uncertainty, source = check_source(entry, sources, name)
        value = number(entry["value"], f"{name} value")
        quantities[name] = Quantity(value, entry["unit"], uncertainty, source)
    for name, unit in REQUIRED_UNITS.items():
        if name not in quantities:
            raise ValueError(f"missing required quantity {name!r}")
        if quantities[name].unit != unit:
            raise ValueError(f"{name}: unit must be {unit!r}, got {quantities[name].unit!r}")
        is_list = isinstance(quantities[name].value, tuple)
        if is_list != (name in LIST_QUANTITIES):
            kind = "a list" if name in LIST_QUANTITIES else "a single number"
            raise ValueError(f"{name}: value must be {kind}, got {quantities[name].value}")
    for name, unit in OPTIONAL_UNITS.items():
        if name in quantities and (
            quantities[name].unit != unit or isinstance(quantities[name].value, tuple)
        ):
            raise ValueError(f"{name}: expected a single number with unit {unit!r}")
        if name in quantities and not quantities[name].value > 0:
            raise ValueError(f"{name}: a weight must be above 0, got {quantities[name].value}")
    for name in quantities.keys() - REQUIRED_UNITS.keys() - OPTIONAL_UNITS.keys():
        raise ValueError(f"unknown quantity {name!r}, add it to REQUIRED_UNITS first")
    lengths = {name: len(quantities[name].value) for name in LIST_QUANTITIES}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"delayed_fractions and decay_constants differ in length: {lengths}")
    return Reactor(data["name"], quantities, sources, data.get("loop"))


def load_reactor(name: str) -> Reactor:
    return parse_reactor((files("minor.data") / "reactors" / f"{name}.toml").read_text(encoding="utf-8"))
