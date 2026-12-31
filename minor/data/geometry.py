"""Component sizes and positions of a reactor, for drawing it."""

import tomllib
from dataclasses import dataclass
from importlib.resources import files

from minor.data.reactor import Quantity, check_source, number


@dataclass(frozen=True)
class Geometry:
    name: str
    quantities: dict[str, Quantity]
    sources: dict[str, str]
    layout: dict  # positions in m, z up

    def __getitem__(self, name: str) -> Quantity:
        return self.quantities[name]


def load_geometry(name: str) -> Geometry:
    data = tomllib.loads((files("minor.data") / "geometry" / f"{name}.toml").read_text("utf-8"))
    quantities = {}
    for key, entry in data["quantities"].items():
        uncertainty, source = check_source(entry, data["sources"], key)
        value = number(entry["value"], f"{key} value")
        quantities[key] = Quantity(value, entry["unit"], uncertainty, source)
    return Geometry(data["name"], quantities, data["sources"], data["layout"])
