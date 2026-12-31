"""Fields and meshes: the only data exchanged between modules. All values are SI."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

FIELD_UNITS = {
    "power": "W",
    "power_density": "W/m^3",
    "fuel_temperature": "K",
    "graphite_temperature": "K",
    "mass_flow_rate": "kg/s",
    "pump_fraction": "1",
    "reactivity": "1",
    "inserted_reactivity": "1",
    "xenon_reactivity": "1",
    "prompt_power": "W",
    "decay_power": "W",
    "inlet_temperature": "K",
    "flow_fraction": "1",
    "sink_fraction": "1",
    "pipe_flow_rate": "kg/s",
    "coolant_temperature": "K",
    "fuel_solid_fraction": "1",
    "coolant_solid_fraction": "1",
    "pump_drive": "1",
    "coolant_drive": "1",
}


def _frozen(values, what: str) -> np.ndarray:
    array = np.array(values, dtype=np.float64)  # np.array copies
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what}: values must be finite, got {array}")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class Mesh:
    name: str
    volumes: np.ndarray  # m^3

    def __post_init__(self):
        volumes = _frozen(self.volumes, f"mesh {self.name!r} volumes")
        if volumes.ndim != 1 or volumes.size == 0 or np.any(volumes <= 0):
            raise ValueError(
                f"mesh {self.name!r}: volumes must be a 1D array > 0 m^3, got {volumes}"
            )
        object.__setattr__(self, "volumes", volumes)


@dataclass(frozen=True, eq=False)
class Field:
    name: str
    values: np.ndarray
    mesh: Mesh
    std: np.ndarray | None = None  # standard deviation, for Monte Carlo results

    def __post_init__(self):
        if self.name not in FIELD_UNITS:
            raise ValueError(
                f"unknown field {self.name!r}, expected one of {sorted(FIELD_UNITS)}"
            )
        for attr in ("values", "std"):
            raw = getattr(self, attr)
            if raw is None:
                continue
            array = _frozen(raw, f"{self.name} {attr}")
            if array.shape != self.mesh.volumes.shape:
                raise ValueError(
                    f"{self.name} {attr}: shape {array.shape}, "
                    f"expected {self.mesh.volumes.shape} of mesh {self.mesh.name!r}"
                )
            object.__setattr__(self, attr, array)
        if self.std is not None and np.any(self.std < 0):
            raise ValueError(f"{self.name} std: must be >= 0, got {self.std}")

    @property
    def unit(self) -> str:
        return FIELD_UNITS[self.name]


Fields = Mapping[str, Field]
