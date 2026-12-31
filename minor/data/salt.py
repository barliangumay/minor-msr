"""Salt properties as functions of temperature (kelvin). Source and uncertainty are required."""

import tomllib
import warnings
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from minor.data.reactor import check_source, number

_FORMS = {
    "constant": (("a",), lambda T, a: np.full_like(T, a)),
    "linear": (("a", "b"), lambda T, a, b: a + b * T),
    "arrhenius": (("a", "b"), lambda T, a, b: a * np.exp(b / T)),
    "antoine": (("a", "b"), lambda T, a, b: 10 ** (a - b / T)),
}

_UNITS = {
    "density": "kg/m^3",
    "viscosity": "Pa s",
    "heat_capacity": "J/(kg K)",
    "conductivity": "W/(m K)",
}

# given only for salts that have a source for it
_OPTIONAL = {"vapor_pressure": "Pa"}


class SaltRangeWarning(UserWarning):
    pass


@dataclass(frozen=True)
class Correlation:
    name: str
    form: str
    coefficients: tuple[float, ...]
    T_min: float
    T_max: float
    uncertainty: float | None  # relative
    source: str

    def __call__(self, T):
        temperature = np.asarray(T, dtype=np.float64)
        if not np.all(np.isfinite(temperature) & (temperature > 0)):
            raise ValueError(f"{self.name}: temperature must be finite and > 0 K, got {T}")
        if np.any((temperature < self.T_min) | (temperature > self.T_max)):
            warnings.warn(
                f"{self.name}: temperature outside {self.T_min}-{self.T_max} K, extrapolating",
                SaltRangeWarning,
                stacklevel=3,
            )
        result = _FORMS[self.form][1](temperature, *self.coefficients)
        return float(result) if temperature.ndim == 0 else result


@dataclass(frozen=True)
class Salt:
    name: str
    liquidus: float  # K
    correlations: dict[str, Correlation]
    sources: dict[str, str]
    fusion: float | None = None  # latent heat, J/kg

    def density(self, T):
        return self.correlations["density"](T)

    def viscosity(self, T):
        return self.correlations["viscosity"](T)

    def heat_capacity(self, T):
        return self.correlations["heat_capacity"](T)

    def conductivity(self, T):
        return self.correlations["conductivity"](T)

    def vapor_pressure(self, T):
        if "vapor_pressure" not in self.correlations:
            raise ValueError(f"{self.name}: no source for vapor_pressure")
        return self.correlations["vapor_pressure"](T)


def parse_salt(text: str) -> Salt:
    data = tomllib.loads(text)
    return salt_from(data, data["sources"])


def salt_from(data: dict, sources: dict) -> Salt:
    """A salt from the tables of a file that may hold other things too."""
    correlations = {}
    for name, unit in {**_UNITS, **_OPTIONAL}.items():
        entry = data.get(name)
        if entry is None:
            if name in _OPTIONAL:
                continue
            raise ValueError(f"missing salt property {name!r}")
        if entry.get("unit") != unit:
            raise ValueError(f"{name}: unit must be {unit!r}, got {entry.get('unit')!r}")
        form = entry.get("form")
        if form not in _FORMS:
            raise ValueError(f"{name}: unknown form {form!r}, expected one of {list(_FORMS)}")
        keys = (*_FORMS[form][0], "T_min", "T_max")
        missing = [key for key in keys if key not in entry]
        if missing:
            raise ValueError(f"{name}: missing {missing}")
        uncertainty, source = check_source(entry, sources, name)
        values = [number(entry[key], f"{name} {key}") for key in keys]
        if any(isinstance(value, tuple) for value in values):
            raise ValueError(f"{name}: {keys} must be single numbers, got {values}")
        *coefficients, T_min, T_max = values
        if not T_min < T_max:
            raise ValueError(f"{name}: T_min {T_min} must be below T_max {T_max}")
        correlations[name] = Correlation(
            name, form, tuple(coefficients), T_min, T_max, uncertainty, source
        )
    liquidus = data["liquidus"]
    if liquidus.get("unit") != "K":
        raise ValueError(f"liquidus: unit must be 'K', got {liquidus.get('unit')!r}")
    check_source(liquidus, sources, "liquidus")
    fusion = data.get("heat_of_fusion")
    if fusion is not None:
        if fusion.get("unit") != "J/kg":
            raise ValueError(f"heat_of_fusion: unit must be 'J/kg', got {fusion.get('unit')!r}")
        check_source(fusion, sources, "heat_of_fusion")
        fusion = number(fusion["value"], "heat_of_fusion")
    return Salt(data["name"], number(liquidus["value"], "liquidus"), correlations, sources, fusion)


def load_salt(name: str) -> Salt:
    return parse_salt((files("minor.data") / "salts" / f"{name}.toml").read_text(encoding="utf-8"))
