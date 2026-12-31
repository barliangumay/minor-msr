"""U-235 fission product data: xenon chain and decay heat groups."""

import tomllib
from importlib.resources import files

import numpy as np

ELECTRONVOLT = 1.602176634e-19  # J


def load_fission_products() -> dict:
    data = tomllib.loads((files("minor.data") / "fission_products.toml").read_text(encoding="utf-8"))
    for key in ("fraction", "decay_constant"):
        data["decay_heat"][key] = np.array(data["decay_heat"][key])
    return data
