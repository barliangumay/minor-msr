"""Disturbances for `run_transient`, and the drained fuel salt."""

import math

import numpy as np

from minor.data.fission import load_fission_products
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt


def pump_trip(coast_time: float = 10.0, floor: float = 0.0) -> dict:
    """Flow falls linearly to `floor` in `coast_time` s. The MSRE pump stopped in about 10 s
    (ORNL-TM-728). Natural circulation is not computed, so `floor` is the user's assumption."""
    if not (0 < coast_time < math.inf and 0 <= floor <= 1):
        raise ValueError(f"need coast_time > 0 and floor in [0, 1], got {coast_time}, {floor}")
    return {"flow": lambda time: max(floor, 1 - (1 - floor) * time / coast_time)}


def load_change(fraction: float, ramp: float = 60.0) -> dict:
    """The heat sink goes linearly to `fraction` of its full value in `ramp` s."""
    if not (0 <= fraction < math.inf and 0 < ramp < math.inf):
        raise ValueError(f"need fraction >= 0 and ramp > 0, got {fraction}, {ramp}")
    return {"sink": lambda time: 1 + (fraction - 1) * min(time / ramp, 1.0)}


def loss_of_heat_sink() -> dict:
    return {"sink": lambda _time: 0.0}


def drain_tank(
    reactor: str, hours: float = 24.0, cooling: float = 1e5, temperature: float | None = None
) -> dict:
    """Salt drained at once after long operation at design power.

    The chain reaction stops with the drain; only decay heat is left. The drain tank removes
    up to `cooling` W (100 kW, ORNL-TM-728) and never cools the salt. Tank steel is left
    out, which raises the temperature. Only U-235 fission product heat is counted: the decay
    of U-239 and Np-239 is missing, which lowers it.
    """
    first = 0.1  # s, first time after the drain
    if not first / 3600 < hours < math.inf:
        raise ValueError(f"hours must be finite and > {first / 3600:.3g}, got {hours}")
    if not 0 <= cooling < math.inf:
        raise ValueError(f"cooling must be finite and >= 0 W, got {cooling}")
    if temperature is not None and not 0 < temperature < math.inf:
        raise ValueError(f"temperature must be finite and > 0 K, got {temperature}")
    data = load_reactor(reactor)
    groups = load_fission_products()["decay_heat"]
    power = data["thermal_power"].value
    start = data["core_inlet_temperature"].value if temperature is None else temperature
    mass = data["fuel_mass_core"].value + data["fuel_mass_loop"].value
    capacity = mass * load_salt("msre_fuel").heat_capacity(start)
    time = np.concatenate([[0.0], np.geomspace(first, hours * 3600, 2000)])
    weights = groups["fraction"] * power
    decay = np.exp(-np.outer(time, groups["decay_constant"])) @ weights
    excess = np.maximum(decay - cooling, 0)
    heat = np.concatenate([[0.0], np.cumsum((excess[1:] + excess[:-1]) / 2 * np.diff(time))])
    return {"time": time, "decay_power": decay, "temperature": start + heat / capacity}
