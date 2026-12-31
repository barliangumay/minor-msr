"""Wall of the vessel over the years: stress from heat, pressure and weight, how it relaxes by creep, and what that costs.

The wall is a stack of layers that stretch alike along the axis and the circumference and cannot bend, as a long cylinder
does. Stress in a layer is E/(1 - nu) or, for unlike stretch, E/(1 + nu) times its elastic strain. Creep follows a power
law fitted to tests, by the equivalent stress. SI units, temperatures in K, unless named.
"""

import math
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

PSI = 6894.757
GAS = 8.314
POISSON = 0.3
HOUR = 3600.0
MILLER = 20.0  # constant of Larson and Miller, the usual value


@lru_cache
def load_alloy() -> dict:
    return tomllib.loads((files("minor.data") / "hastelloy_n.toml").read_text(encoding="utf-8"))


def allowable(temperature: float) -> float:
    """Pa for lasting loads; the logarithm is straight between the values of the table."""
    table = load_alloy()["allowable"]
    kelvin = [(f + 459.67) / 1.8 for f in table["temperature"]]
    return PSI * math.exp(np.interp(temperature, kelvin, np.log(table["stress"])))


def of_table(name: str, temperature: float) -> float:
    table = load_alloy()[name]
    return float(np.interp(temperature - 273.15, table["temperature"], table["value"]))


@dataclass(frozen=True)
class CreepLaw:
    """rate = factor * stress^power * exp(-heat / R T) in 1/s; hours to rupture from a parabola of Larson and Miller."""

    factor: float
    power: float
    heat: float
    scatter: float  # standard deviation of ln(rate)
    rupture: tuple[float, float, float]  # P in K against log10(stress in Pa)
    rupture_scatter: float  # standard deviation of log10(hours)

    def rate(self, stress, temperature):
        return self.factor * np.abs(stress) ** self.power * np.exp(-self.heat / GAS / temperature)

    def hours(self, stress, temperature):
        """Hours to rupture. Below the stresses of the tests the parabola is followed only to its top."""
        c, b, a = self.rupture
        x = np.log10(np.maximum(np.abs(stress), 1e5))
        x = np.maximum(x, -b / 2 / a) if a < 0 else x
        return 10 ** ((c + b * x + a * x**2) / temperature - MILLER)


@lru_cache
def creep_law(most: float = 40000.0) -> CreepLaw:
    """Fit to all tests up to `most` psi; above that the alloy creeps by another, faster law."""
    tests = [(PSI * s, float(t) + 273.15, r / HOUR, h) for t, rows in load_alloy()["creep"].items() if t != "source" for s, r, h in rows]
    low = [x for x in tests if x[0] <= most * PSI]
    matrix = np.array([[1, math.log(s), -1 / GAS / t] for s, t, _, _ in low])
    wanted = np.array([math.log(r) for _, _, r, _ in low])
    found = np.linalg.lstsq(matrix, wanted, rcond=None)[0]
    broken = [x for x in tests if x[3]]
    x = np.log10([s for s, *_ in broken])
    kelvin, hours = np.array([t for _, t, _, _ in broken]), np.log10([h for *_, h in broken])
    a, b, c = np.polyfit(x, kelvin * (MILLER + hours), 2)
    return CreepLaw(math.exp(found[0]), found[1], found[2], float(np.std(wanted - matrix @ found, ddof=3)), (c, b, a),
                    float(np.std(hours - ((c + b * x + a * x**2) / kelvin - MILLER), ddof=3)))


def profile(inside: float, thickness: float, flux: float, heat: float, conductivity: float, layers: int = 40) -> np.ndarray:
    """K in the middle of every layer from the inside out. `flux` W/m2 leaves outside; `heat` W/m3 is made evenly in the wall."""
    x = (np.arange(layers) + 0.5) * thickness / layers
    return inside - ((flux - heat * thickness) * x + heat * x**2 / 2) / conductivity


def equivalent(hoop, axial):
    return np.sqrt(hoop**2 - hoop * axial + axial**2)


def _stress(strain: np.ndarray, load: np.ndarray, modulus: float) -> np.ndarray:
    """Hoop and axial stress of all layers for their free strain, with the mean stress of `load`."""
    matrix = modulus / (1 - POISSON**2) * np.array([[1, POISSON], [POISSON, 1]])
    return load[:, None] - matrix @ (strain - strain.mean(axis=1, keepdims=True))


def live(temperatures: np.ndarray, load: tuple[float, float], modulus: float, expansion: float, law: CreepLaw,
         seconds: float, cycles: int = 1, reduced: float = 0.67, faster: float = 1.0) -> dict[str, float]:
    """The wall under steady heat and `load` (hoop and axial, Pa) for `seconds` in `cycles` equal runs.

    A stop is counted at its worst: the creep of the run is taken as lost, so that the next run starts with the full thermal
    stress again. A metal that does not yield would keep it, and the stress would go on falling. `stress_stopped` is what the
    creep of one run leaves in the wall once it is cold. `reduced` divides the stress for the time to rupture, `faster`
    multiplies the creep rate.
    """
    load = np.array(load)
    thermal = expansion * (temperatures - temperatures.mean())
    free = np.vstack([thermal, thermal])
    start = _stress(free, load, modulus)
    damage, last = np.zeros_like(temperatures), start
    creep, time, run = np.zeros_like(free), 0.0, seconds / cycles
    step = 1.0
    while time < run:
        stress = _stress(free + creep, load, modulus)
        seen = equivalent(*stress)
        rate = faster * law.rate(seen, temperatures)
        # flow along the deviator of a plane state of stress
        flow = rate / np.maximum(seen, 1.0) * np.vstack([stress[0] - stress[1] / 2, stress[1] - stress[0] / 2])
        change = np.abs(flow - flow.mean(axis=1, keepdims=True)).max() * modulus / (1 - POISSON)
        step = min(2 * step, 0.01 * seen.max() / max(change, 1e-30), run - time)
        creep += step * flow
        damage += step / HOUR / law.hours(seen / reduced, temperatures)
        time += step
        last = stress
        if run - time < 1e-6 * run:
            break
    total = cycles * creep
    return {"stress_start": float(equivalent(*start).max()), "stress_end": float(equivalent(*last).max()),
            "stress_stopped": float(equivalent(*_stress(creep, load, modulus)).max()),
            "creep_mean": float(equivalent_strain(total.mean(axis=1))), "creep_most": float(np.max(equivalent_strain(total))),
            "damage": float(cycles * damage.max())}


def equivalent_strain(strain):
    """Of creep without change of volume, from hoop and axial strain."""
    hoop, axial = strain
    return 2 / math.sqrt(3) * np.sqrt(hoop**2 + hoop * axial + axial**2)


def shock(start: np.ndarray, salt, film: float, thickness: float, flux: float, conductivity: float, capacity: float,
          modulus: float, expansion: float, load: tuple[float, float], seconds: float, step: float = 0.5) -> dict[str, float]:
    """Largest stress, and largest change of stress at any place, while the salt follows `salt(t)` K; `film` W/(m2 K)."""
    layers, width = len(start), thickness / len(start)
    link = conductivity / width
    inner = 1 / (1 / film + width / 2 / conductivity)
    matrix = np.zeros((layers, layers))
    for i in range(layers - 1):
        matrix[i, i] += link; matrix[i + 1, i + 1] += link; matrix[i, i + 1] -= link; matrix[i + 1, i] -= link  # noqa: E702
    matrix[0, 0] += inner
    solve = np.linalg.inv(np.eye(layers) * capacity * width / step + matrix)
    load, state = np.array(load), start.copy()

    def stress(t):
        thermal = expansion * (t - t.mean())
        return _stress(np.vstack([thermal, thermal]), load, modulus)
    first = stress(state)
    most, change, when = 0.0, 0.0, 0.0
    for n in range(1, round(seconds / step) + 1):
        source = capacity * width / step * state
        source[0] += inner * salt(n * step)
        source[-1] -= flux
        state = solve @ source
        now = stress(state)
        moved = equivalent(*(now - first)).max()
        if moved > change:
            change, when = float(moved), n * step
        most = max(most, float(equivalent(*now).max()))
    return {"stress": most, "range": change, "at": when}
