"""Natural period of oscillation of the MSRE against power, L1 loop model. Writes results.toml.

    PYTHONPATH=. uv run python validation/msre_oscillation/run.py

A small reactivity pulse is put in at steady state; the period is that of the peak in the spectrum
of the power that follows. Nothing is fitted to the measured periods. The same with the coolant loop
of the MSRE, whose salt also stores heat. About ten minutes.
"""

import math
import os
import tempfile
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from minor.core.config import load_config
from minor.core.fields import Field, Mesh
from minor.core.registry import build_modules
from minor.coupling.plant import Plant, first_guess, msre_kinetics, msre_with_coolant
from minor.data.reactor import load_reactor
from minor.data.salt import SaltRangeWarning
from minor.transient import Simulation

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "minor/data/benchmarks/msre_oscillation.toml"
PULSE = 1e-5  # over one step
CASE = """reactor = "msre"
[modules]
neutronics = "point_kinetics_1d"
thermal = "loop_1d"
[neutronics.point_kinetics_1d]
power = {power}
cells = {cells}
max_substep = 0.25
[thermal.loop_1d]
cells = {cells}
[coupling]
method = "picard"
tolerance = 1e-9
"""


def plant(power: float, cells: int = 100) -> Simulation:
    """Steady at `power`, the core inlet at its design temperature.

    The operators set the radiator so; here the heat sink is weaker at a fixed coolant temperature.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "case.toml"
        path.write_text(CASE.format(power=power, cells=cells), encoding="utf-8")
        modules = build_modules(load_config(path))
        thermal = modules["thermal"]
        exchanger = thermal.parts["heat_exchanger"]
        rate, design = thermal.capacity_rate, load_reactor("msre")["thermal_power"].value
        total = thermal.sink_conductance[exchanger].sum() / rate
        above = thermal.inlet - thermal.coolant  # K
        # salt leaving the exchanger, above the coolant; fissions warm it again before the core
        cold = design / rate / math.expm1(total)
        cold = above - (above - cold) * power / design
        weaker = rate * math.log1p(power / rate / cold)
        thermal.sink_conductance[exchanger] = weaker / (exchanger.stop - exchanger.start)
        return Simulation(path, modules)


class BothLoops(Plant):
    """The same with the coolant loop; its radiator is set so that the core inlet is at design."""

    def __init__(self, power: float, cells: int = 100):
        warnings.simplefilter("ignore", SaltRangeWarning)  # while the radiator is sought
        thermal = msre_with_coolant(cells=cells)
        first = first_guess(thermal, power)
        wanted = load_reactor("msre")["core_inlet_temperature"].value

        def above(share):
            given = {"power": first["power"],
                     "sink_fraction": Field("sink_fraction", [share], Mesh("sinks", [1.0]))}
            salt = thermal.solve_steady(given)[1]["fuel_temperature"].values
            return salt[thermal.core_cells.start] - wanted

        # from the hot side: a coolant that is much too cold gets so viscous that the fuel is hot again
        share, step = 0.5 * power / 1e7, 0.05 * power / 1e7
        while above(share + step) > 0:
            share += step
            if share > 2 * power / 1e7:
                raise RuntimeError(f"no radiator gives {wanted:.1f} K at the core inlet for {power:g} W")
        self.share = brentq(above, share, share + step)
        modules = {"neutronics": msre_kinetics(thermal.fuel, thermal.core, power=power), "thermal": thermal}
        super().__init__(modules, first, 1e-9, sink_fraction=self.share)
        self.fields["inlet_temperature"] = Field(
            "inlet_temperature", [self.fields["fuel_temperature"].values[thermal.core_cells.start]],
            Mesh("inlet", [1.0]))

    def step(self, dt, **disturbances):
        super().step(dt, sink_fraction=self.share, **disturbances)


def period(power: float, guess: float, steps: int = 200, cells: int = 100, make=plant) -> tuple:
    """(period in s, core inlet in K) at `power`; `guess` sets the step, the length, the search."""
    simulation = make(power, cells)
    start = simulation.fields["power"].values[0]
    inlet = float(simulation.fields["inlet_temperature"].values[0])
    dt = max(guess / steps, 0.5)
    change = [0.0]
    for index in range(int(8 * guess / dt)):
        simulation.step(dt, inserted_reactivity=PULSE if index == 0 else 0.0)
        change.append(simulation.fields["power"].values[0] / start - 1)
    frequency = np.linspace(0.2, 4.0, 1500) / guess
    time = np.arange(len(change)) * dt
    spectrum = np.abs(np.exp(-2j * np.pi * np.outer(frequency, time)) @ np.array(change))
    peak = int(spectrum.argmax())
    if peak in (0, len(frequency) - 1):
        raise RuntimeError(f"no resonance near {guess:g} s at {power:g} W")
    return float(1 / frequency[peak]), inlet


def main():
    data = tomllib.loads(DATA.read_text(encoding="utf-8"))
    measured = np.array(data["period"])
    count = len(measured)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool:
        base = pool.map(period, data["power"], measured)
        # half the step at the three highest powers: these are the quick ones
        half = pool.map(period, data["power"][-3:], measured[-3:], [400] * 3)
        both = pool.map(period, data["power"], measured, [200] * count, [100] * count, [BothLoops] * count)
        both = np.array([r[0] for r in both])
        base, half = [np.array([r[0] for r in rows]) for rows in (list(base), list(half))]
    ratio = base / measured

    def row(values, digits=4):
        return "[" + ", ".join(f"{v:.{digits}g}" for v in values) + "]"

    text = "\n".join([
        "# Written by run.py. Natural period of oscillation, L1 against ORNL-TM-1647 fig. 29.",
        f"power_W = {row(data['power'])}",
        f"measured_s = {row(measured)}",
        f"calculated_s = {row(base)}",
        f"ratio = {row(ratio, 3)}",
        f"rms_relative_error = {np.sqrt(np.mean((ratio - 1) ** 2)):.3g}  # {count} points",
        "# with the coolant loop:",
        f"both_loops_s = {row(both)}",
        f"both_loops_ratio = {row(both / measured, 3)}",
        f"both_loops_rms_relative_error = {np.sqrt(np.mean((both / measured - 1) ** 2)):.3g}",
        f"largest_change_half_step = {np.max(np.abs(half / base[-3:] - 1)):.2g}",
    ])
    (HERE / "results.toml").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
