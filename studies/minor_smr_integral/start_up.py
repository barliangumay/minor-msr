"""A rod pulled at start-up, and what 30 years do to a rod. Writes start_up.toml. Seconds.

    PYTHONPATH=. uv run python studies/minor_smr_integral/start_up.py

Targets A1 to A3: docs/design/design-review.md, seventeenth round.
"""

import math
import sys
import tomllib
import warnings
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rods import AGES, CIRCLE, COUNT, SPEED, coefficients  # noqa: E402

from minor.data.fission import ELECTRONVOLT  # noqa: E402
from minor.data.salt import load_salt  # noqa: E402
from minor.design.integral import build, load_operation  # noqa: E402
from minor.design.reference import load_design  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402
from minor.design.startup import Point, pull, shape  # noqa: E402
from minor.thermal.heat_transfer import tube_nusselt  # noqa: E402

START, TRIP, LATE = 1e-6, 0.20, 10.0  # of full power, of full power, s
ABSORBER, B4C = 0.05, 2400.0  # m, kg/m^3
CONDUCTS = 8.0  # W/(m K) of boron carbide after irradiation at 1000 K, assumed; fresh about 15
FILM, GAP = 500.0, 1e-4  # W/(m^2 K) to the salt that rises in the hole, m of helium inside the can: assumed
HELIUM = 0.35  # W/(m K)
HELD = 60.0  # pcm


def core_of(year: float, weak: bool) -> Point:
    limits, design, built, salt = load_limits(), load_design(), build(), load_salt("msre_fuel")
    kinetics, core = design["kinetics"], design["core"]
    values, lost = coefficients(year, weak), tomllib.loads((HERE / "rods.toml").read_text(encoding="utf-8"))["count"]["lost_precursors"] * 1e-5
    left = 1 - lost / sum(kinetics["delayed_fractions"])
    height = core["diameter"] / 100
    volume = math.pi / 4 * height**3 * core["salt_fraction"]
    channel = 2 * core["pitch"] / 100 * math.sqrt(core["salt_fraction"] / math.pi)
    speed = built["flow"] / (volume / height)
    film = float(tube_nusselt(speed * channel / salt.viscosity(889), salt.viscosity(889) * salt.heat_capacity(889) / salt.conductivity(889))) * salt.conductivity(889) / channel
    return Point(tuple(left * f for f in kinetics["delayed_fractions"]), tuple(kinetics["decay_constants"]), kinetics["generation_time"], values["salt_coefficient"], values["graphite_coefficient"],
                 volume * salt.density(889) * salt.heat_capacity(889), built["masses"]["graphite"] * 1760.0 * 0.7, limits["graphite_heat_fraction"], film * 4 * volume / channel)


def main():
    warnings.simplefilter("ignore")
    limits, length, hot = load_limits(), load_design()["core"]["diameter"] / 100, load_operation()["outlet_temperature"]
    rods = tomllib.loads((HERE / "rods.toml").read_text(encoding="utf-8"))["hole"]["all"]
    power, out = limits["thermal_power"], {}
    worth = max(rods["one_rod_year_0"], rods["one_rod_year_30"]) * 1e-5
    # the first is the target; the others came after it was missed: rods let go at once, a trip at low power, a slower drive
    for name, trip, late, speed in (("trip_10_s", TRIP, LATE, SPEED), ("no_trip", math.inf, 0.0, SPEED), ("trip_1_s", TRIP, 1.0, SPEED), ("trip_at_1_percent_1_s", 0.01, 1.0, SPEED),
                                    ("trip_at_1_percent_10_s", 0.01, LATE, SPEED), ("quarter_speed_10_s", TRIP, LATE, SPEED / 4), ("quarter_speed_1_s", TRIP, 1.0, SPEED / 4), ("quarter_speed_no_trip", math.inf, 0.0, SPEED / 4)):
        for year in AGES:
            for weak in (False, True):
                found = pull(core_of(year, weak), worth, length / speed, START * power, trip * power, late, rods["least_below_critical"] * 1e-5, rods["fall_s"], longest=600 * SPEED / speed if trip == math.inf else 2000)
                out[f"{name}.year_{year:g}{'_weak' if weak else ''}".replace(".", "_", 0)] = {
                    "trip_at": found["trip_at"], "power_MW": found["power"] / 1e6, "salt": hot + found["salt_rise"], "graphite": hot + found["graphite_rise"], "reactivity_pcm": 1e5 * found["reactivity"]}
    # wear: all captures that hold HELD fall into the part of the rod that is in the core
    captures = HELD * 1e-5 * 2.43 * power / (200e6 * ELECTRONVOLT)
    for name, own in (("year_0", rods["one_rod_year_0"]), ("year_30", rods["one_rod_year_30"])):
        low, high = 0.0, 1.0
        for _ in range(40):
            way = (low + high) / 2
            low, high = (way, high) if shape(way) * own < HELD else (low, way)
        boron = math.pi * ABSORBER**2 * way * length * B4C / 0.05525 * 4 * 0.199 * 6.02214e23
        own_heat = captures * 2.79e6 * ELECTRONVOLT / way / length  # W/m
        rays = limits["graphite_heat_fraction"] * power / (math.pi / 4 * length**3 * (1 - load_design()["core"]["salt_fraction"])) * 1.7 * 1.4 * B4C / 1860 * math.pi * ABSORBER**2
        line = own_heat + rays
        skin = hot + line / (2 * math.pi * ABSORBER * FILM)
        out[f"wear_{name}"] = {"inserted": way * length, "captures_per_s": captures, "boron_10_used": captures * 30 * 365.25 * 86400 * limits["capacity_factor"] / boron,
                               "watts_per_m_from_boron": own_heat, "watts_per_m_from_gamma": rays, "surface": skin, "middle": skin + line * GAP / (2 * math.pi * ABSORBER * HELIUM) + line / 4 / math.pi / CONDUCTS}
    lines = [f"# Written by start_up.py. s, MW, K, pcm, m, W/m. {COUNT} rods on a circle of {CIRCLE:g} cm; no cooling at all in the first part."]
    for name, row in out.items():
        head = f'"{name.split(".")[0]}"."{name.split(".", 1)[1]}"' if "." in name else name
        lines += [f"\n[{head}]", *(f"{k} = {v:.5g}" for k, v in row.items() if math.isfinite(v))]
    (HERE / "start_up.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
