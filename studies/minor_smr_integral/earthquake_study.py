"""One earthquake for the vessel, the drain tank, the graphite and a module. Writes earthquake_study.toml. Seconds.

    PYTHONPATH=. uv run python studies/minor_smr_integral/earthquake_study.py

Targets Z1 to Z5: docs/design/design-review.md, sixteenth round.
"""

import math
import warnings
from pathlib import Path

from as_drawn import build, load_choices

from minor.data.salt import load_salt
from minor.design import creep, earthquake

HERE = Path(__file__).parent
GROUND = 0.3  # g, sideways and upwards
MODULUS = 178e9  # Pa of Hastelloy N at the 850 to 940 K of these parts
PIPE_WALL = 0.010  # m, of the pipe from which a module hangs, assumed
SHELL = 0.005  # m, of the shell round a module, assumed


def work(built: dict, choices: dict) -> dict[str, dict]:
    size, coil, held = built["size"], built["coil"], built["held"]
    out = {}
    depth, radius = size["tank_depth"], size["tank_outer"]
    slow = earthquake.wave(radius, depth)
    push = earthquake.spectrum(slow, GROUND)
    out["tank"] = {"frequency": slow, "acceleration": push, "wave": earthquake.wave_height(radius, push), "free": depth / (1 - choices["tank"]["spare"]) - depth}
    mass = sum(built["masses"].values())
    long = size["cover"] - size["bottom"]
    vessel = earthquake.hanging_tube(size["inner"] + size["wall"] / 2, size["wall"], long, mass, MODULUS)
    pushed = earthquake.spectrum(vessel["frequency"], GROUND)
    down = mass * 9.81 * (1 + earthquake.spectrum(33.0, GROUND) / 9.81) / (2 * math.pi * (size["inner"] + size["wall"] / 2) * size["wall"])
    allowed = {k: creep.allowable(k) for k in (850.0, 940.0, 978.0)}
    out["vessel"] = {"mass": mass, "frequency": vessel["frequency"], "acceleration": pushed, "bending": vessel["stress"] * pushed, "hanging": down, "sum": vessel["stress"] * pushed + down,
                     "allowed_1.5": 1.5 * allowed[850.0], "way_of_the_foot": vessel["way"] * pushed, "force_on_the_flange": mass * pushed}
    more = 1 + earthquake.spectrum(33.0, GROUND) / 9.81
    worst = max(held["skirt_stress"], held["web_stress"], held["rib_stress"])
    out["graphite"] = {"lift": held["together"], "in_the_earthquake": held["together"] * more, "stress": worst * more, "allowed_for_years": choices["vessel"]["allowable_stress"],
                       "allowed_short_at_940_K": 1.5 * allowed[940.0],
                       "gap_at_the_wall": size["inner"] - size["reflector"]}
    tall = size["coil_high"] - size["coil_low"]
    between = math.pi / 4 * coil.shell**2 * tall - coil.tubes * coil.length * math.pi / 4 * coil.outer**2
    metal = coil.tubes * coil.length * math.pi / 4 * (coil.outer**2 - coil.inner**2) + math.pi * coil.shell * SHELL * tall
    one = metal * 8860 + coil.tube_volume * load_salt("msre_fuel").density(889) + between * load_salt("nabf4_naf_coolant").density(787)
    # the mass sits at the lower part of the pipe; spread over the whole length it would bend less, so the length to its middle counts twice
    middle = size["cover"] - (size["coil_high"] + size["coil_low"]) / 2
    for name, pipe in (("hung_free", coil.first / 2 - 0.02), ("hung_from_its_shell", coil.shell / 2)):
        wall = PIPE_WALL if name == "hung_free" else SHELL
        found = earthquake.hanging_tube(pipe, wall, 2 * middle, one, MODULUS)
        g = earthquake.spectrum(found["frequency"], GROUND)
        out[f"module_{name}"] = {"mass": one, "frequency": found["frequency"], "acceleration": g, "stress": found["stress"] * g + one * 9.81 * more / (2 * math.pi * pipe * wall), "allowed_1.5": 1.5 * allowed[850.0], "way_of_the_foot": found["way"] * g}
    return out


def main():
    warnings.simplefilter("ignore")
    out = work(build(), load_choices())
    lines = ["# Written by earthquake_study.py. Hz, m, kg, m/s^2, Pa, N."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f'"{k}" = {v:.5g}' for k, v in row.items())]
    (HERE / "earthquake_study.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
