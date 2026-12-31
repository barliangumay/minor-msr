"""What the uneven flow under the core does to the hottest channel, and the holes at the foot of the rod guides. Writes plenum_use.toml.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/plenum_use.py          seconds; needs plenum.toml

Power falls from the axis outwards as in a round core with reflector: a Bessel function whose peak over the mean is that of
the burnup. Each ring of channels gets the flow of plenum.toml; salt does not mix between channels, graphite evens nothing out.
"""

import math
import tomllib
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1

from minor.data.salt import load_salt
from minor.design.integral import build, load_operation
from minor.thermal.friction import pipe

HERE = Path(__file__).parent
RADIAL = 1.7  # as in rods.py
HOLE, ROD, COUNT, RISES = 0.112, 0.102, 6, (50.0, 25.0)  # m; rods; K that the salt in a hole may warm
CONTRACTION = 0.61  # of the jet behind a sharp hole


def main():
    built, limits, salt = build(), load_operation(), load_salt("msre_fuel")
    size, inlet = built["size"], limits["inlet_temperature"]
    rise = limits["outlet_temperature"] - inlet
    x = brentq(lambda a: a / 2 / j1(a) - RADIAL, 0.1, 2.404)  # peak over mean of J0 up to a
    found, out = tomllib.loads((HERE / "plenum.toml").read_text(encoding="utf-8")), {}
    for name, row in found.items():
        radius, flow = np.array(row["profile_radius"]) / size["core"], 1 + np.array(row["profile"])
        power = RADIAL * j0(x * radius)
        hot = power / flow
        out[name] = {"channel_drop": row["channel_drop"], "lowest": row["lowest"], "highest": row["highest"], "plenum_drop": row["plenum_pressure_drop"],
                     "hottest_outlet": inlet + rise * hot.max(), "hottest_outlet_even_flow": inlet + rise * power.max(), "at_radius": float(radius[hot.argmax()] * size["core"]),
                     "edge_outlet": inlet + rise * hot[-1], "edge_outlet_even_flow": inlet + rise * power[-1]}
    middle = (inlet + limits["outlet_temperature"]) / 2
    density, viscosity = salt.density(middle), salt.viscosity(middle)
    rods = tomllib.loads((HERE / "rods.toml").read_text(encoding="utf-8"))["empty_hole"]
    for each in RISES:
        speed = rods[f"rise_{each:g}_K"]["speed"]
        for name, drop in (("channels_as_designed", built["drops"]["core"]), ("orifices_10_kPa", 1e4)):
            head = density * speed**2 / 2
            own = head * (1.0 + pipe(density * speed * HOLE / viscosity) * 2 * size["core"] / HOLE)
            left = drop - own
            row = {"speed": speed, "share_of_the_flow": rods[f"rise_{each:g}_K"]["share_of_the_flow"], "own_drop": own, "left_for_the_hole": left}
            if left > 0:
                row["hole_diameter"] = HOLE * math.sqrt(min(speed / CONTRACTION / math.sqrt(2 * left / density), 1.0))
            out[f"rod_hole_{each:g}_K_{name}"] = row
    lines = ["# Written by plenum_use.py. K, Pa, m, m/s."]
    for name, row in out.items():
        lines += [f"\n[{name}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    (HERE / "plenum_use.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
