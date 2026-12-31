"""8-group constants of the MINOR-SMR core and reflector from one continuous-energy OpenMC run.

Writes minor/data/minor_smr_xs.npz. Needs OpenMC and OPENMC_CROSS_SECTIONS (ENDF/B-VII.1), see
../msre_openmc/README.md:

    PYTHONPATH=. python validation/smr_neutronics/generate_xs.py
    PYTHONPATH=. python validation/smr_neutronics/generate_xs.py --rods  # three tables of 10c
    PYTHONPATH=. python validation/smr_neutronics/generate_xs.py --burnt # salt after 30 years, 10e
"""

import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import openmc
from common import REFLECTOR, ROD_RADIUS, design, mesh_power, power_tally, regions

from minor.adapters import openmc_xs
from minor.adapters.openmc_msre import load_spec
from minor.adapters.openmc_smr import core_model, enriched, with_pitch

OUTPUT = Path(__file__).parents[2] / "minor" / "data" / "minor_smr_xs.npz"
PARTICLES, BATCHES, INACTIVE = 40000, 200, 50


BURNT = Path(__file__).parents[2] / "minor" / "data" / "minor_smr_burnt_salt.toml"


def with_burnt_salt(model):
    """Replace the nuclides of the salt by those of minor_smr_burnt_salt.toml."""
    density = tomllib.loads(BURNT.read_text(encoding="utf-8"))["density"]
    salt = next(m for m in model.materials if m.name == "salt")
    for name in {n.name for n in salt.nuclides}:
        salt.remove_nuclide(name)
    for name, value in density.items():
        salt.add_nuclide(name, value)
    salt.set_density("atom/b-cm", sum(density.values()))


STATES = {"out": None, "half": 0.0, "full": -1.0}  # lower end of the rod over the core radius


def main(particles=PARTICLES, batches=BATCHES, inactive=INACTIVE, output=OUTPUT, state=None,
         burnt=False):
    """Without `state` the table of 10b, with it that of a rod state of 10c."""
    core = design()
    spec = with_pitch(enriched(load_spec(), core["enrichment"]), core["pitch"])
    radius = core["diameter"] / 2
    tip = STATES.get(state)
    model = core_model(spec, core["salt_fraction"], core["diameter"], reflector=REFLECTOR,
                       particles=particles, batches=batches, inactive=inactive,
                       rod=None if tip is None else (ROD_RADIUS, tip * radius))
    if burnt:
        with_burnt_salt(model)
    r, z = regions(radius, rod=state is not None)
    model.tallies = openmc.Tallies([*openmc_xs.tallies(r, z), power_tally(radius)])
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        data = openmc_xs.reduce(result, (len(z) - 1, len(r) - 1, openmc_xs.GROUPS))
        power, error = mesh_power(result, radius)
        keff = result.keff
    data, capped = openmc_xs.cap_transport(data)
    print(f"keff {keff.nominal_value:.5f} +/- {keff.std_dev:.5f}, {capped} corrections capped")
    np.savez_compressed(
        output, **data, r_edges=r / 100, z_edges=z / 100, temperature=spec["temperature"],
        keff=keff.nominal_value, keff_error=keff.std_dev, power=power, power_error=error,
        particles=particles, batches=batches, inactive=inactive, openmc_version=openmc.__version__,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--quick"]:  # to time the run; the table is not kept
        with tempfile.TemporaryDirectory() as folder:
            main(4000, 30, 10, Path(folder) / "quick.npz")
    elif sys.argv[1:] == ["--burnt"]:
        main(output=OUTPUT.with_name("minor_smr_burnt_xs.npz"), burnt=True)
    elif sys.argv[1:] == ["--rods"]:
        for state in STATES:
            main(output=OUTPUT.with_name(f"minor_smr_rod_{state}_xs.npz"), state=state)
    else:
        main()
