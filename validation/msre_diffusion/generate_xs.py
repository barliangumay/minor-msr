"""Homogenised 8-group cross sections of the MSRE OpenMC model, per R-Z region and temperature.

Writes minor/data/msre_xs.npz, or with --detailed msre_xs_detailed.npz from the detailed model. Needs OpenMC and OPENMC_CROSS_SECTIONS (ENDF/B-VII.1), see
../msre_openmc/README.md:

    PYTHONPATH=. python validation/msre_diffusion/generate_xs.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import openmc
import openmc.data

from minor.adapters import openmc_xs
from minor.adapters.openmc_msre import build_model, load_spec

OUTPUT = Path(__file__).parents[2] / "minor" / "data" / "msre_xs.npz"
PARTICLES, BATCHES, INACTIVE = 40000, 150, 50
STEP = 100.0  # K
ROD_RADIUS = 10.4  # cm, the circle around the three thimbles
POWER_BINS = (10, 10)  # radial, axial, over the graphite


def regions(spec):
    """Radial and axial edges (cm) of the homogenisation regions."""
    wall = spec["vessel_outer_radius"] - spec["vessel_inner_radius"]
    r = [0.0, ROD_RADIUS] + [
        spec[name]
        for name in ("graphite_radius", "core_can_inner_radius", "core_can_outer_radius",
                     "vessel_inner_radius", "vessel_outer_radius")
    ]
    z = [spec["vessel_bottom"], spec["vessel_bottom"] + wall, 0.0, spec["graphite_top"],
         spec["vessel_top"] - wall, spec["vessel_top"]]
    return np.array(r), np.array(z)


def tallies(spec):
    r, z = regions(spec)
    power = openmc.CylindricalMesh(
        r_grid=np.linspace(0, spec["graphite_radius"], POWER_BINS[0] + 1),
        z_grid=np.linspace(0, spec["graphite_top"], POWER_BINS[1] + 1),
    )
    tally = openmc.Tally(name="power")
    tally.filters, tally.scores = [openmc.MeshFilter(power)], ["kappa-fission"]
    return openmc.Tallies([*openmc_xs.tallies(r, z), tally])


def run(spec, detailed=False, **temperatures):
    model = build_model(spec, particles=PARTICLES, batches=BATCHES, inactive=INACTIVE,
                        detailed=detailed, **temperatures)
    model.tallies = tallies(spec)
    r, z = regions(spec)
    shape = (len(z) - 1, len(r) - 1, openmc_xs.GROUPS)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        found = openmc_xs.reduce(result, shape)
        power = result.get_tally(name="power").mean.reshape(POWER_BINS[1], POWER_BINS[0])
        keff = result.keff.nominal_value
    return found | {"keff": keff, "power": power / power.mean()}


def decay_constants() -> np.ndarray:
    """Of the delayed neutron families of U-235, from the cross-section library."""
    library = openmc.data.DataLibrary.from_xml()
    u235 = openmc.data.IncidentNeutron.from_hdf5(library.get_by_material("U235")["path"])
    return np.array([p.decay_rate for p in u235[18].products
                     if p.emission_mode == "delayed" and p.particle == "neutron"])


def main():
    detailed = "--detailed" in sys.argv[1:]
    output = OUTPUT.with_name("msre_xs_detailed.npz") if detailed else OUTPUT
    spec = load_spec()
    base = spec["temperature"]
    cases = {"base": (base, base), "fuel": (base + STEP, base), "graphite": (base, base + STEP)}
    r, z = regions(spec)
    data = {"r_edges": r / 100, "z_edges": z / 100, "temperature": base, "step": STEP,
            "openmc_version": openmc.__version__}
    for case, (fuel, graphite) in cases.items():
        result = run(spec, detailed, fuel_temperature=fuel, graphite_temperature=graphite)
        print(f"{case}: keff {result['keff']:.5f}", flush=True)
        data |= {f"{case}_{name}": value for name, value in result.items()}
    data["decay_constant"] = decay_constants()
    np.savez_compressed(output, **data)


if __name__ == "__main__":
    main()
