"""Is the fuel salt subcritical in the drain tank? Writes tank.toml. OpenMC, about a minute a case.

    PYTHONPATH=. python studies/minor_smr_integral/tank.py
    PYTHONPATH=. python studies/minor_smr_integral/tank.py --burnt long_life_purge10_vessel2

With --burnt the salt of every saved year of that burnup run (its file in minor_smr_burnup/work/)
is taken instead, and tank_burnt.toml is written.

The `infinite` cases are salt without end, so no shape and no level of a tank can exceed them.
`tubes_flooded_with_water` is an endless lattice of cooling tubes full of water in the salt.
"""

import argparse
import os
import pickle
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import openmc

from minor.adapters.openmc_msre import _materials, load_spec
from minor.adapters.openmc_smr import enriched
from minor.design.reference import load_design

HERE = Path(__file__).parent
WORKERS = int(os.environ.get("WORKERS", 3))  # OpenMC runs at a time with --burnt, each about 1 GB
THREADS = None  # of one OpenMC run; None: all


def run(cells, materials, box, particles=5000, batches=120, inactive=30):
    settings = openmc.Settings()
    settings.particles, settings.batches, settings.inactive, settings.seed = particles, batches, inactive, 1
    settings.temperature = {"method": "interpolation", "range": (290.0, 1200.0)}
    settings.source = openmc.IndependentSource(space=openmc.stats.Box(*box), constraints={"fissionable": True})
    model = openmc.Model(openmc.Geometry(cells), openmc.Materials(materials), settings)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(model.run(cwd=folder, output=False, threads=THREADS)) as state:
        return state.keff


def infinite(enrichment, temperature=900.0):
    salt = _materials(enriched(load_spec(), enrichment), temperature, temperature)[0]
    box = openmc.model.RectangularParallelepiped(*[-50, 50] * 3, boundary_type="reflective")
    return run([openmc.Cell(fill=salt, region=-box)], [salt], ((-50,) * 3, (50,) * 3))


def wet(enrichment, radius, wall, pitch, temperature=823.0):
    """Endless square lattice of steel cooling tubes in salt, flooded with water: the worst mistake."""
    salt, _, inor, _ = _materials(enriched(load_spec(), enrichment), temperature, temperature)
    water = openmc.Material(name="water", temperature=294)
    water.add_element("H", 2); water.add_element("O", 1)  # noqa: E702
    water.set_density("g/cm3", 1.0); water.add_s_alpha_beta("c_H_in_H2O")  # noqa: E702
    inside, outside = openmc.ZCylinder(r=radius - wall), openmc.ZCylinder(r=radius)
    h = pitch / 2
    box = openmc.model.RectangularParallelepiped(-h, h, -h, h, -50, 50, boundary_type="reflective")
    cells = [openmc.Cell(fill=water, region=-inside & -box), openmc.Cell(fill=inor, region=+inside & -outside & -box),
             openmc.Cell(fill=salt, region=+outside & -box)]
    return run(cells, [salt, water, inor], ((-h, -h, -50), (h, h, 50)))


def at_rest(salt):
    """The salt days after a drain: xenon-135 is gone and Np-239 has become fuel. Both raise k."""
    salt = {n: v for n, v in salt.items() if n != "Xe135"}
    salt["Pu239"] = salt.get("Pu239", 0.0) + salt.pop("Np239", 0.0)
    return salt


def infinite_burnt(salt, volume, rates, temperature=900.0):
    from minor.adapters.openmc_burnup import with_salt
    from minor.data.salt import load_salt

    material = _materials(enriched(load_spec(), 0.0577), temperature, temperature)[0]
    box = openmc.model.RectangularParallelepiped(*[-50, 50] * 3, boundary_type="reflective")
    model = openmc.Model(openmc.Geometry([openmc.Cell(fill=material, region=-box)]), openmc.Materials([material]))
    density = load_salt("msre_fuel").density
    with_salt(model, salt, volume, density(temperature) / density(900.0), rates)
    return run([openmc.Cell(fill=material, region=-box)], [material], ((-50,) * 3, (50,) * 3))


def one_year(case):
    global THREADS
    salt, volume, rates, temperature = case
    THREADS = max(1, (os.cpu_count() or 1) // WORKERS)
    k = infinite_burnt(salt, volume, rates, temperature)
    return k.n, k.s


def burnt(name):
    """k of salt without end for every year of a burnup run."""
    from minor.design.smr import assess, load_limits

    study = HERE.parent / "minor_smr_burnup"
    design = tomllib.loads((study / f"{name}.toml").read_text(encoding="utf-8"))["design"]
    limits = load_limits() | {"loop_volume": design["salt_outside"]}
    volume = float(assess(design, {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13}, limits)["salt_volume"])
    _, runs = pickle.loads((study / "work" / f"{name}.pickle").read_bytes())
    lines = ["# Written by tank.py --burnt. keff of endless fuel salt without graphite, of each year of",
             f"# {name}.toml, xenon-135 gone and Np-239 decayed.",
             "# Nuclides that take less than 1e-5 of the neutrons in the core are left out, which raises k.",
             "# One seed, 5000 x 90 histories.", f'burnup = "{name}"']
    cases = [(at_rest(state["salt"]), volume, state["rates"], t) for state in runs for t in (900.0, 823.0)]
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(one_year, cases))
    for state, warm, cold in zip(runs, found[::2], found[1::2], strict=True):
        lines.append(f"\n[[year]]\nyear = {state['year']}\nkeff = {warm[0]:.4f}\nkeff_sigma = {warm[1]:.4f}\n"
                     f"keff_cold = {cold[0]:.4f}\nkeff_cold_sigma = {cold[1]:.4f}")
        print(state["year"], f"{warm[0]:.4f} {cold[0]:.4f}", flush=True)
    (HERE / "tank_burnt.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--burnt", help="name of a burnup run")
    given = options.parse_args()
    if given.burnt:
        return burnt(given.burnt)
    first = load_design()["core"]["enrichment"]
    lines = ["# Written by tank.py. keff of fuel salt without graphite, one seed, 5000 x 90 histories."]
    cases = {"infinite_first_load": lambda: infinite(first), "infinite_feed_enrichment": lambda: infinite(0.1975),
             "infinite_first_load_cold": lambda: infinite(first, 823.0),
             "tubes_flooded_with_water": lambda: wet(first, 6.5, 0.4, 24.0)}
    for name, case in cases.items():
        k = case()
        lines.append(f"{name} = {k.n:.4f}  # +/- {k.s:.4f}")
        print(lines[-1], flush=True)
    (HERE / "tank.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
