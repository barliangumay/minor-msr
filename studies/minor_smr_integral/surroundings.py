"""Rods that hold the core down, and what neutrons do outside it. Writes surroundings.toml. OpenMC.

    PYTHONPATH=. python studies/minor_smr_integral/surroundings.py          with --rods only the rods

Fresh salt of the first load. Core and reflector as in `core_model`, with the salt gap, vessel, guard vessel, cooling
gas and concrete round them as plain cylinders; coils and pumps are left out. The rods are an assumption of this
study: solid natural B4C over the whole height of the core, one on the axis and the others in a ring round it.
"""

import math
import os
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import openmc

from minor.adapters.openmc_msre import _materials, load_spec
from minor.adapters.openmc_smr import B4C_DENSITY, _cell, _settings, enriched, with_pitch
from minor.data.fission import ELECTRONVOLT
from minor.design.integral import build
from minor.design.reference import load_design
from minor.design.smr import load_limits

HERE = Path(__file__).parent
RADIUS, RING = 5.0, 60.0  # cm, of a rod and of the circle on which they stand
COLD, WARM = 823.0, 900.0  # K
YEAR = 365.25 * 86400
THREADS = int(os.environ.get("THREADS", "3"))


def model(temperature, rods=(), around=False, gap=None, layer=0.0, particles=10000, batches=130, inactive=40, guides=None, seed=1, aside=0.0):
    """`around`: with the vessel and what is outside it. `gap`, m, of the salt at the vessel wall, as designed if not
    given; `layer`, m, of boron carbide in a thin can as the outermost part of the reflector. `guides`: places of the rods
    and rings (radius in cm, "metal", "salt" or None for gas) of what is there with the rod in, and without it.
    `aside`, cm: how far core and reflector stand from the middle of the vessel, less than the gap."""
    core, size = load_design()["core"], build()["size"]
    shift = 0.0 if gap is None else gap - (size["inner"] - size["reflector"])
    spec = with_pitch(enriched(load_spec(), core["enrichment"]), core["pitch"])
    universe, salt, graphite = _cell(spec, core["salt_fraction"], (temperature, temperature))
    pitch, half = core["pitch"], core["diameter"] / 2
    count = 2 * int(half / pitch) + 3
    lattice = openmc.RectLattice()
    lattice.lower_left, lattice.pitch = (-count * pitch / 2,) * 2, (pitch, pitch)
    lattice.universes = [[universe] * count for _ in range(count)]
    lattice.outer = openmc.Universe(cells=[openmc.Cell(fill=graphite)])
    materials = [salt, graphite]
    z0, z1 = openmc.ZPlane(-half), openmc.ZPlane(half)
    end = 100 * size["end"]
    low = openmc.ZPlane(-end, boundary_type="vacuum")
    high = openmc.ZPlane(end, boundary_type="vacuum")
    inside, cells = -openmc.ZCylinder(r=half) & +z0 & -z1, []
    if rods or guides:
        absorber = openmc.Material(name="b4c", temperature=temperature)
        absorber.add_element("B", 4, "ao"); absorber.add_element("C", 1, "ao")  # noqa: E702
        absorber.set_density("g/cm3", B4C_DENSITY)
        materials.append(absorber)
        space = inside
        if guides:
            places, with_rod, without = guides
            steel = _materials(spec, temperature, temperature, traces=True)[2]
            materials.append(steel)
            fills = {"absorber": absorber, "metal": steel, "salt": salt, None: None}
            for x, y in places:
                rings, before = with_rod if (x, y) in rods else without, None
                for radius, what in rings:
                    surface = openmc.ZCylinder(x0=x, y0=y, r=radius)
                    region = -surface & +z0 & -z1
                    cells.append(openmc.Cell(fill=fills[what], region=region if before is None else region & +before))
                    before = surface
                space = space & +before  # not &=, which would change `inside` too and put the reflector into the rods
        for x, y in () if guides else rods:
            rod = openmc.ZCylinder(x0=x, y0=y, r=RADIUS)
            cells.append(openmc.Cell(fill=absorber, region=-rod & +z0 & -z1))
            space = space & +rod
        cells.append(openmc.Cell(fill=lattice, region=space))
    else:
        cells.append(openmc.Cell(fill=lattice, region=inside))
    edge = openmc.ZCylinder(r=100 * (size["reflector"] - layer), boundary_type="transmission" if around else "vacuum")
    cells.append(openmc.Cell(fill=graphite, region=-edge & +low & -high & ~inside))
    settings = _settings(spec, half / 2, particles, batches, inactive, seed)
    tallies = openmc.Tallies()
    if around:
        steel = _materials(spec, temperature, temperature, traces=True)[2]
        gas = openmc.Material(name="gas", temperature=600)
        gas.add_nuclide("N14", 0.9963); gas.add_nuclide("N15", 0.0037)  # noqa: E702
        gas.set_density("g/cm3", 1.013e5 / 296.8 / 370 / 1000)
        concrete = openmc.Material(name="concrete", temperature=294)  # ordinary, by weight; close enough as a mirror
        for element, share in (("H", 0.0056), ("O", 0.498), ("Si", 0.315), ("Ca", 0.083), ("Al", 0.046), ("Fe", 0.012), ("Na", 0.017), ("K", 0.019)):
            concrete.add_element(element, share, "wo")
        concrete.set_density("g/cm3", 2.3)
        nothing = openmc.Material(name="nitrogen gap", temperature=600)
        nothing.add_nuclide("N14", 1.0); nothing.set_density("g/cm3", 5e-4)  # noqa: E702
        materials += [steel, gas, concrete, nothing]
        shield = openmc.Material(name="boron carbide", temperature=temperature)
        shield.add_element("B", 4, "ao"); shield.add_element("C", 1, "ao")  # noqa: E702
        shield.set_density("g/cm3", 0.7 * 2.52)  # pressed powder or pellets, 70 % of full density, assumed
        if layer:
            materials.append(shield)
        outer = (("layer", shield, size["reflector"] - shift),) if layer else ()
        rings = outer + (("standoff", salt, size["inner"]), ("vessel_inside", steel, size["inner"] + 0.01), ("vessel", steel, size["outer"]),
                 ("gap", nothing, size["guard"] - size["guard_wall"]), ("guard", steel, size["guard"]), ("gas", gas, size["pit"]),
                 ("concrete", concrete, size["pit"] + 0.3))
        named, before = {}, edge
        for name, fill, radius in rings:
            surface = openmc.ZCylinder(x0=0.0 if name == "layer" else aside, r=100 * (radius + shift), boundary_type="vacuum" if name == "concrete" else "transmission")
            named[name] = openmc.Cell(name=name, fill=fill, region=+before & -surface & +low & -high)
            before = surface
        cells += named.values()
        settings.photon_transport = True

        def tally(name, scores, where=None, nuclides=(), energies=None, neutron=True, density=True):
            found = openmc.Tally(name=name)
            found.scores = scores
            if where:
                found.filters.append(openmc.CellFilter([named[w] for w in where]))
            if neutron:
                found.filters.append(openmc.ParticleFilter(["neutron"]))
            if energies:
                found.filters.append(openmc.EnergyFilter(energies))
            if nuclides:
                found.nuclides = list(nuclides)
            found.multiply_density = density
            tallies.append(found)

        tally("source", ["kappa-fission"], neutron=False)
        tally("flux", ["flux"], ("vessel_inside", "guard", "gas"), energies=[0, 0.625, 1e5, 2e7])
        tally("helium", ["(n,a)"], ("vessel_inside",))
        tally("heat", ["heating"], ("vessel_inside", "vessel", "guard", "concrete"), neutron=False)
        tally("carbon14", ["(n,p)"], ("gas",), ["N14"])
        tally("argon41", ["(n,gamma)"], ("gas",), ["Ar40"], density=False)
        found = openmc.Tally(name="tritium")
        found.scores, found.filters = ["H3-production"], [openmc.MaterialFilter([salt])]
        tallies.append(found)
    return openmc.Model(openmc.Geometry(cells), openmc.Materials(materials), settings, tallies)


def ring(count, axis=True):
    around = [(RING * math.cos(2 * math.pi * i / count), RING * math.sin(2 * math.pi * i / count)) for i in range(count)]
    return ([(0.0, 0.0)] if axis else []) + around


RODS = {"warm": (WARM, ()), "cold": (COLD, ()), "cold_3_rods": (COLD, ring(3, False)), "cold_6_rods": (COLD, ring(6, False)),
        "cold_6_rods_one_stuck": (COLD, ring(6, False)[1:])}


def reactivity(name):
    temperature, rods = RODS[name]
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
            model(temperature, rods).run(cwd=folder, output=False, threads=THREADS)) as state:
        return state.keff.n, state.keff.s


def outside(gap=None, layer=0.0):
    size, limits = build()["size"], load_limits()
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
            model(WARM, around=True, gap=gap, layer=layer, particles=20000, batches=150, inactive=40).run(cwd=folder, output=False, threads=THREADS)) as state:
        def get(name):
            found = state.get_tally(name=name)
            return found.mean.ravel(), found.std_dev.ravel()

        rate = limits["thermal_power"] / ELECTRONVOLT / get("source")[0][0]  # source neutrons per s
        height = 200 * size["end"]
        def volume(a, b):
            return math.pi * (b**2 - a**2) * 1e4 * height

        inside, vessel = volume(size["inner"], size["inner"] + 0.01), volume(size["inner"] + 0.01, size["outer"])
        guard, gas = volume(size["guard"] - size["guard_wall"], size["guard"]), volume(size["guard"], size["pit"])
        flux, error = get("flux")
        heat = get("heat")[0] * rate * ELECTRONVOLT
        life = 30 * limits["capacity_factor"] * YEAR
        out = {"keff": state.keff.n, "keff_error": state.keff.s}
        for i, (where, room) in enumerate((("vessel", inside), ("guard", guard), ("gas", gas))):
            for j, kind in enumerate(("thermal", "middle", "fast")):
                out[f"{where}_{kind}_flux"] = flux[3 * i + j] * rate / room
                out[f"{where}_{kind}_error"] = error[3 * i + j] / max(flux[3 * i + j], 1e-30)
        steel = 8.86e24 * 0.6022 / 61.5  # atoms per cm3, mean mass of Hastelloy N
        out |= {
            "vessel_fast_fluence_30_years": out["vessel_fast_flux"] * life,
            "vessel_helium_appm_30_years_without_nickel_59": get("helium")[0][0] * rate / inside * life / steel * 1e6,
            "vessel_heat_inside_W_cm3": heat[0] / inside, "vessel_heat_mean_W_cm3": (heat[0] + heat[1]) / (inside + vessel),
            "vessel_heat_kW": (heat[0] + heat[1]) / 1e3, "guard_heat_kW": heat[2] / 1e3, "concrete_heat_kW": heat[3] / 1e3,
            "carbon14_GBq_a_year": get("carbon14")[0][0] * rate * YEAR * limits["capacity_factor"] * math.log(2) / 5700 / YEAR / 1e9,
            # without multiply_density the score is b cm per source neutron
            "argon41_GBq_for_1_ppm": get("argon41")[0][0] * rate * 1e-6 * 1.013e5 / 1.381e-23 / 370 * 1e-6 * 1e-24 / 1e9,
            "tritium_atoms_per_fission_neutron": get("tritium")[0][0],
            "tritium_Ci_a_day": get("tritium")[0][0] * rate * 86400 * math.log(2) / (12.32 * YEAR) / 3.7e10,
        }
        return out


def main():
    kept = sys.argv[1:] == ["--rods"]  # the fluxes outside stay as they are in the file
    with ProcessPoolExecutor(3) as pool:
        far = None if kept else pool.submit(outside, 0.00635)  # the gap of that time, without a layer
        rows = dict(zip(RODS, pool.map(reactivity, RODS), strict=True))
        far = tomllib.loads((HERE / "surroundings.toml").read_text(encoding="utf-8"))["outside"] if kept else far.result()
    lines = ["# Written by surroundings.py. OpenMC, fresh salt. Fluxes per cm2 and s, errors relative."]
    lines += ["[rods]", f"radius_cm = {RADIUS}", f"circle_cm = {RING}", *(f"{n} = [{k:.5f}, {s:.5f}]" for n, (k, s) in rows.items())]
    lines += ["[outside]", *(f"{k} = {v:.4g}" for k, v in far.items())]
    (HERE / "surroundings.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
