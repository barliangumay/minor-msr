"""Neutrons and gamma rays over the core: activity of the coolant salt, and radiation up the shafts of the cooling gas.
Writes above_core.toml. OpenMC.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/above_core.py [--trial]

Core, reflector and rings as in surroundings.py, with plate, six modules, pump bowls, cover, deck, pit and six shafts on top.
Coils are an even mix of tubes and both salts. Sources: fissions in the core, delayed neutrons of the fuel over the core, and
gamma rays of the fission products in that fuel. Shafts in two steps: what enters them is stored, then followed upwards alone.
Targets W1 to W5: docs/design/design-review.md, thirteenth round.
"""

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import openmc
import openmc.data
import openmc.deplete

from minor.adapters.openmc_msre import _materials, load_spec
from minor.adapters.openmc_smr import enriched
from minor.data.fission import ELECTRONVOLT
from minor.data.salt import load_salt
from minor.design import activation as a
from minor.design.integral import build
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from surroundings import WARM, model  # noqa: E402

THREADS = int(os.environ.get("THREADS", "9"))
TRIAL = "--trial" in sys.argv
MANY = 0.1 if TRIAL else 1.0
SLOT = 0.7  # m of concrete between pit and shaft
FISSION = 200e6 * ELECTRONVOLT
DAY = 86400.0
FUEL_FLOW_TIME = {"plenum": 0.2, "riser": 0.7016, "bowls": 0.7927, "coils": 2.169}  # m^3, on the way of the fuel up and down again
# number per decay, 1/cm in salt and in concrete of 2.3 g/cm^3, Sv cm^2; NIST XCOM and ICRP 74, rounded
PHOTONS = {"Na24": [(1.0, 0.097, 0.128, 6.5e-12), (1.0, 0.068, 0.0872, 1.06e-11)], "N16": [(0.67, 0.044, 0.0612, 1.78e-11)], "F20": [(1.0, 0.090, 0.116, 7.4e-12)],
           "O19": [(0.97, 0.10, 0.13, 6.4e-12)], "Na22": [(0.999, 0.10, 0.133, 6.1e-12), (1.8, 0.165, 0.200, 2.6e-12)]}
HALF = {"Na24": 14.96 * 3600, "N16": 7.13, "F20": 11.07, "O19": 26.9, "Na22": 2.602 * 365.25 * DAY}


def fission_photons(removed: float, wait: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bins in eV, photons and eV per fission and bin given off by the products in the salt, `wait` s after a long run."""
    from offgas import METAL_TIME, Chain

    chain = Chain("U235")
    atoms = chain.steady(chain.source, chain.gas / removed + chain.metal / METAL_TIME)
    if wait:
        from openmc.deplete.cram import CRAM48
        from scipy.sparse import csc_matrix

        atoms = np.maximum(CRAM48(csc_matrix(chain.matrix), atoms, wait), 0.0)  # rounding leaves values like -1e-55
    return photon_bins(chain, atoms)


def photon_bins(chain, atoms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Photons and eV per s and bin that `atoms` of an `offgas.Chain` give off."""
    edges = np.concatenate([[1e4], np.linspace(1e5, 6e6, 60)])
    number, energy = np.zeros(60), np.zeros(60)
    for _, count, nuclide in zip(chain.names, atoms, chain.active, strict=True):
        for source in [nuclide.sources["photon"]] if "photon" in nuclide.sources else []:
            parts = [(1.0, source)] if not isinstance(source, openmc.stats.Mixture) else list(zip(source.probability, source.distribution, strict=True))
            for share, part in parts:
                x, p = np.asarray(part.x), np.asarray(part.p)
                if isinstance(part, openmc.stats.Tabular):
                    x, p = (x[1:] + x[:-1]) / 2, (p[:-1] if part.interpolation == "histogram" else (p[1:] + p[:-1]) / 2)[: len(x) - 1] * np.diff(x)
                number += count * share * np.histogram(x, edges, weights=p)[0]
                energy += count * share * np.histogram(x, edges, weights=p * x)[0]
    return edges, number, energy


# where the slots of the shafts lie in the pit: "top", under the flange beside the coils, as drawn so far; "low", under the coils,
# with the pit above them filled with borated concrete, since the gas has no work to do there; "bent", as "low", and each shaft
# goes 1.5 m outwards through a gallery of 1 m half way up, so that nothing sees the mouth from below
def geometry(slots_at: str, only_shafts=False):
    """The whole plant round the core, or the shafts alone with the pit as a hole that takes everything."""
    built = build()
    size, coil, spec = built["size"], built["coil"], enriched(load_spec(), load_design()["core"]["enrichment"])
    steel = _materials(spec, WARM, WARM, traces=True)[2]
    concrete = openmc.Material(name="magnetite concrete", temperature=294)  # typical mix, by weight, assumed
    for element, share in (("H", 0.0031), ("O", 0.3305), ("Mg", 0.0093), ("Al", 0.0235), ("Si", 0.0258), ("Ca", 0.0710), ("Ti", 0.0543), ("Fe", 0.4806)):
        concrete.add_element(element, share, "wo")
    concrete.set_density("g/cm3", 3.5)
    gas = openmc.Material(name="nitrogen", temperature=500)
    gas.add_nuclide("N14", 1.0)
    gas.set_density("g/cm3", 7e-4)
    borated = concrete.clone()
    borated.name = "borated concrete"
    borated.add_element("B", 0.01, "wo")
    ground, slot_top = size["ground"], size["cover"] - 0.75 if slots_at == "top" else size["end"]
    slot_low, shaft_in, shaft_out = slot_top - 1.0, size["pit"] + SLOT, size["pit"] + SLOT + size["shaft_depth"]
    z = {name: openmc.ZPlane(100 * v) for name, v in {"slot_low": slot_low, "slot_top": slot_top, "ground": ground, "mouth": ground + 0.5}.items()}
    roof = openmc.ZPlane(100 * (ground + 3), boundary_type="vacuum")
    find = lambda r: next(s for s in surfaces if isinstance(s, openmc.ZCylinder) and abs(s.r - 100 * r) < 1e-6)  # noqa: E731
    if only_shafts:
        pit = openmc.ZCylinder(r=100 * size["pit"], boundary_type="vacuum")
    else:
        core = model(WARM, around=True, layer=size["layer"])
        core.tallies = openmc.Tallies()
        surfaces = list(core.geometry.get_all_surfaces().values())
        pit = find(size["pit"])
    aside = size["shaft_depth"] + SLOT if slots_at == "bent" else 0.0
    halfway = (slot_top + ground) / 2
    gallery_low, gallery_top = openmc.ZPlane(100 * (halfway - 0.5)), openmc.ZPlane(100 * (halfway + 0.5))
    outside = openmc.ZCylinder(r=100 * (6.6 + aside), boundary_type="vacuum")
    slots, shafts, bent = [], [], []
    for k in range(6):
        turn = math.radians(30 + 60 * k)
        c, s = math.cos(turn), math.sin(turn)
        along = lambda d, c=c, s=s: openmc.Plane(a=c, b=s, d=100 * d)  # noqa: E731
        across = [openmc.Plane(a=-s, b=c, d=100 * d) for d in (-size["shaft_width"] / 2, size["shaft_width"] / 2)]
        near, far, front = along(shaft_in), along(shaft_out), along(0.0)
        wide = +across[0] & -across[1] & +front
        slots.append(wide & +pit & -near & +z["slot_low"] & -z["slot_top"])
        if aside:
            near_up, far_up = along(shaft_in + aside), along(shaft_out + aside)
            bent.append((wide & +near & -far & +z["slot_low"] & -gallery_top) | (wide & +near & -far_up & +gallery_low & -gallery_top) | (wide & +near_up & -far_up & +gallery_low & -z["ground"]))
            shafts.append((wide & +near_up & -far_up, k))
        else:
            shafts.append((wide & +near & -far, k))
    slot = openmc.Cell(name="slots", fill=gas, region=openmc.Union(slots))
    up = openmc.Union([region for region, _ in shafts])
    shaft = openmc.Cell(name="shafts", fill=gas, region=openmc.Union(bent) if aside else up & +z["slot_low"] & -z["ground"])
    mouth = openmc.Cell(name="mouth", fill=gas, region=up & +z["ground"] & -z["mouth"])
    mouth.volume = 6 * 100**3 * size["shaft_depth"] * size["shaft_width"] * 0.5
    low = openmc.ZPlane(-100 * size["end"] if not only_shafts else 100 * (slot_low - 1.0), boundary_type="vacuum")
    wall = openmc.Cell(name="silo", fill=concrete, region=+pit & -outside & +low & -z["ground"] & ~slot.region & ~shaft.region)
    hall = openmc.Cell(name="hall", fill=gas, region=-outside & +z["ground"] & -roof & ~mouth.region if not only_shafts else +pit & -outside & +z["ground"] & -roof & ~mouth.region)
    cells = [slot, shaft, mouth, wall, hall]
    if only_shafts:
        return openmc.Geometry(cells), {"mouth": mouth, "slots": slot, "pit": pit}

    # core and rings, opened at the top
    high = next(s for s in surfaces if isinstance(s, openmc.ZPlane) and s.boundary_type == "vacuum" and s.z0 > 0)
    high.boundary_type = "transmission"
    kept = [c for c in core.geometry.root_universe.cells.values() if c.name not in ("concrete",)]
    salt = next(c.fill for c in kept if c.name == "standoff")
    coolant = openmc.Material(name="coolant", temperature=850)
    total = 0.92 * 2 + 0.08 + 0.92 * 4  # NaBF4-NaF 92-8: atoms per mol of mixture, Na, B, F
    for element, share in (("Na", 1.0), ("B", 0.92), ("F", 0.92 * 4 + 0.08)):
        coolant.add_element(element, share / total, "ao")
    coolant.set_density("g/cm3", load_salt("nabf4_naf_coolant").density(787.3) / 1000)
    inside, outer, tall = coil.first / 2 - coil.across / 2, coil.shell / 2, size["coil_high"] - size["coil_low"]
    room = math.pi * (outer**2 - inside**2) * tall
    fuel = coil.tube_volume / room
    metal = coil.area * coil.wall * (1 - coil.wall / coil.outer) / room
    mixed = openmc.Material.mix_materials([salt, steel, coolant], [fuel, metal, 1 - fuel - metal], "vo", name="coils")
    mixed.temperature = WARM
    levels = {n: openmc.ZPlane(100 * v) for n, v in {"plate": size["end"] + size["plate"], "coil_low": size["coil_low"], "coil_high": size["coil_high"], "bowl": size["surface"] - 0.775,
                                                      "surface": size["surface"], "cover": size["cover"], "cover_top": size["cover"] + 0.15, "deck": size["ground"] - size["deck"]}.items()}
    inner, vessel, guard_in, guard = find(size["inner"]), find(size["outer"]), find(size["guard"] - size["guard_wall"]), find(size["guard"])
    riser, bowls = openmc.ZCylinder(r=100 * size["riser"] / 2), openmc.ZCylinder(r=100 * math.sqrt(0.7927 / math.pi / 0.775))
    add = lambda name, fill, region: cells.append(openmc.Cell(name=name, fill=fill, region=region))  # noqa: E731
    add("plate", steel, +high & -levels["plate"] & -inner & +riser)
    add("riser", salt, +high & -levels["bowl"] & -riser)
    add("bowls", salt, +levels["bowl"] & -levels["surface"] & -bowls)
    space = -inner & +levels["plate"] & -levels["cover"] & ~(-riser & -levels["bowl"]) & ~(-bowls & +levels["bowl"] & -levels["surface"])
    coils, pipes = [], []
    for k in range(int(size["modules"])):
        x, y = (100 * size["module_circle"] * f(math.pi / 3 * k) for f in (math.cos, math.sin))
        big, small = openmc.ZCylinder(x0=x, y0=y, r=100 * outer), openmc.ZCylinder(x0=x, y0=y, r=100 * inside)
        coils.append(-big & +small & +levels["coil_low"] & -levels["coil_high"])
        pipes.append(-small & +levels["coil_low"] & -levels["cover"])
    add("coils", mixed, openmc.Union(coils))
    add("pipes", coolant, openmc.Union(pipes))
    add("helium", None, space & ~openmc.Union(coils) & ~openmc.Union(pipes))
    add("cover", steel, -pit & +levels["cover"] & -levels["cover_top"])
    add("upper vessel", steel, +inner & -vessel & +high & -levels["cover"])
    add("upper gap", None, +vessel & -guard_in & +high & -levels["cover"])
    add("upper guard", steel, +guard_in & -guard & +high & -levels["cover"])
    add("upper pit", gas if slots_at == "top" else borated, +guard & -pit & +high & -levels["cover"])
    add("pipe space", gas, -pit & +levels["cover_top"] & -levels["deck"])
    add("deck", concrete, -pit & +levels["deck"] & -z["ground"])
    named = {c.name: c for c in cells}
    named["pit"] = pit
    core.geometry = openmc.Geometry(kept + cells)
    core.materials = openmc.Materials(core.geometry.get_all_materials().values())
    volumes = {"coils": 6e6 * room, "riser": math.pi * (50 * size["riser"]) ** 2 * 100 * (size["surface"] - 0.775 - size["end"]), "bowls": 0.7927e6}
    return core, named, volumes, {"fuel": fuel, "metal": metal, "coolant_in_coils": 6 * room * (1 - fuel - metal) + 6 * math.pi * inside**2 * tall}


REACTIONS = {"Na24": ("Na23", "(n,gamma)"), "Na22": ("Na23", "(n,2n)"), "F20": ("F19", "(n,gamma)"), "N16": ("F19", "(n,a)"), "O19": ("F19", "(n,p)"), "boron_10": ("B10", "(n,a)")}


def tallies(named) -> openmc.Tallies:
    out = openmc.Tallies()
    wet = openmc.CellFilter([named["coils"], named["pipes"]])
    for name, (nuclide, score) in REACTIONS.items():
        tally = openmc.Tally(name=name)
        tally.filters, tally.nuclides, tally.scores = [openmc.ParticleFilter(["neutron"]), wet], [nuclide], [score]
        out.append(tally)
    tally = openmc.Tally(name="power")
    tally.scores = ["kappa-fission"]
    out.append(tally)
    tally = openmc.Tally(name="fission")
    tally.filters, tally.scores = [openmc.CellFilter([named["coils"]])], ["nu-fission"]
    out.append(tally)
    return out


def dose_tallies(cell) -> openmc.Tallies:
    out = openmc.Tallies()
    for particle in ("neutron", "photon"):
        energy, factor = openmc.data.dose_coefficients(particle, "ISO")
        tally = openmc.Tally(name=particle)
        tally.filters = [openmc.ParticleFilter([particle]), openmc.CellFilter([cell]), openmc.EnergyFunctionFilter(energy, factor)]
        tally.scores = ["flux"]
        out.append(tally)
    return out


def sources(kind: str, named, volumes, split) -> tuple[list, float]:
    """OpenMC sources of the fuel over the core and their whole strength in particles per s."""
    built, limits = build(), load_limits()
    fissions = limits["thermal_power"] / FISSION
    flow = built["flow"] / load_salt("msre_fuel").density(889)
    outside = built["outside"]
    if kind == "delayed":
        kinetics = load_design()["kinetics"]
        shares = np.array(kinetics["delayed_fractions"]) / sum(kinetics["delayed_fractions"])
        begin, rate = FUEL_FLOW_TIME["plenum"] / flow, {}
        for part in ("riser", "bowls", "coils"):
            end = begin + FUEL_FLOW_TIME[part] / flow
            each = 0.0
            for share, decay in zip(shares, kinetics["decay_constants"], strict=True):
                start = a.precursors(fissions * a.DELAYED_PER_FISSION * share, decay, (built["fuel_volume"] - outside) / flow, outside / flow, flow)
                each += a.between(start, decay, begin, end)
            rate[part], begin = each * FUEL_FLOW_TIME[part], end
        energy, particle = openmc.stats.Maxwell(0.43e6 * 2 / 3), "neutron"
    else:
        from offgas import METAL_TIME  # noqa: F401  the same removal of metals

        edges, number, _ = fission_photons(208.0, DAY if kind == "gamma_after_a_day" else 0.0)
        rate = {part: fissions * number.sum() * FUEL_FLOW_TIME[part] / built["fuel_volume"] for part in ("riser", "bowls", "coils")}
        energy, particle = openmc.stats.Tabular(edges, np.append(number / np.diff(edges), 0.0), interpolation="histogram"), "photon"
        energy.normalize()
    size, found = built["size"], []
    whole = 100 * size["inner"]
    for part, (low, high) in {"riser": (size["end"], size["surface"] - 0.775), "bowls": (size["surface"] - 0.775, size["surface"]), "coils": (size["coil_low"], size["coil_high"])}.items():
        wide = {"riser": 20, "bowls": 60, "coils": whole}[part]
        found.append(openmc.IndependentSource(space=openmc.stats.Box((-wide, -wide, 100 * low), (wide, wide, 100 * high)), energy=energy, particle=particle, strength=rate[part],
                                              constraints={"domains": [named[part]]}))
    return found, sum(rate.values())


def first(kind: str, folder: Path, slots_at: str) -> dict:
    """The whole plant. Rates per s in the coolant, and the file of what enters the slots with its weight per s."""
    whole, named, volumes, split = geometry(slots_at)
    whole.tallies = tallies(named)
    settings = whole.settings
    settings.photon_transport = True
    settings.surf_source_write = {"surface_ids": [named["pit"].id], "max_particles": 3_000_000, "cellto": named["slots"].id}
    if kind != "core":
        found, strength = sources(kind, named, volumes, split)
        settings.run_mode, settings.source, settings.inactive = "fixed source", found, 0
        settings.create_fission_neutrons = False
        settings.particles, settings.batches = int(MANY * (400_000 if kind == "delayed" else 1_000_000)), 20
    else:
        settings.particles, settings.batches, settings.inactive = int(MANY * 60_000), 150, 40
    with openmc.StatePoint(whole.run(cwd=folder, output=False, threads=THREADS)) as state:
        get = lambda n: (state.get_tally(name=n).mean.ravel(), state.get_tally(name=n).std_dev.ravel())  # noqa: E731
        if kind == "core":
            strength = load_limits()["thermal_power"] / ELECTRONVOLT / get("power")[0][0]
        scale = strength if kind == "core" else 1.0  # OpenMC gives rates of a fixed source with its strength in them
        active = settings.batches - settings.inactive
        row = {"strength": strength, "histories": settings.particles * active}
        if "gamma" not in kind:
            for name in REACTIONS:
                mean, error = get(name)
                row[name], row[f"{name}_error"] = mean.sum() * scale, math.hypot(*error) * scale
            row["neutrons_of_fission_in_coils"] = get("fission")[0][0] * scale
        row["keff"] = state.keff.n if kind == "core" else 0.0
    sites = openmc.read_source_file(folder / "surface_source.h5")
    weight, squares = sum(s.wgt for s in sites), sum(s.wgt**2 for s in sites)
    row |= {"entered": len(sites), "entering_per_s": weight / row["histories"] * strength,
            "entering_error": math.sqrt(squares) / weight if len(sites) else 1.0}  # share; that of the second run comes on top
    for name, particle in (("neutrons", "neutron"), ("photons", "photon")):
        row[f"{name}_entering_per_s"] = sum(s.wgt for s in sites if str(s.particle).lower().endswith(particle)) / row["histories"] * strength
    return row


def second(folder: Path, entering: float, slots_at: str) -> dict:
    """What came into the slots, followed up the shafts. Sv/h at their mouths; the errors are those of this run alone."""
    if not entering:
        return {f"dose_{p}{e}": 0.0 for p in ("neutron", "photon") for e in ("", "_error")}
    shape, named = geometry(slots_at, only_shafts=True)
    settings = openmc.Settings()
    settings.run_mode, settings.particles, settings.batches, settings.photon_transport = "fixed source", int(MANY * 400_000), 20, True
    settings.source = openmc.FileSource(folder / "surface_source.h5")
    settings.temperature = {"method": "nearest", "tolerance": 400}
    away = folder / "up"
    away.mkdir()
    built = openmc.Model(shape, openmc.Materials(shape.get_all_materials().values()), settings, dose_tallies(named["mouth"]))
    row = {}
    with openmc.StatePoint(built.run(cwd=away, output=False, threads=THREADS)) as state:
        for particle in ("neutron", "photon"):
            tally = state.get_tally(name=particle)
            scale = entering / named["mouth"].volume * 1e-12 * 3600  # pSv cm^3 per particle
            row[f"dose_{particle}"], row[f"dose_{particle}_error"] = float(tally.mean.ravel()[0]) * scale, float(tally.std_dev.ravel()[0]) * scale
    return row


def coolant(core: dict, delayed: dict, split: dict) -> dict:
    """Activity in the coolant, walls round it, dose beside a pipe, boron used up."""
    import tomllib

    side = tomllib.loads((HERE / "coolant_side.toml").read_text(encoding="utf-8"))
    circuit, limits, design = load_circuit(), load_limits(), load_design()
    outer = design["coolant_loop"]
    volume = 2 * side["pipe_300_mm"]["volume_of_a_loop"] + split["coolant_in_coils"]
    salt = load_salt("nabf4_naf_coolant")
    flow = side_flow(limits, salt)
    out = {"volume": volume, "flow": flow, "loop_time": volume / flow, "coil_time": split["coolant_in_coils"] / flow}
    to_steam = outer["pipe_length"] / 2 / side["pipe_300_mm"]["speed"]
    whole = {}
    for name in PHOTONS:
        rate, decay = core[name] + delayed[name], math.log(2) / HALF[name]
        made = rate * (1 - math.exp(-decay * 30 * 365.25 * DAY * limits["capacity_factor"]))
        whole[name] = a.leaving(made, decay, out["coil_time"], out["loop_time"], flow) * math.exp(-decay * to_steam * (name not in ("Na24", "Na22")))
        out[f"{name}_made_per_s"], out[f"{name}_Bq_per_m3_at_the_steam_generator"] = rate, whole[name]
    out["Na24_Ci"] = whole["Na24"] * volume / 3.7e10
    dose = lambda x: sum(a.behind_wall(whole[n], PHOTONS[n], x) for n in PHOTONS)  # noqa: E731
    low, high = 0.1, 5.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if dose(middle) > 5e-6 else (low, middle)
    out["concrete"] = high
    for name in PHOTONS:
        out[f"share_of_{name}"] = a.behind_wall(whole[name], PHOTONS[name], high) / 5e-6
    beside = {n: a.beside_pipe(whole[n], PHOTONS[n], 0.15, 1.15) for n in PHOTONS}
    out["beside_pipe_running"] = sum(beside.values())
    for days in (1, 3, 5, 10):
        out[f"beside_pipe_after_{days}_days"] = sum(beside[n] * math.exp(-math.log(2) / HALF[n] * days * DAY) for n in PHOTONS)
    atoms = volume * salt.density(787.3) / (0.92 * 0.10981 + 0.08 * 0.04199) * 0.92 * 0.199 * 6.02214e23
    out["boron_10_used_in_30_years"] = (core["boron_10"] + delayed["boron_10"]) * 30 * 365.25 * DAY * limits["capacity_factor"] / atoms
    del circuit
    return out


def side_flow(limits: dict, salt) -> float:
    from minor.design.circuit import streams

    _, cold = streams(load_circuit(), limits)
    return cold.mass_flow * load_circuit().loops / salt.density((cold.inlet + cold.outlet) / 2)


PLACES = ("top", "low", "bent")
KINDS = ("core", "delayed", "gamma_running", "gamma_after_a_day")


def main():
    import json

    asked = [x for x in sys.argv[1:] if not x.startswith("--")]
    store = HERE / "work" / "above_core.json"  # finished parts
    store.parent.mkdir(exist_ok=True)
    rows = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    for place in PLACES:
        for kind in KINDS:
            name = f"{place}.{kind}"
            if name in rows and not TRIAL or asked and name not in asked:
                continue
            with tempfile.TemporaryDirectory() as folder:
                row = first(kind, Path(folder), place)
                row |= second(Path(folder), row["entering_per_s"], place)
            rows[name] = {k: float(v) for k, v in row.items()}
            print(name, {k: f"{v:.3g}" for k, v in row.items()}, flush=True)
            if not TRIAL:
                store.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    if len(rows) < len(PLACES) * len(KINDS):
        return
    split = geometry("top")[3]
    lines = ["# Written by above_core.py. Atoms, neutrons, photons per s; Bq/m^3; Sv/h; m. top, low, bent: where the slots of the shafts are, and their shape."]
    for name, row in rows.items():
        lines += [f"\n[{name}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    lines += ["\n[mix_of_the_coils]", *(f"{k} = {v:.5g}" for k, v in split.items())]
    lines += ["\n[coolant]", *(f"{k} = {v:.5g}" for k, v in coolant(rows["top.core"], rows["top.delayed"], split).items())]
    for place in PLACES:
        running = [(rows[f"{place}.{k}"][f"dose_{p}"], rows[f"{place}.{k}"][f"dose_{p}_error"]) for k in KINDS[:3] for p in ("neutron", "photon")]
        # few particles enter the slots: their number decides the error, not the second run
        share = {k: rows[f"{place}.{k}"].get("entering_error", 1 / math.sqrt(max(rows[f"{place}.{k}"]["entered"], 1))) for k in KINDS}
        each = [share[k] * sum(rows[f"{place}.{k}"][f"dose_{p}"] for p in ("neutron", "photon")) for k in KINDS[:3]]
        lines += [f"\n[shafts_{place}]", f"running = {sum(d for d, _ in running):.4g}", f"running_error = {math.hypot(*each, *(e for _, e in running)):.2g}", f"after_a_day = {rows[place + '.gamma_after_a_day']['dose_photon']:.4g}",
                  f"after_a_day_error = {math.hypot(share['gamma_after_a_day'] * rows[place + '.gamma_after_a_day']['dose_photon'], rows[place + '.gamma_after_a_day']['dose_photon_error']):.2g}"]
    print("\n".join(lines[-40:]))
    if not TRIAL:
        (HERE / "above_core.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
