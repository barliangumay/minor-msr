"""Neutrons and gamma rays through the openings for rods, pumps and coolant pipes. Writes other_openings.toml. OpenMC.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/other_openings.py [--trial] [part ...]

First the whole plant of above_core.py: what reaches the underside of the cover is stored. Then one opening alone, with
what was stored near the axis spread evenly under it, a share of it right under the hole. Weight windows carry the
particles through solid concrete. Parts: below.KIND, SHAPE.KIND. Targets Y1 to Y5: docs/design/design-review.md, fortieth round.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import openmc

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import above_core as plant  # noqa: E402

from minor.data.fission import ELECTRONVOLT  # noqa: E402
from minor.design.activation import through_gap  # noqa: E402
from minor.design.integral import build  # noqa: E402
from minor.design.smr import load_limits  # noqa: E402

MANY = 0.1 if plant.TRIAL else 1.0
WORK = HERE / "work" / ("openings_trial" if plant.TRIAL else "openings")
NEAR = 100.0  # cm from the axis: rods and pumps stand inside this circle, between the modules
WIDE = 120.0  # cm, radius of the model of one opening; a mirror stands there
BLOCK = 50.0  # cm, height of the block on the deck
STEP = 5.0  # cm by which the upper half of a plug is wider
PIPE, PIPE_HOLE, PIPE_NARROW = 15.0, 25.0, 18.0  # cm, radii
SHARE = 0.5  # of the particles that start under the hole
LENGTH = 12.0  # cm of concrete for a fall by e in the weight windows
CAP = 6_000_000  # stored particles, at most
KINDS = plant.KINDS
SHAPES = ("deck", "rod_open", "rod_stepped", "rod_covered", "pump_open", "pump_stepped", "pump_covered", "pipe", "rod_closed", "pump_collar", "pipe_narrow", "pump_collar_covered")
ATTENUATION = ((0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0), (0.17, 0.0877, 0.0637, 0.0517, 0.0445, 0.0363, 0.0317, 0.0287, 0.0268, 0.0243, 0.0229))  # MeV, cm^2/g of concrete, NIST, rounded
SPARE = ("rod_covered", "pump_covered")  # only when asked for: the rule takes the simplest shape that holds
# particles in each of 40 batches behind an opening; neutrons that go through solid concrete take the most time
NEUTRONS, PHOTONS = {"deck": 200_000, "rod_open": 250_000, "pump_open": 250_000, "pipe": 500_000, "pipe_narrow": 500_000}, 250_000
# particles and batches of the whole plant, for about a million stored ones each
FIRST = {"core": (200_000, 150, 40), "delayed": (100_000, 20, 0), "gamma_running": (500_000, 20, 0), "gamma_after_a_day": (500_000, 20, 0)}


def below(kind: str) -> dict:
    """The whole plant up to the underside of the cover; the stored particles go to WORK."""
    whole, named, volumes, split = plant.geometry("bent")
    under = next(s for s in named["cover"].region.get_surfaces().values() if isinstance(s, openmc.ZPlane) and abs(s.z0 - 100 * build()["size"]["cover"]) < 1e-6)
    settings = whole.settings
    settings.photon_transport = True
    settings.surf_source_write = {"surface_ids": [under.id], "max_particles": CAP, "cellto": named["cover"].id}
    particles, settings.batches, settings.inactive = FIRST[kind]
    settings.particles = int(MANY * particles)
    power = openmc.Tally(name="power")
    power.scores = ["kappa-fission"]
    whole.tallies = openmc.Tallies([power] if kind == "core" else [])
    if kind != "core":
        settings.run_mode, settings.create_fission_neutrons = "fixed source", False
        settings.source, strength = plant.sources(kind, named, volumes, split)
    with tempfile.TemporaryDirectory() as folder:
        with openmc.StatePoint(whole.run(cwd=folder, output=False, threads=plant.THREADS)) as state:
            if kind == "core":
                strength = load_limits()["thermal_power"] / ELECTRONVOLT / state.get_tally(name="power").mean.ravel()[0]
        with h5py.File(Path(folder) / "surface_source.h5") as file:
            sites = file["source_bank"][:]
    assert len(sites) < CAP, "the store is full, so the rates would be too low"
    histories = settings.particles * (settings.batches - settings.inactive)
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / f"{kind}.npy", sites)
    close = np.hypot(sites["r"]["x"], sites["r"]["y"]) < NEAR
    weight = sites["wgt"]
    return {"strength": strength, "histories": histories, "stored": len(sites), "stored_near": int(close.sum()),
            "near_error": math.sqrt((weight[close] ** 2).sum()) / weight[close].sum(),
            "per_s": weight.sum() / histories * strength, "near_per_s": weight[close].sum() / histories * strength}


def spread(sites, hole: float, share: float, rng) -> np.ndarray:
    """The stored particles near the axis, even over the circle of the model, `share` of them under the hole. Mean weight 1."""
    sites = sites[np.hypot(sites["r"]["x"], sites["r"]["y"]) < NEAR]
    sites = rng.permutation(np.tile(sites, max(1, math.ceil(400_000 / len(sites)))))
    inside = rng.random(len(sites)) < share
    low, high = np.where(inside, 0.0, hole**2), np.where(inside, hole**2, WIDE**2)
    radius, angle = np.sqrt(low + (high - low) * rng.random(len(sites))), 2 * math.pi * rng.random(len(sites))
    sites["r"]["x"], sites["r"]["y"] = radius * np.cos(angle), radius * np.sin(angle)
    part = (hole / WIDE) ** 2
    sites["wgt"] *= np.where(inside, part / share, (1 - part) / (1 - share))
    sites["wgt"] /= sites["wgt"].mean()
    return sites


def materials():
    concrete = openmc.Material(name="magnetite concrete", temperature=294)  # as in above_core.py
    for element, share in (("H", 0.0031), ("O", 0.3305), ("Mg", 0.0093), ("Al", 0.0235), ("Si", 0.0258), ("Ca", 0.0710), ("Ti", 0.0543), ("Fe", 0.4806)):
        concrete.add_element(element, share, "wo")
    concrete.set_density("g/cm3", 3.5)
    borated = concrete.clone()
    borated.name = "borated concrete"
    borated.add_element("B", 0.01, "wo")
    steel = openmc.Material(name="steel", temperature=294)
    steel.add_element("Fe", 1.0)
    steel.set_density("g/cm3", 7.85)
    gas = openmc.Material(name="nitrogen", temperature=294)
    gas.add_nuclide("N14", 1.0)
    gas.set_density("g/cm3", 1.1e-3)
    coolant = openmc.Material(name="coolant", temperature=600)
    for element, share in (("Na", 1.0), ("B", 0.92), ("F", 0.92 * 4 + 0.08)):
        coolant.add_element(element, share, "ao")
    coolant.set_density("g/cm3", plant.load_salt("nabf4_naf_coolant").density(787.3) / 1000)
    return concrete, borated, steel, gas, coolant


def upwards(shape: str):
    """Cover, pipe space and deck round one opening. Cells, cell of the dose, radius of the hole in the cover."""
    size = {k: 100 * v for k, v in build()["size"].items()}
    concrete, borated, steel, gas, _ = materials()
    cover, top, deck, ground = size["cover"], size["cover"] + 15, size["ground"] - size["deck"], size["ground"]
    z = [openmc.ZPlane(v) for v in (cover - 1, cover, top, deck, (deck + ground) / 2, ground, ground + BLOCK, ground + BLOCK + 50, ground + BLOCK + 100)]
    z[0].boundary_type = z[-1].boundary_type = "vacuum"
    edge = openmc.ZCylinder(r=WIDE, boundary_type="reflective")
    what, _, kind = shape.partition("_")
    covered, collar = kind in ("covered", "closed", "collar_covered"), "collar" in kind
    # radii from the axis outwards: moving part, its gap, plug, gap of the plug
    rod, gap, plug = {"deck": (0, 0, 0), "rod": (1.5, 0.2, 5.4), "pump": (5.0, 0.2, 24.0)}[what]
    outer = {"deck": 0, "rod": 5.6, "pump": 25.0}[what]
    if shape == "rod_open":
        gap, plug = outer - rod, outer
    cells, full = [], -edge
    layers = [(z[0], z[1], gas, 0.0), (z[1], z[2], steel, 0.0), (z[2], z[3], gas, None), (z[3], z[4], concrete, 0.0), (z[4], z[5], concrete, 0.0 if kind in ("", "open") else STEP)]
    for low, high, fill, wider in layers:
        between = +low & -high & full
        if what == "deck" or fill is gas and wider == 0.0:
            cells.append(openmc.Cell(fill=fill, region=between))
            continue
        thick = rod + (STEP if collar and wider else 0.0)
        radii = [(thick, steel), (thick + gap, gas)]
        if wider is not None:
            radii += [(plug + wider, steel if fill is steel else concrete), (outer + wider, gas)]
        before = None
        for radius, inner in radii:
            if before is not None and radius <= before.r:
                continue
            surface = openmc.ZCylinder(r=radius)
            cells.append(openmc.Cell(fill=inner, region=between & -surface & (+before if before is not None else -edge)))
            before = surface
        cells.append(openmc.Cell(fill=fill, region=between & +before))
    above = rod + STEP * collar
    first = openmc.ZCylinder(r=max(above, 0.01))
    hole = openmc.ZCylinder(r=above + 0.2 if what != "deck" else 0.02)
    block = +z[5] & -z[6]
    closed = kind == "closed"
    cells += [openmc.Cell(fill=borated if closed else steel if what != "deck" else gas, region=block & -first), openmc.Cell(fill=borated if closed else gas, region=block & +first & -hole)]
    if covered:
        cells.append(openmc.Cell(fill=borated, region=block & +hole & full))
        start, end = z[6], z[7]
    else:
        start, end = z[5], z[6]
    wide = openmc.ZCylinder(r=WIDE - 1 if what == "deck" else max(outer + STEP, 15.0))  # the dose is a mean over this circle, 0.5 m high
    there = openmc.Cell(name="dose", fill=gas, region=+start & -end & -wide)
    if not covered:
        there.region = there.region & +hole if what != "deck" else there.region & +hole
        cells.append(openmc.Cell(fill=gas, region=block & +wide & full))
        cells.append(openmc.Cell(fill=gas, region=+z[6] & -z[8] & full))
    else:
        cells.append(openmc.Cell(fill=gas, region=+z[6] & -z[7] & +wide & full))
        cells.append(openmc.Cell(fill=gas, region=+z[7] & -z[8] & full))
    cells.append(there)
    inside = hole.r if what == "deck" and not covered else (hole.r if not covered else 0.0)
    there.volume = math.pi * (wide.r**2 - inside**2) * 50
    if kind == "open":
        mesh = None  # most of the dose comes straight up the gap
    else:
        mesh = openmc.CylindricalMesh(r_grid=(0.0, WIDE) if what == "deck" else (0.0, outer + STEP + 15, outer + STEP + 40, WIDE), z_grid=np.linspace(deck, ground + BLOCK * covered, 20 + 5 * covered),
                                      phi_grid=(0, 2 * math.pi))
    return cells, there, max(outer, 5.0), mesh


def outwards(wide: float):
    """Cover, pipe space, deck and the wall of the silo with four coolant pipes. `wide`, cm: radius of their holes. The same returns as `upwards`."""
    size = {k: 100 * v for k, v in build()["size"].items()}
    concrete, _, steel, gas, coolant = materials()
    cover, top, deck = size["cover"], size["cover"] + 15, size["ground"] - size["deck"]
    far = size["pit"] + 100 * 2.2
    z = [openmc.ZPlane(v) for v in (cover - 1, cover, top, deck, deck + 60)]
    pit, wall, beyond = openmc.ZCylinder(r=size["pit"]), openmc.ZCylinder(r=far), openmc.ZCylinder(r=far + 100, boundary_type="vacuum")
    z[0].boundary_type = z[-1].boundary_type = "vacuum"
    middle = (top + deck) / 2
    room, pipes, holes, rings = +z[2] & -z[3], [], [], []
    begin = openmc.ZCylinder(r=size["pit"] - 100)  # the pipes begin here, where they come from the modules
    end = openmc.ZCylinder(r=far + 50)
    for surface, side in ((openmc.XCylinder, openmc.XPlane(0)), (openmc.YCylinder, openmc.YPlane(0))):
        args = {"z0": middle}
        pipe, hole, ring = (surface(r=x, **args) for x in (PIPE, wide, PIPE_HOLE))
        for half in (+side, -side):
            pipes.append(-pipe & half)
            holes.append(-hole & +pipe & half)
            rings.append(-ring & +pipe & half)
    pipe, hole, ring = openmc.Union(pipes), openmc.Union(holes), openmc.Union(rings)
    there = openmc.Cell(name="dose", fill=gas, region=ring & +wall & -end)  # the same place for every width
    there.volume = 4 * math.pi * (PIPE_HOLE**2 - PIPE**2) * 50
    solid = ~pipe & ~hole
    cells = [openmc.Cell(fill=gas, region=+z[0] & -z[1] & -beyond), openmc.Cell(fill=steel, region=+z[1] & -z[2] & -pit), openmc.Cell(fill=concrete, region=+z[1] & -z[2] & +pit & -beyond),
             openmc.Cell(fill=concrete, region=+z[3] & -z[4] & -beyond), openmc.Cell(fill=gas, region=room & -begin),
             openmc.Cell(fill=coolant, region=room & +begin & -beyond & pipe), openmc.Cell(fill=gas, region=room & +begin & -wall & hole), openmc.Cell(fill=gas, region=room & +begin & -pit & solid),
             openmc.Cell(fill=concrete, region=room & +pit & -wall & solid), openmc.Cell(fill=gas, region=room & +wall & -end & ~pipe & ~ring), openmc.Cell(fill=gas, region=room & +end & -beyond & ~pipe), there]
    return cells, there, 0.0, None


def windows(mesh, shape: str, hole: float) -> list:
    """Weight windows that fall with the height in the deck. Fixed, and with a floor: windows that OpenMC finds by itself
    split each particle that comes straight up a gap millions of times and fill the memory."""
    light = (hole / WIDE) ** 2 / SHARE  # weight of a particle that starts under the hole
    beside = np.array([1.0]) if shape == "deck" else np.array([light, math.sqrt(light), 1.0])
    height = (mesh.z_grid[1:] + mesh.z_grid[:-1]) / 2 - mesh.z_grid[0]
    fall = np.maximum(np.exp(-height / LENGTH), 1e-7 if shape == "deck" else 1e-3)
    bounds = 0.3 * beside[:, None, None, None] * fall[None, None, :, None]
    return [openmc.WeightWindows(mesh, bounds, upper_bound_ratio=5.0, particle_type=p, max_split=10) for p in ("neutron", "photon")]


def through(shape: str, kind: str, rates: dict) -> dict:
    """Dose behind one opening, Sv/h, with the error of this run."""
    cells, there, hole, mesh = outwards(PIPE_NARROW if shape == "pipe_narrow" else PIPE_HOLE) if "pipe" in shape else upwards(shape)
    sites = np.load(WORK / f"{kind}.npy")
    rng = np.random.default_rng(1)
    if "pipe" in shape:
        entering = rates["per_s"]
        sites["wgt"] /= sites["wgt"].mean()
    else:
        entering = rates["near_per_s"] * (WIDE / NEAR) ** 2
        sites = spread(sites, hole, SHARE, rng)
    sites["r"]["z"] = 100 * build()["size"]["cover"] - 1e-4
    geometry = openmc.Geometry(cells)
    settings = openmc.Settings()
    settings.run_mode, settings.photon_transport, settings.temperature = "fixed source", True, {"method": "nearest", "tolerance": 400}
    settings.particles, settings.batches = int(MANY * (PHOTONS * (5 if shape == "deck" else 1) if "gamma" in kind else NEUTRONS.get(shape, 120_000))), 40
    if mesh is not None:
        settings.weight_windows, settings.weight_windows_on = windows(mesh, shape, hole), True
        settings.weight_window_checkpoints = {"collision": True, "surface": True}
    row = {}
    with tempfile.TemporaryDirectory() as folder:
        with h5py.File(Path(folder) / "source.h5", "w") as file:
            file.attrs["filetype"], file.attrs["version"] = np.bytes_("source"), np.array([18, 2])  # particles by their PDG numbers
            file.create_dataset("source_bank", data=sites)
        settings.source = openmc.FileSource(Path(folder) / "source.h5")
        model = openmc.Model(geometry, openmc.Materials(geometry.get_all_materials().values()), settings, plant.dose_tallies(there))
        with openmc.StatePoint(model.run(cwd=folder, output=False, threads=plant.THREADS)) as state:
            for particle in ("neutron", "photon"):
                tally = state.get_tally(name=particle)
                scale = entering / there.volume * 1e-12 * 3600
                row[f"dose_{particle}"], row[f"dose_{particle}_error"] = float(tally.mean.ravel()[0]) * scale, float(tally.std_dev.ravel()[0]) * scale
    return row


def straight(kind: str, rod: float, gap: float, circle: float, block: bool, rates: dict) -> float:
    """Dose, Sv/h, over a circle of that radius, of what flies straight up a gap round a rod without touching anything.

    Hardly any particle of OpenMC finds a gap of 2 mm. The stored ones that go nearly upwards give the brightness of the
    cover, and pairs of points in the gap the share that see each other past the rod. `block`: 0.5 m of concrete on top."""
    near = {"core": 0.99}.get(kind, 0.95)  # cosine; what the core sends up is a narrow beam
    sites = np.load(WORK / f"{kind}.npy")
    sites = sites[(np.hypot(sites["r"]["x"], sites["r"]["y"]) < NEAR) & (sites["u"]["z"] > near)]
    dose = 0.0
    for name, code in (("neutron", 2112), ("photon", 22)):
        energy, factor = openmc.data.dose_coefficients(name, "ISO")
        some = sites[sites["particle"] == code]
        each = some["wgt"] * np.exp(np.interp(np.log(some["E"]), np.log(energy), np.log(factor))) / some["u"]["z"]
        if block:
            mev = some["E"] / 1e6
            depth = BLOCK * 3.5 * (np.interp(mev, *ATTENUATION) if name == "photon" else 0.03)  # neutrons: removal, cm^2/g
            each = each * np.exp(-depth) * (1 + depth)  # the bracket for scattered ones
        dose += each.sum()
    size = build()["size"]
    length = 100 * (size["ground"] - size["cover"]) + BLOCK * block
    bright = dose / rates["histories"] * rates["strength"] / (math.pi * NEAR**2) / (2 * math.pi * (1 - near))
    return float(bright * through_gap(rod, gap, length) / (math.pi * circle**2) * 1e-12 * 3600)


# straight ways: rod or shaft, gap, circle of the dose, cm, block on top. Shapes that are not here have none
STRAIGHT = {"rod_open": (1.5, 4.1, 15, False), "rod_stepped": (1.5, 0.2, 15, False), "rod_closed": (1.5, 0.2, 15, True),
            "pump_stepped": (5.0, 0.2, 30, False)}


def main():
    asked = [x for x in sys.argv[1:] if not x.startswith("--")]
    store = WORK / "rows.json"
    WORK.mkdir(parents=True, exist_ok=True)
    rows = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    names = [f"{shape}.{kind}" for shape in ("below", *SHAPES) for kind in KINDS]
    for name in names:
        shape, kind = name.split(".")
        if name in rows or shape in SPARE and shape not in asked or asked and not {name, shape, kind} & set(asked):
            continue
        row = below(kind) if shape == "below" else through(shape, kind, rows[f"below.{kind}"])
        rows[name] = {k: float(v) for k, v in row.items()}
        print(name, {k: f"{v:.3g}" for k, v in rows[name].items()}, flush=True)
        store.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    found = [shape for shape in SHAPES if all(f"{shape}.{kind}" in rows for kind in KINDS)]
    if not set(SHAPES) - set(SPARE) <= set(found):
        return
    lines = ["# Written by other_openings.py. Particles per s; Sv/h. Targets Y1 to Y5 in docs/design/design-review.md, fortieth round."]
    for shape in found:
        lines += [f"\n[{shape}]"]
        for when, kinds in (("running", KINDS[:3]), ("after_a_day", KINDS[3:])):
            dose = {p: sum(rows[f"{shape}.{k}"][f"dose_{p}"] for k in kinds) for p in ("neutron", "photon")}
            close = {k: rows[f"below.{k}"]["near_error"] * sum(rows[f"{shape}.{k}"][f"dose_{p}"] for p in dose) for k in kinds}
            error = math.hypot(*close.values(), *(rows[f"{shape}.{k}"][f"dose_{p}_error"] for k in kinds for p in dose))
            lines += [f"{when} = {sum(dose.values()):.4g}", f"{when}_error = {error:.2g}", *(f"{when}_{p} = {v:.4g}" for p, v in dose.items())]
    for shape, (rod, gap, circle, block) in STRAIGHT.items():
        beam = {k: straight(k, rod, gap, circle, block, rows[f"below.{k}"]) for k in KINDS}
        lines += [f"\n[straight.{shape}]  # up the gap without a collision; not in the values above unless OpenMC found it", f"running = {sum(beam[k] for k in KINDS[:3]):.4g}", f"after_a_day = {beam[KINDS[3]]:.4g}",
                  *(f"{k} = {v:.4g}" for k, v in beam.items())]
    for name, row in rows.items():
        lines += [f"\n[parts.{name}]", *(f"{k} = {v:.5g}" for k, v in row.items())]
    print("\n".join(lines[: lines.index("\n[parts.below.core]")]))
    if not plant.TRIAL:
        (HERE / "other_openings.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
