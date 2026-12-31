"""Simplified OpenMC model of the MSRE first criticality experiment.

Flat vessel heads; no flow distributor. The sample basket, insulation, thermal shield and the
minor elements of INOR-8 are in the detailed model only. OpenMC is imported only where it is used,
so MINOR runs without it.
"""

import tomllib
from importlib.resources import files

import numpy as np


def load_spec() -> dict:
    path = files("minor.data") / "benchmarks" / "msre_criticality.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def salt_weight_percent(spec: dict) -> dict[str, float]:
    """Mass percent of every element (uranium by isotope) in the fuel salt."""
    salt = spec["salt"]
    percent = dict(salt["weight_percent"])
    uranium = percent.pop("U")
    total = sum(salt["uranium_mass_kg"].values())
    percent |= {name: uranium * mass / total for name, mass in salt["uranium_mass_kg"].items()}
    percent |= {name: ppm * 1e-4 for name, ppm in salt["impurity_ppm"].items()}
    percent["F"] = 100 - sum(percent.values())
    return percent


def _materials(spec, fuel_temperature, graphite_temperature, traces=False):
    import openmc

    salt_data = spec["salt"]
    density = salt_data["density"] * (
        1 + salt_data["expansion"] * (fuel_temperature - spec["temperature"])
    )
    salt = openmc.Material(name="salt", temperature=fuel_temperature)
    for name, percent in salt_weight_percent(spec).items():
        if name == "Li":
            li7 = salt_data["li7_atom_fraction"]
            li6_mass, li7_mass = (1 - li7) * 6.015, li7 * 7.016
            salt.add_nuclide("Li6", percent * li6_mass / (li6_mass + li7_mass), "wo")
            salt.add_nuclide("Li7", percent * li7_mass / (li6_mass + li7_mass), "wo")
        elif name.startswith("U") or name in ("Be", "F"):
            salt.add_nuclide({"Be": "Be9", "F": "F19"}.get(name, name), percent, "wo")
        else:
            salt.add_element(name, percent, "wo")
    salt.set_density("g/cm3", density)

    graphite = openmc.Material(name="graphite", temperature=graphite_temperature)
    boron = spec["graphite"]["boron_weight_percent"]
    graphite.add_element("C", 100 - boron, "wo")
    graphite.add_element("B", boron, "wo")
    graphite.add_s_alpha_beta("c_Graphite")
    graphite.set_density("g/cm3", spec["graphite"]["density"])

    inor = openmc.Material(name="inor8", temperature=fuel_temperature)
    elements = dict(spec["inor8"]["weight_percent"])
    if traces:
        elements |= spec["inor8"]["trace_weight_percent"]
    for element, percent in elements.items():
        inor.add_element(element, percent, "wo")
    inor.set_density("g/cm3", spec["inor8"]["density"])

    fraction = spec["lower_head_salt_volume_fraction"]
    lower = openmc.Material.mix_materials([salt, inor], [fraction, 1 - fraction], "vo")
    lower.name, lower.temperature = "lower_head", fuel_temperature
    return salt, graphite, inor, lower


def _stringer(spec, salt, graphite):
    """One lattice cell: a graphite square with half a fuel channel cut into each face."""
    import openmc

    half = spec["stringer_width"] / 2
    radius = spec["channel_width"] / 2
    straight = spec["channel_length"] / 2 - radius
    channels = []
    for axis, other in (("x", "y"), ("y", "x")):
        plane = {"x": openmc.XPlane, "y": openmc.YPlane}
        for sign in (1, -1):
            inner = plane[axis](sign * (half - radius))
            beyond = +inner if sign > 0 else -inner
            low, high = plane[other](-straight), plane[other](straight)
            channels.append(beyond & +low & -high)
            for end in (-straight, straight):
                centre = {f"{axis}0": sign * half, f"{other}0": end}
                channels.append(-openmc.ZCylinder(r=radius, **centre))
    in_channel = openmc.Union(channels)
    return openmc.Universe(
        cells=[
            openmc.Cell(fill=salt, region=in_channel),
            openmc.Cell(fill=graphite, region=~in_channel),
        ]
    )


def _poison(spec):
    import openmc

    poison = openmc.Material(name="poison", temperature=spec["temperature"])
    for element, percent in (("Gd", 60.73), ("Al", 15.88), ("O", 23.39)):
        poison.add_element(element, percent, "wo")
    poison.set_density("g/cm3", spec["rod"]["smeared_density"])
    return poison


def _thimbles(spec, salt, inor, poison, height):
    """Three rod thimbles in salt-filled holes. Returns their cells and the region outside."""
    import openmc

    rod = spec["rod"]
    pitch = spec["stringer_width"]
    outer = spec["thimble_outer_radius"]
    cells, holes = [], []
    positions = (
        (pitch, pitch, rod["regulating_bottom"]),
        (-pitch, pitch, rod["shim_bottom"]),
        (-pitch, -pitch, rod["shim_bottom"]),
    )
    for x, y, bottom in positions:
        hole, wall_out, wall_in, clad_out, clad_in = (
            openmc.ZCylinder(x0=x, y0=y, r=r)
            for r in (
                spec["rod_channel_radius"],
                outer,
                outer - spec["thimble_wall"],
                rod["poison_outer_radius"],
                rod["poison_inner_radius"],
            )
        )
        absorber = +clad_in & -clad_out & +openmc.ZPlane(bottom)
        holes.append(+hole)
        cells += [
            openmc.Cell(fill=poison, region=absorber & height),
            openmc.Cell(region=-wall_in & ~absorber & height),
            openmc.Cell(fill=inor, region=+wall_in & -wall_out & height),
            openmc.Cell(fill=salt, region=+wall_out & -hole & height),
        ]
    return cells, openmc.Intersection(holes)


def _basket(spec, salt, inor, height):
    """The sample basket, smeared, in its salt-filled hole. Returns cells, region, material."""
    import openmc

    basket, pitch = spec["basket"], spec["stringer_width"]
    inside = np.pi * basket["outer_radius"] ** 2
    metal, block = basket["inor8_area"] / inside, basket["graphite_area"] / inside
    # OpenMC cannot mix a material with bound scattering: it is added afterwards
    graphite = openmc.Material()
    graphite.add_element("C", 100, "wo")
    graphite.set_density("g/cm3", spec["graphite"]["density"])
    mixed = openmc.Material.mix_materials(
        [inor, graphite, salt], [metal, block, 1 - metal - block], "vo"
    )
    mixed.name, mixed.temperature = "basket", spec["temperature"]
    mixed.add_s_alpha_beta("c_Graphite")
    hole = openmc.ZCylinder(x0=pitch, y0=-pitch, r=spec["rod_channel_radius"])
    outer = openmc.ZCylinder(x0=pitch, y0=-pitch, r=basket["outer_radius"])
    cells = [
        openmc.Cell(fill=mixed, region=-outer & height),
        openmc.Cell(fill=salt, region=+outer & -hole & height),
    ]
    return cells, +hole, mixed


def _shield(spec, vessel, bottom, top):
    """Air gap, insulation and thermal shield round the region `vessel` between two heights."""
    import openmc

    shield = spec["shield"]
    steel = openmc.Material(temperature=shield["temperature"])
    for element, percent in (("Fe", 70), ("Cr", 19), ("Ni", 9), ("Mn", 2)):
        steel.add_element(element, percent, "wo")
    steel.set_density("g/cm3", 7.9)
    water = openmc.Material(temperature=shield["temperature"])
    water.add_nuclide("H1", 2)
    water.add_nuclide("O16", 1)
    water.set_density("g/cm3", 0.995)
    wall = openmc.Material.mix_materials([steel, water], [0.5, 0.5], "vo")
    wall.name, wall.temperature = "thermal_shield", shield["temperature"]
    wall.add_s_alpha_beta("c_H_in_H2O")
    lining = openmc.Material(name="vermiculite", temperature=600.0)
    for element, percent in (("Mg", 14), ("Al", 7), ("Si", 19), ("Fe", 9), ("K", 5), ("O", 45),
                             ("H", 1)):
        lining.add_element(element, percent, "wo")
    lining.set_density("g/cm3", shield["insulation_density"])

    def box(radius, distance, **boundary):
        return (
            -openmc.ZCylinder(r=radius, **boundary)
            & +openmc.ZPlane(bottom - distance, **boundary)
            & -openmc.ZPlane(top + distance, **boundary)
        )

    inner, outer, thick = shield["inner_radius"], shield["outer_radius"], shield["insulation"]
    distance = shield["distance"]
    gap = box(inner - thick, distance)
    lined = box(inner, distance + thick)
    whole = box(outer, distance + thick + outer - inner, boundary_type="vacuum")
    cells = [
        openmc.Cell(region=gap & ~vessel),
        openmc.Cell(fill=lining, region=lined & ~gap),
        openmc.Cell(fill=wall, region=whole & ~lined),
    ]
    return cells, [wall, lining]


def build_model(
    spec: dict,
    fuel_temperature: float | None = None,
    graphite_temperature: float | None = None,
    particles: int = 20000,
    batches: int = 150,
    inactive: int = 50,
    seed: int = 1,
    zones: dict | None = None,
    detailed: bool = False,
):
    """`zones` gives the graphite region its own temperatures: `z_edges` (cm, from 0 to the
    graphite top), `radius` (cm, between inner and outer stringers), `fuel` and `graphite`
    (K, [layers][2]). The temperatures given above then hold everywhere else. `detailed` adds the
    sample basket, the insulated thermal shield and the minor elements of INOR-8."""
    import openmc

    fuel_temperature = fuel_temperature or spec["temperature"]
    graphite_temperature = graphite_temperature or spec["temperature"]
    salt, graphite, inor, lower = _materials(
        spec, fuel_temperature, graphite_temperature, traces=detailed
    )

    pitch = spec["stringer_width"]
    count = 2 * int(spec["graphite_radius"] / pitch) + 3  # odd: a stringer sits on the axis
    lattice = openmc.RectLattice()
    lattice.lower_left = (-count * pitch / 2, -count * pitch / 2)
    lattice.pitch = (pitch, pitch)
    lattice.universes = [[_stringer(spec, salt, graphite)] * count for _ in range(count)]
    lattice.outer = openmc.Universe(cells=[openmc.Cell(fill=salt)])

    wall = spec["vessel_outer_radius"] - spec["vessel_inner_radius"]
    radii = [
        openmc.ZCylinder(r=spec[name])
        for name in (
            "graphite_radius",
            "core_can_inner_radius",
            "core_can_outer_radius",
            "vessel_inner_radius",
        )
    ]
    core, can_in, can_out, vessel_in = radii
    edge_of_model = {} if detailed else {"boundary_type": "vacuum"}
    vessel_out = openmc.ZCylinder(r=spec["vessel_outer_radius"], **edge_of_model)
    z0 = openmc.ZPlane(0.0)
    z1 = openmc.ZPlane(spec["graphite_top"])
    bottom = openmc.ZPlane(spec["vessel_bottom"], **edge_of_model)
    top = openmc.ZPlane(spec["vessel_top"], **edge_of_model)
    head_low = openmc.ZPlane(spec["vessel_bottom"] + wall)
    head_high = openmc.ZPlane(spec["vessel_top"] - wall)
    section = +z0 & -z1
    poison = _poison(spec)
    height = +z0 & -head_high
    rods, between = _thimbles(spec, salt, inor, poison, height)
    surroundings, more = [], []
    if detailed:
        basket, beside, mixed = _basket(spec, salt, inor, height)
        rods, between = rods + basket, between & beside
        surroundings, more = _shield(
            spec, -vessel_out & +bottom & -top, spec["vessel_bottom"], spec["vessel_top"]
        )
        more = [mixed, *more]
    salts, graphites = [], []
    if zones is None:
        core_cells = [openmc.Cell(fill=lattice, region=-core & between & section)]
    else:
        core_cells = []
        edges = zones["z_edges"]
        planes = [z0, *(openmc.ZPlane(z) for z in edges[1:-1]), z1]
        for layer in range(len(edges) - 1):
            stringers = []
            for ring in range(2):
                fuel, block, _, _ = _materials(
                    spec, zones["fuel"][layer][ring], zones["graphite"][layer][ring]
                )
                salts.append(fuel)
                graphites.append(block)
                stringers.append(_stringer(spec, fuel, block))
            zoned = openmc.RectLattice()
            zoned.lower_left, zoned.pitch = lattice.lower_left, lattice.pitch
            middle = [(i - (count - 1) / 2) * pitch for i in range(count)]
            zoned.universes = [
                [stringers[int(np.hypot(x, y) >= zones["radius"])] for x in middle]
                for y in middle[::-1]
            ]
            zoned.outer = lattice.outer
            height_of_layer = +planes[layer] & -planes[layer + 1]
            core_cells.append(openmc.Cell(fill=zoned, region=-core & between & height_of_layer))
    cells = [
        *rods,
        *surroundings,
        *core_cells,
        openmc.Cell(fill=salt, region=+core & -can_in & section),
        openmc.Cell(fill=inor, region=+can_in & -can_out & section),
        openmc.Cell(fill=salt, region=+can_out & -vessel_in & section),
        openmc.Cell(fill=salt, region=-vessel_in & between & +z1 & -head_high),
        openmc.Cell(fill=lower, region=-vessel_in & +head_low & -z0),
        openmc.Cell(fill=inor, region=+vessel_in & -vessel_out & +head_low & -head_high),
        openmc.Cell(fill=inor, region=-vessel_out & +bottom & -head_low),
        openmc.Cell(fill=inor, region=-vessel_out & +head_high & -top),
    ]

    settings = openmc.Settings()
    settings.particles, settings.batches, settings.inactive = particles, batches, inactive
    settings.seed = seed
    settings.temperature = {"method": "interpolation", "range": (800.0, 1200.0)}
    edge = spec["graphite_radius"] / 2
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-edge, -edge, 40.0), (edge, edge, 120.0)),
        constraints={"fissionable": True},
    )
    return openmc.Model(
        geometry=openmc.Geometry(cells),
        materials=openmc.Materials([salt, graphite, inor, lower, poison, *salts, *graphites, *more]),
        settings=settings,
    )
