"""OpenMC models for MINOR-SMR scoping: a unit cell and a reflected cylindrical core.

Materials are the MSRE fuel salt, graphite and boron impurity of `openmc_msre`, with the uranium
enrichment replaced. Each cell is a square graphite block with one round fuel channel.
"""

import copy
import math

from minor.adapters.openmc_msre import _materials
from minor.data.fission import ELECTRONVOLT

DAMAGE_ENERGY = 5e4  # eV, fast neutrons that damage graphite, ORNL-4541 table 3.1
MAX_ENRICHMENT = 0.1975  # HALEU, below the 20 % limit of low-enriched uranium


def enriched(spec: dict, enrichment: float) -> dict:
    """A copy of the MSRE specification with U-235/U-238 at the given mass fraction."""
    if not 0 < enrichment <= MAX_ENRICHMENT:
        raise ValueError(f"enrichment must be in (0, {MAX_ENRICHMENT}], got {enrichment}")
    new = copy.deepcopy(spec)
    new["salt"]["uranium_mass_kg"] = {"U235": enrichment, "U238": 1 - enrichment}
    return new


def _cell(spec, salt_fraction, temperatures):
    import openmc

    pitch = spec["stringer_width"]
    radius = pitch * math.sqrt(salt_fraction / math.pi) if salt_fraction > 0 else 0.0
    if not 0 < radius < pitch / 2:
        raise ValueError(f"salt fraction must be in (0, {math.pi / 4:.3f}), got {salt_fraction}")
    salt, graphite = _materials(spec, *temperatures)[:2]
    channel = openmc.ZCylinder(r=radius)
    universe = openmc.Universe(
        cells=[openmc.Cell(fill=salt, region=-channel), openmc.Cell(fill=graphite, region=+channel)]
    )
    return universe, salt, graphite


def _settings(spec, box, particles, batches, inactive, seed):
    import openmc

    settings = openmc.Settings()
    settings.particles, settings.batches, settings.inactive = particles, batches, inactive
    settings.seed = seed
    settings.temperature = {"method": "interpolation", "range": (800.0, 1200.0)}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-box, -box, -box), (box, box, box)),
        constraints={"fissionable": True},
    )
    return settings


def cell_model(
    spec, salt_fraction, fuel_temperature=None, graphite_temperature=None,
    particles=10000, batches=120, inactive=20, seed=1,
):
    """Infinite lattice: reflective boundaries, so keff is k-infinity."""
    import openmc

    temperatures = (
        fuel_temperature or spec["temperature"], graphite_temperature or spec["temperature"]
    )
    universe, salt, graphite = _cell(spec, salt_fraction, temperatures)
    half = spec["stringer_width"] / 2
    box = openmc.model.RectangularPrism(2 * half, 2 * half, boundary_type="reflective")
    low = openmc.ZPlane(-half, boundary_type="reflective")
    high = openmc.ZPlane(half, boundary_type="reflective")
    root = openmc.Cell(fill=universe, region=-box & +low & -high)
    return openmc.Model(
        geometry=openmc.Geometry([root]),
        materials=openmc.Materials([salt, graphite]),
        settings=_settings(spec, half, particles, batches, inactive, seed),
    )


def with_pitch(spec: dict, pitch: float) -> dict:
    """A copy of the specification with another lattice pitch, in cm."""
    if not pitch > 0:
        raise ValueError(f"pitch must be > 0 cm, got {pitch}")
    new = copy.deepcopy(spec)
    new["stringer_width"] = pitch
    return new


def core_model(
    spec, salt_fraction, diameter, reflector=50.0,
    particles=10000, batches=150, inactive=50, seed=1,
    fuel_temperature=None, graphite_temperature=None, profiles=False, rod=None,
):
    """Cylindrical core (height equal to diameter, cm) inside a graphite reflector.

    With `profiles` the power and the fast flux are tallied over the core, see `core_profiles`.
    `rod` is (radius, height of the lower end) in cm of a B4C control rod on the axis, from the
    middle plane of the core; it reaches the top of the core.
    """
    import openmc

    temperatures = (
        fuel_temperature or spec["temperature"], graphite_temperature or spec["temperature"]
    )
    universe, salt, graphite = _cell(spec, salt_fraction, temperatures)
    pitch = spec["stringer_width"]
    count = 2 * int(diameter / 2 / pitch) + 3
    lattice = openmc.RectLattice()
    lattice.lower_left = (-count * pitch / 2, -count * pitch / 2)
    lattice.pitch = (pitch, pitch)
    lattice.universes = [[universe] * count for _ in range(count)]
    lattice.outer = openmc.Universe(cells=[openmc.Cell(fill=graphite)])
    half = diameter / 2
    inner = openmc.ZCylinder(r=half)
    outer = openmc.ZCylinder(r=half + reflector, boundary_type="vacuum")
    z0, z1 = openmc.ZPlane(-half), openmc.ZPlane(half)
    bottom = openmc.ZPlane(-half - reflector, boundary_type="vacuum")
    top = openmc.ZPlane(half + reflector, boundary_type="vacuum")
    core = -inner & +z0 & -z1
    materials = [salt, graphite]
    cells = [openmc.Cell(fill=graphite, region=-outer & +bottom & -top & ~core)]
    if rod is not None:
        absorber = openmc.Material(name="b4c", temperature=temperatures[1])
        absorber.add_element("B", 4, "ao")
        absorber.add_element("C", 1, "ao")
        absorber.set_density("g/cm3", B4C_DENSITY)
        materials.append(absorber)
        inside = -openmc.ZCylinder(r=rod[0]) & +openmc.ZPlane(rod[1]) & -z1
        cells.append(openmc.Cell(fill=absorber, region=inside))
        core &= ~inside
    cells.append(openmc.Cell(fill=lattice, region=core))
    return openmc.Model(
        geometry=openmc.Geometry(cells),
        materials=openmc.Materials(materials),
        settings=_settings(spec, half / 2, particles, batches, inactive, seed),
        tallies=_profile_tallies(half) if profiles else None,
    )


B4C_DENSITY = 2.4  # g/cm3
RINGS, LAYERS = 8, 8  # over the radius and the half height


def _profile_tallies(half):
    import openmc

    mesh = openmc.CylindricalMesh(
        r_grid=[half * i / RINGS for i in range(RINGS + 1)],
        z_grid=[half * (i / LAYERS - 1) for i in range(2 * LAYERS + 1)],
    )
    power = openmc.Tally(name="power")
    power.filters, power.scores = [openmc.MeshFilter(mesh)], ["kappa-fission"]
    fast = openmc.Tally(name="fast")
    fast.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter([DAMAGE_ENERGY, 2e7])]
    fast.scores = ["flux"]
    return openmc.Tallies([power, fast])


def core_profiles(result, diameter: float) -> dict:
    """From a statepoint of `core_model(..., profiles=True)`, for a mean power density of 1 W/cm3:

    `power_peak`: highest over mean power density; `power_radial`: the same for the power summed
    over the height; `fast_flux`: highest flux above 50 keV, 1/(cm2 s).
    """
    import numpy as np

    half = diameter / 2
    r, z = (np.arange(RINGS) + 0.5) / RINGS, (np.arange(LAYERS) + 0.5) / LAYERS
    ring = np.diff((half * np.arange(RINGS + 1) / RINGS) ** 2) * np.pi

    def density(name):
        # the two halves of the core are alike; mesh order is z, phi, r
        total = result.get_tally(name=name).mean.ravel().reshape(2 * LAYERS, RINGS)
        return (total + total[::-1])[LAYERS:] / 2 / (ring * half / LAYERS)

    def peak(values):
        # single rings on the axis are noisy: a smooth even polynomial through all of them
        rr, zz = np.meshgrid(r, z)
        terms = [(i, j) for i in range(4) for j in range(4) if i + j < 5]

        def basis(x, y):
            return np.stack([x ** (2 * i) * y ** (2 * j) for i, j in terms], -1)

        weight = (np.broadcast_to(ring, values.shape) ** 0.5).ravel()  # noise falls with volume
        fit = np.linalg.lstsq(
            basis(rr, zz).reshape(-1, len(terms)) * weight[:, None], values.ravel() * weight,
            rcond=None,
        )[0]
        fine = np.linspace(0, 0.95, 40)
        return float((basis(*np.meshgrid(fine, fine)) @ fit).max())

    power, fast = density("power"), density("fast")
    mean = float((power * ring).sum() / ring.sum() / LAYERS)
    radial = np.broadcast_to(power.mean(axis=0), power.shape)
    return {
        "power_peak": peak(power) / mean,
        "power_radial": peak(radial) / mean,
        # eV per source neutron to W: the flux that goes with 1 W/cm3
        "fast_flux": peak(fast) / (mean * ELECTRONVOLT),
    }
