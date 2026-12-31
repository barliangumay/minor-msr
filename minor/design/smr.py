"""What a MINOR-SMR core does: temperatures, graphite life, salt and uranium, from its geometry
and the neutronics that OpenMC (or a fit to it) gives. Works on arrays of designs."""

import tomllib
from functools import lru_cache
from importlib.resources import files

import numpy as np

from minor.data.reactor import check_source, number
from minor.data.salt import load_salt
from minor.design.channel import LAMINAR, axial_shape, graphite_rise, wall_rise

YEAR = 365.25 * 86400  # s
# Channel powers over that of the strongest channel. The power falls towards the edge of the core,
# so all values between occur somewhere; below a quarter nothing gets hot.
WEAKEST = 0.25
CHANNELS = np.linspace(1, WEAKEST, 21)
CHUNK = 2000  # designs treated at once


@lru_cache(maxsize=1)
def load_limits() -> dict:
    """{name: value} in the units of data/minor_smr.toml."""
    data = tomllib.loads((files("minor.data") / "minor_smr.toml").read_text(encoding="utf-8"))
    for name, entry in data["quantities"].items():
        check_source(entry, data["sources"], name)
    return {n: number(q["value"], n) for n, q in data["quantities"].items()}


def target_keff(limits: dict) -> float:
    """keff of the bare model at which the real core, with xenon and metal, is critical."""
    return 1 + limits["keff_bias"] + limits["xenon_reserve"] + limits["other_reserve"]


def assess(design: dict, neutronics: dict, limits: dict | None = None, channels=None) -> dict:
    """`design`: salt_fraction, diameter and pitch (cm), enrichment. `neutronics`: power_peak,
    power_radial, fast_flux (openmc_smr.core_profiles). All may be arrays of one shape.

    The core is orificed: salt flow follows the radial power, so every channel has the same rise.
    Channels with less power have less flow and may be laminar where the strongest one is turbulent,
    so the hottest wall and graphite are sought over all channel powers and heights. `channels` (powers
    over that of the strongest) looks at those only.
    """
    limits = limits or load_limits()
    fraction, diameter, pitch, enrichment = (
        np.asarray(design[n], dtype=float) for n in ("salt_fraction", "diameter", "pitch", "enrichment")
    )
    peak, radial, fast = (
        np.asarray(neutronics[n], dtype=float) for n in ("power_peak", "power_radial", "fast_flux")
    )
    salt = load_salt("msre_fuel")
    power, cold, hot = (
        limits[n] for n in ("thermal_power", "inlet_temperature", "outlet_temperature")
    )
    middle = (cold + hot) / 2
    density, viscosity = float(salt.density(middle)), float(salt.viscosity(middle))
    heat = float(salt.heat_capacity(middle))
    # the factor is for sensitivity studies: this conductivity is known to about a quarter only
    conductivity = float(salt.conductivity(middle)) * limits.get("salt_conductivity_factor", 1.0)

    size = diameter / 100
    volume = np.pi / 4 * size**3
    mean = power / volume  # W/m^3 of core
    channel = 2 * pitch / 100 * np.sqrt(fraction / np.pi)  # m, diameter
    area = np.pi / 4 * size**2 * fraction
    flow = power / (heat * (hot - cold))  # kg/s
    # the share of the planned flow that a channel gets; less flow leaves it hotter
    share = limits.get("channel_flow_share", 1.0)
    velocity = flow / density / area * radial * share  # hot channel
    reynolds = density * velocity * channel / viscosity
    prandtl = round(viscosity * heat / conductivity, 3)

    outer = pitch / 100 / np.sqrt(np.pi)
    across = limits["graphite_heat_fraction"] * mean * radial / (1 - fraction)  # W/m^3 of graphite
    flux = across * (outer**2 - channel**2 / 4) / channel  # W/m^2 of wall
    own = (1 - limits["graphite_heat_fraction"]) * mean * radial / fraction  # W/m^3 of salt
    wall_peak, graphite_peak, hottest = _hottest(
        reynolds, prandtl, channel / size, np.maximum(peak / radial, 1.0),
        flux * channel / conductivity, own * channel**2 / conductivity,
        graphite_rise(channel / 2, outer, across, limits["graphite_conductivity"]), cold,
        cold + (hot - cold) / share, channels,
    )

    # from the sized circuit if given, else scaled from the DMSR
    outside = limits.get("loop_volume", limits["loop_volume_per_power"] * power)
    outside = outside + limits["plenum_salt_depth"] * np.pi / 4 * size**2
    salt_volume = fraction * volume + outside
    uranium = _uranium_density() * salt_volume
    fluence_rate = fast * mean / 1e6 * limits["capacity_factor"] * YEAR  # 1/cm^2 per year
    return {
        "core_volume": volume, "power_density": mean / 1e6, "salt_volume": salt_volume,
        "u235_mass": uranium * enrichment, "uranium_mass": uranium,
        "graphite_life": limits["graphite_fluence_limit"] / fluence_rate,
        "channel_diameter": channel * 100, "velocity": velocity, "reynolds": reynolds,
        "wall_temperature": wall_peak, "graphite_temperature": graphite_peak,
        "hottest_channel": hottest,  # power of the channel with the hottest graphite over the highest
    }


def temperature_margin(design: dict, neutronics: dict, limits: dict | None = None) -> np.ndarray:
    """How much hotter the graphite may be than `assess` says, K: the rises from what is not well
    known, one at a time, added as independent errors."""
    limits = limits or load_limits()
    planned = assess(design, neutronics, limits)["graphite_temperature"]
    worse = [
        (neutronics, {"salt_conductivity_factor": 1 - limits["salt_conductivity_doubt"]}),
        (neutronics, {"graphite_conductivity":
                      limits["graphite_conductivity"] * (1 - limits["graphite_conductivity_doubt"])}),
        (neutronics, {"channel_flow_share": 1 - limits["channel_flow_doubt"]}),
        (neutronics | {"power_peak":
                       np.asarray(neutronics["power_peak"]) * (1 + limits["power_peak_doubt"])}, {}),
    ]
    rises = [assess(design, core, limits | change)["graphite_temperature"] - planned
             for core, change in worse]
    return np.sqrt(sum(np.maximum(rise, 0) ** 2 for rise in rises))


def _hottest(reynolds, prandtl, slender, peak, wall_unit, salt_unit, solid, cold, hot,
             channels=None):
    """Hottest wall, hottest graphite and the channel power where that is. The units and `solid` are
    for the strongest channel; heat and flow of the others go with their power."""
    shape = np.broadcast_shapes(*(np.shape(v) for v in (reynolds, slender, peak, wall_unit)))
    columns = [np.broadcast_to(v, shape).ravel()
               for v in (reynolds, slender, peak, wall_unit, salt_unit, solid)]
    parts = []
    for start in range(0, len(columns[0]), CHUNK):
        re, d_over_l, p, w, s, g = (c[start:start + CHUNK, None] for c in columns)
        if channels is None:
            # and the strongest one that is laminar, often the worst
            edge = np.clip(LAMINAR / re, WEAKEST, 1)
            power = np.concatenate([CHANNELS + 0 * edge, edge], axis=1)
        else:
            power = np.asarray(channels, dtype=float) + 0 * re
        re, p = re * power, p + 0 * power
        a, b = wall_rise(re, re * prandtl * d_over_l, p, prandtl)
        profile, risen = axial_shape(p)
        weight = power[..., None]
        wall = cold + (hot - cold) * risen + weight * (a * w[..., None] + b * s[..., None])
        graphite = wall + weight * profile * g[..., None]
        by_channel = graphite.max(axis=-1)
        parts.append((wall.max(axis=(1, 2)), by_channel.max(axis=1),
                      power[np.arange(len(power)), by_channel.argmax(axis=1)]))
    return tuple(np.concatenate(v).reshape(shape) for v in zip(*parts, strict=True))


@lru_cache(maxsize=1)
def _uranium_density() -> float:
    """kg of uranium in a m^3 of salt, as in the OpenMC model."""
    from minor.adapters.openmc_msre import load_spec

    salt = load_spec()["salt"]
    return salt["weight_percent"]["U"] / 100 * salt["density"] * 1000
