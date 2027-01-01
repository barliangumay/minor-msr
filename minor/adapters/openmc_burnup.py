"""One transport run of a MINOR-SMR core with burnt salt: keff, profiles and the two-group cross
sections that `minor.design.burnup` needs for the next step."""

import os
import tempfile

import numpy as np

from minor.adapters.openmc_smr import core_model, core_profiles, enriched, with_pitch
from minor.design.burnup import BARN, CUT, Rates
from minor.species.depletion import REACTIONS, element

GROUPS = "CCFE-709"
TEMPERATURE = 900.0  # K, of the cross sections folded with the spectrum; a point of the library
NEGLIGIBLE = 1e-5  # share of the losses in the salt below which a nuclide stays out of the transport
# Shielded by themselves or by each other: tallied directly, all others from the spectrum
DIRECT = ("U235", "U236", "U238", "Pu239", "Pu240", "Pu241", "Pu242")
FISSILE = ("U233", "U234", "U235", "U236", "U238", "Np237", "Pu238", "Pu239", "Pu240", "Pu241",
           "Pu242", "Am241", "Am242_m1", "Am243", "Cm243", "Cm244", "Cm245", "Cm246")
OWN = ("Fe", "Cr", "Ni", "O")  # impurities of the specification, which do not change


def with_salt(model, salt: dict, volume: float, thinned: float = 1.0, rates: Rates | None = None):
    """Put the atoms `salt` in `volume` (m^3) into the salt of a model, times `thinned`.

    With `rates`, nuclides that hardly take a neutron are left out."""
    from openmc.data import DataLibrary

    material = next(m for m in model.materials if m.name == "salt")
    known = {name for entry in DataLibrary.from_xml(os.environ["OPENMC_CROSS_SECTIONS"]).libraries
             if entry["type"] == "neutron" for name in entry["materials"]}
    kept = {n: d for n, d in material.get_nuclide_atom_densities().items() if element(n) in OWN}
    for name in {n.name for n in material.nuclides}:
        material.remove_nuclide(name)
    taken: dict = {}
    if rates:
        for (name, _), sigma in rates.micro(rates.ratio(salt)).items():
            taken[name] = taken.get(name, 0.0) + sigma * salt.get(name, 0.0)
        least = NEGLIGIBLE * sum(taken.values())
    for name, atoms in salt.items():
        always = element(name) in ("Li", "Be", "F", "Zr", "U", "Pu")
        if name in known and atoms > 0 and (always or not rates or taken.get(name, 0.0) > least):
            kept[name] = atoms / volume * 1e-30 * thinned  # per barn and cm
    for name, density in kept.items():
        material.add_nuclide(name, density)
    material.set_density("atom/b-cm", sum(kept.values()))
    return material


def model_of(spec: dict, design: dict, **options):
    spec = with_pitch(enriched(spec, design["enrichment"]), design["pitch"])
    return core_model(spec, design["salt_fraction"], design["diameter"], **options), spec


def _tallies(salt, graphite, geometry, nu: bool) -> dict:
    """Tallies by name. Those with two groups are split at CUT."""
    import openmc

    here = openmc.MaterialFilter([salt])
    groups = openmc.EnergyFilter([0.0, CUT, 2e7])
    walls = [s for s in geometry.get_all_surfaces().values() if s.boundary_type == "vacuum"]
    wanted = {
        "spectrum": ([here, openmc.EnergyFilter.from_group_structure(GROUPS)], None, ["flux"]),
        "direct": ([here, groups], DIRECT, ["(n,gamma)", "fission"]),
        "tritium": ([here, groups], ("Li6",), ["(n,t)"]),
        "graphite": ([openmc.MaterialFilter([graphite]), groups], None, ["absorption"]),
        "leakage": ([openmc.SurfaceFilter(walls), groups], None, ["current"]),
    }
    if nu:
        wanted["neutrons"] = ([here], FISSILE, ["fission", "nu-fission"])
    out = {}
    for name, (filters, nuclides, scores) in wanted.items():
        tally = openmc.Tally(name=name)
        tally.filters, tally.scores = filters, scores
        if nuclides:
            # also of what is not there yet but will be, so per atom
            tally.nuclides, tally.multiply_density = list(nuclides), False
        out[name] = tally
    return out


def transport(spec: dict, design: dict, salt: dict, volume: float, chain_file: str,
              nuclides: list[str], rates: Rates | None = None, threads: int | None = None,
              **options) -> dict:
    """keff, its deviation, the profiles and the `rates` for the next step, with cross sections
    of these `nuclides` only (see `burnup.that_matter`). Neutrons per fission are tallied without
    `rates` and else taken from them: they hardly change, and the tally is slow."""
    import openmc
    import openmc.deplete
    import openmc.lib

    model, _ = model_of(spec, design, profiles=True, **options)
    material = with_salt(model, salt, volume, rates=rates)
    graphite = next(m for m in model.materials if m.name == "graphite")
    model.tallies += list(_tallies(material, graphite, model.geometry, not rates).values())
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False, threads=threads)
    ) as result:
        k, deviation = result.keff.nominal_value, result.keff.std_dev
        profiles = core_profiles(result, design["diameter"])
        mean = {t.name: t.mean.squeeze() for t in result.tallies.values()}

    bounds = np.array(openmc.mgxs.GROUP_STRUCTURES[GROUPS])
    low = bounds[:-1] < CUT * 0.999
    flux = [mean["spectrum"][low].sum(), mean["spectrum"][~low].sum()]
    reactions = list(REACTIONS)
    sets = []
    with openmc.lib.TemporarySession(output=False):
        for group, inside in enumerate((low, ~low)):
            micro = openmc.deplete.MicroXS.from_multigroup_flux(
                GROUPS, np.where(inside, mean["spectrum"], 0.0), chain_file, TEMPERATURE, nuclides,
                reactions)
            sigma = {(n, r): float(micro.data[i, j, 0]) * BARN for i, n in enumerate(nuclides)
                     for j, r in enumerate(reactions) if micro.data[i, j, 0] > 0}
            direct = mean["direct"].reshape(2, len(DIRECT), 2)[group] / flux[group] * BARN
            for n, (captured, split) in zip(DIRECT, direct, strict=True):
                sigma |= {(n, "(n,gamma)"): float(captured), (n, "fission"): float(split)}
            sigma["Li6", "(n,t)"] = float(mean["tritium"][group] / flux[group]) * BARN
            sets.append(sigma)
    if rates:
        nu = rates.nu
    else:
        nu = {n: float(b / a) for n, (a, b) in zip(FISSILE, mean["neutrons"], strict=True) if a > 0}
    outside = mean["graphite"] + np.abs(mean["leakage"].reshape(-1, 2)).sum(axis=0)
    new = Rates.balanced(k, salt, *sets, nu, ratio=float(flux[0] / flux[1]),
                         thermal_share=float(outside[0] / outside.sum()))
    return {"keff": k, "keff_sigma": deviation, **profiles, "rates": new,
            "nuclides": len(material.nuclides), "outside_tallied": float(outside.sum()),
            "thermal_flux_ratio": float(flux[0] / flux[1])}


def coefficients(spec: dict, design: dict, salt: dict, volume: float, rates: Rates,
                 change: float = 200.0, threads: int | None = None, **options) -> dict:
    """Temperature coefficients of reactivity, 1/K: of the salt alone, and of salt and graphite; `cold_keff` is keff before the change."""
    import openmc

    cold = spec["temperature"]
    hot = cold + change
    rho = []
    for case in ({}, {"fuel_temperature": hot},
                 {"fuel_temperature": hot, "graphite_temperature": hot}):
        model, _ = model_of(spec, design, **options, **case)
        with_salt(model, salt, volume,
                  1 + spec["salt"]["expansion"] * change if case else 1.0, rates)
        with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
            model.run(cwd=folder, output=False, threads=threads)
        ) as result:
            k = result.keff
            rho.append((-1 / k.nominal_value, k.std_dev / k.nominal_value**2))
    out = {"cold_keff": -1 / rho[0][0], "cold_keff_sigma": rho[0][1] / rho[0][0] ** 2}
    for name, i in (("salt_coefficient", 1), ("total_coefficient", 2)):
        out[name] = (rho[i][0] - rho[0][0]) / change
        out[f"{name}_sigma"] = (rho[i][1] ** 2 + rho[0][1] ** 2) ** 0.5 / change
    return out
