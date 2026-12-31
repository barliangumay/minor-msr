"""Chain, one-group cross sections and fuel inventory for depleting the MSRE salt.

Both tables are written by validation/depletion/generate_data.py: the chain from
chain_endfb71_thermal.xml (ENDF/B-VII.1), the cross sections from the OpenMC model of the MSRE,
averaged over all salt at 911 K. Only the heavy nuclides and their fission products are followed;
the carrier salt (Li, Be, F, Zr) is not depleted.
"""

from functools import lru_cache
from importlib.resources import files

import numpy as np

from minor.species.depletion import Chain

BARN = 1e-28  # m^2
AVOGADRO = 6.02214076e23
MOLAR = {"U234": 234.041, "U235": 235.044, "U236": 236.046, "U238": 238.051}  # g/mol
FUEL_SALT_VOLUME = 2.073  # m^3, TM-730 p. 50
BENCHMARK_DENSITY = 2327.5  # kg/m^3


@lru_cache(maxsize=1)
def load_chain() -> Chain:
    with np.load(files("minor.data") / "chain.npz") as t:
        names = tuple(str(n) for n in t["names"])
        types = [str(n) for n in t["reaction_types"]]
        decay = {names[int(i)]: (float(rate), {}) for i, rate in t["decay"]}
        for parent, product, branch in t["decay_links"]:
            # a parent can reach one product by more than one mode
            products, name = decay[names[int(parent)]][1], names[int(product)]
            products[name] = products.get(name, 0.0) + float(branch)
        reactions = tuple(
            (names[int(i)], types[int(kind)], names[int(p)] if p >= 0 else None, float(branch))
            for i, kind, p, branch in t["reactions"]
        )
        yields: dict = {}
        for parent, product, value in t["yields"]:
            yields.setdefault(names[int(parent)], {})[names[int(product)]] = float(value)
        q = {names[int(i)]: float(value) for i, value in t["fission_q"]}
    return Chain(names, decay, reactions, yields, q)


@lru_cache(maxsize=1)
def load_msre_micro() -> dict:
    with np.load(files("minor.data") / "msre_microxs.npz") as t:
        nuclides = [str(n) for n in t["nuclides"]]
        reactions = [str(n) for n in t["reactions"]]
        barn = t["barn"]
    return {
        (nuclide, reaction): float(barn[i, j]) * BARN
        for i, nuclide in enumerate(nuclides)
        for j, reaction in enumerate(reactions)
        if barn[i, j] > 0
    }


def msre_inventory() -> dict:
    """Uranium atoms of the fuel salt in the whole loop, from the benchmark composition."""
    from minor.adapters.openmc_msre import load_spec, salt_weight_percent

    percent = salt_weight_percent(load_spec())
    mass = FUEL_SALT_VOLUME * BENCHMARK_DENSITY  # kg of salt
    return {
        name: mass * percent[name] / 100 / (molar * 1e-3) * AVOGADRO
        for name, molar in MOLAR.items()
    }
