"""OpenMC's depletion solver behind the interface of `minor.species.depletion.deplete`.

Needs OpenMC and OPENMC_CHAIN_FILE (the chain the MINOR table was made from). It uses OpenMC's
independent operator with the same one-group cross sections and predictor steps. Removed atoms
go to a second material without flux, through OpenMC's transfer rates.
"""

import hashlib
import os
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np

from minor.species.depletion import Chain, Depleted, check, element

BARN = 1e-28  # m^2
VOLUME = 1e6  # cm^3, any value: only atom numbers are compared


def deplete(
    chain: Chain, micro: dict, amounts: dict, power: float, duration: float, *, steps: int = 1,
    feed: dict | None = None, removal: dict | None = None,
) -> Depleted:
    """Fissions and lost atoms are not reported by OpenMC and come back as nan."""
    import openmc
    import openmc.deplete

    if feed:
        raise ValueError("the OpenMC adapter does not handle a feed")
    check(chain, micro, amounts, power, duration, steps, {}, removal or {})
    chain_file = os.environ["OPENMC_CHAIN_FILE"]
    with np.load(files("minor.data") / "chain.npz") as table:
        made_from = str(table["chain_sha256"])
    if hashlib.sha256(Path(chain_file).read_bytes()).hexdigest() != made_from:
        raise ValueError("OPENMC_CHAIN_FILE is not the chain the MINOR table was made from")
    openmc.config["chain_file"] = chain_file
    nuclides = sorted({nuclide for nuclide, _ in micro})
    reactions = sorted({reaction for _, reaction in micro})
    table = np.array([[[micro.get((n, r), 0.0) / BARN] for r in reactions] for n in nuclides])

    def material(name, number, contents):
        m = openmc.Material(material_id=number, name=name)
        for nuclide, atoms in contents.items():
            m.add_nuclide(nuclide, atoms / VOLUME * 1e-24)  # atom/b-cm
        m.set_density("sum")
        m.volume = VOLUME
        m.depletable = True
        return m

    salt = material("salt", 1, amounts)
    removed = material("removed", 2, {"He4": 1.0})  # OpenMC wants a material with something
    fluxes = [np.array([1.0]), np.array([0.0])]
    micros = [openmc.deplete.MicroXS(table, nuclides, reactions)] * 2
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            operator = openmc.deplete.IndependentOperator(
                openmc.Materials([salt, removed]), fluxes, micros, chain_file=chain_file
            )
            integrator = openmc.deplete.PredictorIntegrator(
                operator, [duration / steps] * steps, power=power, timestep_units="s"
            )
            elements = {element(name) for name in operator.chain.nuclide_dict}
            for symbol, rate in (removal or {}).items():
                if symbol in elements and rate > 0:
                    integrator.add_transfer_rate("1", [symbol], rate, destination_material="2",
                                                 transfer_rate_units="1/s")
            integrator.integrate(output=False)
            results = openmc.deplete.Results("depletion_results.h5")
        finally:
            os.chdir(old)

    def atoms(number):
        last = results[-1]
        found = {}
        for name in last.index_nuc:
            value = float(last[number, name])
            if value > 0:
                found[name] = value
        return found

    return Depleted(atoms("1"), atoms("2"), float("nan"), float("nan"))
