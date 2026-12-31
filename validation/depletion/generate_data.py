"""Write minor/data/chain.npz and minor/data/msre_microxs.npz.

Needs OpenMC, OPENMC_CROSS_SECTIONS (ENDF/B-VII.1) and OPENMC_CHAIN_FILE pointing to
chain_endfb71_thermal.xml (see studies/fission_products/generate.py):

    PYTHONPATH=. python validation/depletion/generate_data.py
"""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import openmc
import openmc.deplete

from minor.adapters.openmc_msre import build_model, load_spec

DATA = Path(__file__).parents[2] / "minor" / "data"
THERMAL = 0.0253  # eV, the fission yields used
PARTICLES, BATCHES, INACTIVE = 20000, 60, 20


def chain_tables(chain, digest):
    names = [n.name for n in chain.nuclides]
    index = {name: i for i, name in enumerate(names)}
    decay, decay_links, reactions, yields, q = [], [], [], [], []
    types = list(chain.reactions)
    for i, nuclide in enumerate(chain.nuclides):
        if nuclide.half_life:
            decay.append((i, np.log(2) / nuclide.half_life))
            for mode in nuclide.decay_modes:
                # spontaneous fission is left out: its atoms count as lost
                if mode.type != "sf" and mode.target in index:
                    decay_links.append((i, index[mode.target], mode.branching_ratio))
        for reaction in nuclide.reactions:
            product = index.get(reaction.target, -1)
            reactions.append((i, types.index(reaction.type), product, reaction.branching_ratio))
            if reaction.type == "fission":
                q.append((i, reaction.Q * openmc.data.JOULE_PER_EV))
        if nuclide.yield_data:
            at = nuclide.yield_data[THERMAL] if THERMAL in nuclide.yield_data.energies \
                else nuclide.yield_data[nuclide.yield_data.energies[0]]
            yields += [(i, index[p], v) for p, v in zip(at.products, at.yields, strict=True)
                       if p in index and v > 0]
    return {
        "chain_sha256": digest, "names": np.array(names), "reaction_types": np.array(types),
        "decay": np.array(decay), "decay_links": np.array(decay_links),
        "reactions": np.array(reactions), "yields": np.array(yields), "fission_q": np.array(q),
    }


def microscopic(spec, chain_path):
    model = build_model(spec, particles=PARTICLES, batches=BATCHES, inactive=INACTIVE)
    salt = next(m for m in model.materials if m.name == "salt")
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        _, [micro] = openmc.deplete.get_microxs_and_flux(
            model, [salt], energies=[0.0, 20e6], chain_file=chain_path,
            run_kwargs={"output": False},
        )
    return {
        "nuclides": np.array(micro.nuclides), "reactions": np.array(micro.reactions),
        "barn": micro.data[..., 0], "temperature": spec["temperature"],
        "openmc_version": openmc.__version__,
    }


def main():
    path = Path(os.environ["OPENMC_CHAIN_FILE"]).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    chain = openmc.deplete.Chain.from_xml(path)
    np.savez_compressed(DATA / "chain.npz", **chain_tables(chain, digest))
    print("chain written", flush=True)
    np.savez_compressed(DATA / "msre_microxs.npz", **microscopic(load_spec(), path))


if __name__ == "__main__":
    main()
