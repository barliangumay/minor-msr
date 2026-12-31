"""The first two years of the compact core by OpenMC alone. Writes check.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/check.py

OpenMC's own coupled depletion (constant extrapolation, constant midpoint: two transport runs per
step) with the feed that run.py found, and the same salt removed. It shares the chain, the cross
sections and the core model with run.py, but not the solver, the drawn-on cross sections, the
choice of nuclides or the separate treatment of Li-6: its reaction to tritium is put into the chain
here. Needs the work folder of run.py.

OpenMC 0.16.0 hands the feed to its solver as a matrix column of some 1e20 atoms per second beside a
vector that ends in 1. The rounding of that system can destroy the result (U-235 off by a factor of
21 after 1.5 years; see studies/openmc_rounding). `scaled` solves the same system in even units.
"""

import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import openmc
import openmc.deplete
from openmc.deplete.cram import CRAM48
from scipy.sparse import diags_array

from minor.adapters.openmc_burnup import DIRECT, GROUPS, model_of, with_salt
from minor.adapters.openmc_msre import load_spec
from minor.design.burnup import (
    FEED_ISOTOPE,
    GASES,
    METALS,
    MOLAR_MASS,
    fuel_data,
    salt_volume,
)
from minor.design.smr import assess, load_limits
from minor.species.depletion import element

HERE = Path(__file__).parent
CORE, UNTIL, THREADS = "compact", 2.0, 8
YEAR = 365.25 * 86400
SIZE = {"particles": 6000, "batches": 80, "inactive": 30}
SHOWN = ("U235", "U236", "U238", "Np237", "Pu238", "Pu239", "Pu240", "Pu241", "Pu242", "Li6",
         "Nd143", "Sm149", "Sm151", "Cs137", "Xe135", "Mo95")


def scaled(A, n0, t, substeps=1):
    """CRAM48 with the entry that stands for the feed as large as the amounts beside it."""
    if A[[-1], :].count_nonzero() or n0[-1] != 1.0:
        return CRAM48(A, n0, t, substeps)  # no feed in this step
    size = n0.max()
    units, back = np.ones(len(n0)), np.ones(len(n0))
    units[-1], back[-1] = size, 1 / size
    even = diags_array(units) @ A @ diags_array(back)
    return CRAM48(even.tocsc(), units * n0, t, substeps) * back


def chain_with_tritium(path: Path) -> Path:
    chain = openmc.deplete.Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
    chain["Li6"].add_reaction("(n,t)", "He4", 4.7834e6, 1.0)
    chain.reactions = list(dict.fromkeys([*chain.reactions, "(n,t)"]))
    chain.export_to_xml(path)
    return path


def main():
    import tomllib

    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    design = tomllib.loads((HERE / "cores.toml").read_text(encoding="utf-8"))["design"][CORE]
    rows, runs = pickle.loads((HERE / "work" / f"{CORE}.pickle").read_bytes())
    count = next(i for i, r in enumerate(rows) if r["year"] >= UNTIL)
    limits, spec, data = load_limits(), load_spec(), fuel_data()
    core = {n: design[n] for n in ("salt_fraction", "diameter", "pitch", "enrichment")}
    volume = float(assess(core, rows[0], limits)["salt_volume"])
    model, _ = model_of(spec, core, seed=77, **SIZE)
    material = with_salt(model, runs[0]["salt"], volume)
    material.depletable, material.volume = True, volume * 1e6
    model.settings.output = {"tallies": False}

    enrichment, molar = data["feed_enrichment"], data["molar_volume"](911.0)
    light = enrichment / (enrichment + (1 - enrichment) * FEED_ISOTOPE)
    lithium = 1 / data["feed_uranium_fraction"] - 1
    li7 = spec["salt"]["li7_atom_fraction"]
    moles = {"U235": light, "U238": 1 - light, "Li7": lithium * li7, "Li6": lithium * (1 - li7),
             "F19": 4 + lithium}
    grams = {n: v * MOLAR_MASS[n] for n, v in moles.items()}  # per mole of uranium
    size = (molar["UF4"] + lithium * molar["LiF"]) * 1e-6

    # one salt only: worker processes would cost more than they save
    openmc.deplete.pool.USE_MULTIPROCESSING = False
    before = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        openmc.config["chain_file"] = chain_with_tritium(Path(folder) / "chain.xml")
        operator = openmc.deplete.CoupledOperator(
            model, reaction_rate_mode="flux",
            reaction_rate_opts={"energies": openmc.mgxs.GROUP_STRUCTURES[GROUPS],
                                "nuclides": list(DIRECT), "reactions": ["(n,gamma)", "fission"]})
        spans = [b["year"] - a["year"] for a, b in zip(rows[:count], rows[1:count + 1], strict=True)]
        solver = openmc.deplete.CECMIntegrator(
            operator, spans, power=limits["thermal_power"] * limits["capacity_factor"],
            timestep_units="a", solver=scaled)
        stay = {element(n) for n in runs[count]["salt"]} - set(GASES) - set(METALS)
        stay &= {element(n.name) for n in operator.chain.nuclides}
        for i in range(count):
            feed = rows[i]["feed_rate"] / 0.238 / YEAR  # mol of uranium per second
            bleed = feed * size / salt_volume(runs[i]["salt"], 911.0)
            if feed > 0:
                solver.add_external_source_rate(material, grams, feed * sum(grams.values()),
                                                timesteps=[i])
                solver.add_transfer_rate(material, sorted(stay), bleed, timesteps=[i])
            solver.add_transfer_rate(material, list(GASES), 1 / data["gas_removal_time"] + bleed,
                                     timesteps=[i])
            solver.add_transfer_rate(material, list(METALS), 1 / data["metal_removal_time"] + bleed,
                                     timesteps=[i])
        solver.integrate()
        results = openmc.deplete.Results("depletion_results.h5")
        _, keff = results.get_keff("a")
        there = {n: results.get_atoms(str(material.id), n)[1] for n in SHOWN}
        os.chdir(before)

    lines = ["# Written by check.py: OpenMC alone over run.py. Atoms are ratios, OpenMC over MINOR.",
             f'core = "{CORE}"']
    for i in range(count + 1):
        lines += ["\n[[step]]", f"year = {rows[i]['year']}",
                  f"keff_openmc = [{keff[i][0]:.5f}, {keff[i][1]:.2g}]",
                  f"keff_minor = [{rows[i]['keff']:.5f}, {rows[i]['keff_sigma']:.2g}]"]
        for n in SHOWN:
            mine = runs[i]["salt"].get(n, 0.0)
            if mine > 1e10:
                lines.append(f"{n} = {there[n][i] / mine:.4f}")
    (HERE / "check.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
