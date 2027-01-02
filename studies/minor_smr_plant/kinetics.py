"""Generation time and delayed neutrons of the MINOR-SMR core. Writes kinetics.toml, or kinetics_NAME.toml for another burnup.

    PYTHONPATH=. python studies/minor_smr_plant/kinetics.py                                              two loops, 10 % purge
    PYTHONPATH=. python studies/minor_smr_plant/kinetics.py long_life_purge5_vessel3 0 1 5.5 16.5 30     one vessel, the salt in use

Iterated fission probability in OpenMC, for the salts that studies/minor_smr_burnup/run.py kept in
work/ (first line: long-life core, 10 % purge, 4.09 m^3 outside the core). Needs the environment of that study;
about ten minutes with three runs of three threads at once.
"""

import os
import pickle
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
BURNUP = HERE.parent / "minor_smr_burnup"
FIRST, YEARS, SEED = "long_life_purge10_circuit", (0.0, 16.5, 30.0), 401
SIZE = {"particles": 12000, "batches": 130, "inactive": 30}


def one(job: tuple[str, float]) -> dict:
    import openmc

    from minor.adapters.openmc_burnup import model_of, with_salt
    from minor.adapters.openmc_msre import load_spec
    from minor.design.smr import assess, load_limits

    name, year = job
    design = tomllib.loads((BURNUP / "cores.toml").read_text(encoding="utf-8"))["design"]["long_life"]
    made = tomllib.loads((BURNUP / f"{name}.toml").read_text(encoding="utf-8"))["design"]
    core = {n: made.get(n, design[n]) for n in ("salt_fraction", "diameter", "pitch", "enrichment")}
    rows, runs = pickle.loads((BURNUP / "work" / f"{name}.pickle").read_bytes())
    index = min(range(len(rows)), key=lambda i: abs(rows[i]["year"] - year))
    volume = float(assess(core, rows[0], load_limits() | {"loop_volume": made["salt_outside"]})["salt_volume"])
    model, _ = model_of(load_spec(), core, seed=SEED, **SIZE)
    with_salt(model, runs[index]["salt"], volume, rates=runs[index]["rates"])
    model.settings.ifp_n_generation = 10
    model.add_kinetics_parameters_tallies(num_groups=6)
    born = openmc.Tally(name="born")
    born.filters = [openmc.DelayedGroupFilter([1, 2, 3, 4, 5, 6])]
    born.scores = ["delayed-nu-fission", "decay-rate"]
    total = openmc.Tally(name="total")
    total.scores = ["nu-fission"]
    model.tallies = openmc.Tallies([*model.tallies, born, total])
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False)
    ) as result:
        found = result.get_kinetics_parameters()
        groups = result.get_tally(name="born").mean.reshape(6, 2)
        neutrons = float(result.get_tally(name="total").mean.squeeze())
        return {
            "year": float(rows[index]["year"]), "keff": result.keff.nominal_value,
            "keff_sigma": result.keff.std_dev,
            "generation_time": found.generation_time.nominal_value,
            "generation_time_sigma": found.generation_time.std_dev,
            "beta_effective": [b.nominal_value for b in found.beta_effective],
            "beta_effective_sigma": [b.std_dev for b in found.beta_effective],
            "beta_born": [float(b) / neutrons for b in groups[:, 0]],
            "decay_constants": [float(b / a) for a, b in groups],
        }


def main():
    os.environ["OMP_NUM_THREADS"] = "3"
    args = sys.argv[1:] if sys.argv[1:] and not sys.argv[1][0].isdigit() else [FIRST, *sys.argv[1:]]
    case = args[0]
    lines = [f"# Written by kinetics.py: {case}, seed {SEED}, {SIZE}. Seconds and shares; _sigma: one",
             "# standard error; beta_born: share of all neutrons, without weighting by their worth."]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "3"))) as pool:
        rows = list(pool.map(one, [(case, year) for year in [float(a) for a in args[1:]] or YEARS]))
    for row in rows:
        lines.append("\n[[case]]")
        for name, value in row.items():
            shown = f"[{', '.join(f'{v:.4g}' for v in value)}]" if isinstance(value, list) else f"{value:.6g}"
            lines.append(f"{name} = {shown}")
    (HERE / ("kinetics.toml" if case == FIRST else f"kinetics_{case}.toml")).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
