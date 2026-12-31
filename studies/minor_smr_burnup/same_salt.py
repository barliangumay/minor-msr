"""keff of the compact core at 2.2 years for three salts, five new seeds each. Writes same_salt.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/same_salt.py

The two codes of check.py differ in keff by more than one run is uncertain. This separates the
causes: the salt of run.py with the nuclides it puts into the transport, the same salt with all
nuclides, and that salt with the amounts of check.toml. Takes hours: with all nuclides OpenMC is
several times slower. Needs the environment and the work folder of run.py.
"""

import pickle
import statistics
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
SEEDS = range(301, 306)
SIZE = {"particles": 15000, "batches": 80, "inactive": 30}
NAMES = ("salt_fraction", "diameter", "pitch", "enrichment")


def main():
    import openmc

    from minor.adapters.openmc_burnup import model_of, with_salt
    from minor.adapters.openmc_msre import load_spec
    from minor.design.smr import assess, load_limits

    rows, runs = pickle.loads((HERE / "work" / "compact.pickle").read_bytes())
    check = tomllib.loads((HERE / "check.toml").read_text(encoding="utf-8"))["step"][-1]
    design = tomllib.loads((HERE / "cores.toml").read_text(encoding="utf-8"))["design"]["compact"]
    core, spec = {n: design[n] for n in NAMES}, load_spec()
    volume = float(assess(core, rows[0], load_limits())["salt_volume"])
    i = next(i for i, r in enumerate(rows) if r["year"] == check["year"])
    ours, rates = runs[i]["salt"], runs[i - 1]["rates"]
    theirs = {n: v * check.get(n, 1.0) for n, v in ours.items()}
    lines = ["# Written by same_salt.py: keff and its standard error from the scatter of five seeds.",
             f"year = {check['year']}"]
    for name, salt, chosen in (("ours", ours, rates), ("ours_all_nuclides", ours, None),
                               ("openmc_atoms", theirs, rates)):
        keff = []
        for seed in SEEDS:
            model, _ = model_of(spec, core, seed=seed, **SIZE)
            with_salt(model, salt, volume, rates=chosen)
            with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
                model.run(cwd=folder, output=False)
            ) as result:
                keff.append(result.keff.nominal_value)
        error = statistics.stdev(keff) / len(keff) ** 0.5
        lines.append(f"{name} = [{statistics.mean(keff):.5f}, {error:.5f}]")
    (HERE / "same_salt.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
