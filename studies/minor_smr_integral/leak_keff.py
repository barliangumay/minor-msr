"""What coolant salt in the fuel does to the reactivity of the core. Writes leak_keff.toml. OpenMC, about three quarters of an hour.

    PYTHONPATH=. python studies/minor_smr_integral/leak_keff.py

Core and reflector as in surroundings.py, no rods, 900 K, salt of year 0 and of year 30, coolant mixed evenly into all of the
fuel. `boron`: with all of its boron; `sodium`: the NaF alone stays and thins the fuel;
`void`: no coolant, but 1 % of the fuel volume is gas. Finished cases are kept.
"""

import os
import pickle
import sys
import tempfile
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
BURNUP = "long_life_purge5_vessel3"
OUT = HERE / "leak_keff.toml"
WORKERS, THREADS = int(os.environ.get("WORKERS", "3")), int(os.environ.get("THREADS", "3"))
WARM = 900.0
NAF_VOLUME = 21.5e-6  # m^3/mol in the melt: 42.0 g over 1.95 g/cm^3
B10 = 0.199
MASSES = (0, 1, 3, 10, 30, 100)
CASES = {f"boron_{mass}_{year}": (year, mass, "boron") for mass in MASSES for year in (0, 30)}
CASES |= {f"sodium_2000_{year}": (year, 2000, "sodium") for year in (0, 30)}
CASES |= {f"void_1_{year}": (year, 0, "void") for year in (0, 30)}


def keff(case: tuple) -> tuple[float, float]:
    import openmc

    sys.path.insert(0, str(HERE))
    from surroundings import model

    from minor.adapters.openmc_burnup import with_salt
    from minor.design.leak import BORATE, borate
    from minor.design.smr import assess, load_limits

    warnings.simplefilter("ignore")
    year, mass, kind = case
    study = HERE.parent / "minor_smr_burnup"
    design = tomllib.loads((study / f"{BURNUP}.toml").read_text(encoding="utf-8"))["design"]
    volume = float(assess(design, {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13}, load_limits() | {"loop_volume": design["salt_outside"]})["salt_volume"])
    state = next(r for r in pickle.loads((study / "work" / f"{BURNUP}.pickle").read_bytes())[1] if r["year"] == year)
    built = model(WARM, particles=20000, batches=140)
    fluoborate = borate(mass)
    naf = fluoborate / BORATE  # of the coolant itself and of the borate that lost its BF3
    larger = volume + naf * NAF_VOLUME
    salt = with_salt(built, state["salt"], larger, 0.99 if kind == "void" else 1.0, state["rates"])
    per = 6.02214e23 / larger * 1e-30
    added = {"Na23": naf * per, "F19": naf * per}
    if kind == "boron" and mass:
        added |= {"B10": B10 * fluoborate * per, "B11": (1 - B10) * fluoborate * per}
        added["F19"] += 3 * fluoborate * per
    if mass:
        whole = salt.density + sum(added.values())
        for name, density in added.items():
            salt.add_nuclide(name, density)
        salt.set_density("atom/b-cm", whole)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(built.run(cwd=folder, output=False, threads=THREADS)) as found:
        return found.keff.n, found.keff.s


def main():
    done = tomllib.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(keff, case): name for name, case in CASES.items() if name not in done}
        for job in as_completed(jobs):
            done[jobs[job]] = list(job.result())
            OUT.write_text("\n".join(["# Written by leak_keff.py. keff and its standard error; names: what is in the fuel, kg of coolant that leaked (or % of gas), year of the salt.",
                                      *(f"{n} = [{done[n][0]:.5f}, {done[n][1]:.5f}]" for n in CASES if n in done)]) + "\n", encoding="utf-8")
            print(jobs[job], *done[jobs[job]], flush=True)


if __name__ == "__main__":
    main()
