"""Coolant salt let into the fuel on purpose, with every rod out; and purer lithium. Writes second_shutdown.toml.

    PYTHONPATH=. python studies/minor_smr_integral/second_shutdown.py          OpenMC, half an hour; finished cases are kept

Core with holes for the rods as in rods.py, coolant mixed in as in leak_keff.py. Targets C1 to C4: docs/design/design-review.md, nineteenth round;
more salt and the salt of a second burnup: thirty-ninth round.
"""

import math
import os
import pickle
import sys
import tempfile
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
OUT = HERE / "second_shutdown.toml"
WORKERS, THREADS = int(os.environ.get("WORKERS", "3")), int(os.environ.get("THREADS", "3"))
MASSES, LINE, LENGTH = (15.0, 20.0, 25.0, 30.0), 0.015, 6.0  # kg; m, inside diameter and length of the line
COLD, WARM = 823.0, 900.0  # K, as in rods.py
HOT = 889.25  # K, middle of the fuel in operation
AGAIN = "_seed1"  # the burnup once more with other random numbers
# year, kg, at rest, lithium-6 over that of the salt, which has a fifth of what it had first; burnup
CASES = {f"rest_{kg:g}_kg_{year:g}": (year, kg, True, 1.0, "") for year in (0, 1, 30) for kg in (0.0, *MASSES)}
CASES |= {f"rest_{kg:g}_kg_30{AGAIN}": (30, kg, True, 1.0, AGAIN) for kg in (0.0, *MASSES)}
CASES |= {"lithium_before_0": (0, 0.0, False, 5.0, ""), "lithium_a_fifth_0": (0, 0.0, False, 1.0, "")}


def keff(case: tuple) -> tuple[float, float]:
    import openmc
    from leak_keff import B10, BURNUP, NAF_VOLUME
    from rods import GUIDES, places
    from surroundings import model
    from tank import at_rest

    from minor.adapters.openmc_burnup import with_salt
    from minor.data.salt import load_salt
    from minor.design.leak import BORATE, borate
    from minor.design.smr import assess, load_limits

    warnings.simplefilter("ignore")
    year, mass, rest, lithium, again = case
    burnup = BURNUP + again
    study = HERE.parent / "minor_smr_burnup"
    design = tomllib.loads((study / f"{burnup}.toml").read_text(encoding="utf-8"))["design"]
    volume = float(assess(design, {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13}, load_limits() | {"loop_volume": design["salt_outside"]})["salt_volume"])
    state = next(r for r in pickle.loads((study / "work" / f"{burnup}.pickle").read_bytes())[1] if r["year"] == year)
    temperature = COLD if rest else WARM
    built = model(temperature, places()[:0], guides=(places(), *GUIDES["hole"]), particles=20000, batches=140)
    atoms = at_rest(state["salt"]) if rest else dict(state["salt"])
    atoms["Li6"] = atoms["Li6"] * lithium
    fluoborate = borate(mass)
    naf = fluoborate / BORATE
    larger = volume + naf * NAF_VOLUME
    density = load_salt("msre_fuel").density
    salt = with_salt(built, atoms, larger, density(temperature) / density(WARM), state["rates"])
    if mass:
        per = 6.02214e23 / larger * 1e-30
        added = {"Na23": naf * per, "F19": (naf + 3 * fluoborate) * per, "B10": B10 * fluoborate * per, "B11": (1 - B10) * fluoborate * per}
        whole = salt.density + sum(added.values())
        for name, value in added.items():
            salt.add_nuclide(name, value)
        salt.set_density("atom/b-cm", whole)
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(built.run(cwd=folder, output=False, threads=THREADS)) as found:
        return found.keff.n, found.keff.s


def line(mass: float) -> dict[str, float]:
    """The smallest excess of the coolant over the fuel drives the salt; time for `mass`, and BF3 if it all stays."""
    from minor.data.salt import load_salt
    from minor.design import leak
    from minor.design.integral import build

    pressures = tomllib.loads((HERE / "leak_restart.toml").read_text(encoding="utf-8"))["pressure"]
    excess = min(max(row["excess_top"], row["excess_foot"]) for row in pressures.values())  # the line starts at the higher of the two ends
    salt = load_salt("nabf4_naf_coolant")
    flow = leak.through_tube(excess, LINE, LENGTH, salt.density(787.3), salt.viscosity(787.3))
    volume = build()["fuel_volume"]
    return {"excess": excess, "flow": flow, "seconds": mass / flow, "bf3_pressure": leak.bf3_pressure(leak.borate(mass), volume, HOT), "purge_days": leak.purge_time(volume, HOT, 1e-3) / 86400}


def burnt(case: tuple) -> bool:
    """Whether the burnup of this case has reached its year."""
    from leak_keff import BURNUP

    kept = HERE.parent / "minor_smr_burnup" / "work" / f"{BURNUP}{case[4]}.pickle"
    return kept.exists() and any(r["year"] == case[0] for r in pickle.loads(kept.read_bytes())[1])


def main():
    done = tomllib.loads(OUT.read_text(encoding="utf-8")).get("keff", {}) if OUT.exists() else {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(keff, case): name for name, case in CASES.items() if name not in done and burnt(case)}
        for job in as_completed(jobs):
            done[jobs[job]] = [round(float(x), 5) for x in job.result()]
            OUT.write_text("\n".join(["[keff]", *(f"{n} = {done[n]}" for n in CASES if n in done)]) + "\n", encoding="utf-8")
            print(jobs[job], *done[jobs[job]], flush=True)
    a, b = done["lithium_before_0"], done["lithium_a_fifth_0"]
    lines = ["# Written by second_shutdown.py. keff and standard error: kg of coolant salt, year of the salt. pcm, Pa, kg/s, s, days.",
             "[keff]", *(f"{n} = {done[n]}" for n in CASES if n in done), *(text for mass in MASSES for text in ("", f"[line.kg_{mass:g}]", *(f"{k} = {v:.5g}" for k, v in line(mass).items()))),
             "", "[lithium_a_fifth]", f"gain = {1e5 * (1 / a[0] - 1 / b[0]):.0f}", f"gain_error = {1e5 * math.hypot(a[1], b[1]):.0f}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
