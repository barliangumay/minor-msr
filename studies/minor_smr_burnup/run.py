"""Thirty years of the three cores of cores.toml with fuel added on line. Writes one file per core.

    PYTHONPATH=. python studies/minor_smr_burnup/run.py [--purge 0.1] [--circuit [--tag _name] | --vessel] [--seed N] [core ...]

With --purge that share of the salt is replaced by fresh carrier melt every year; without it only
the feed displaces salt. Files of a purged core end in its per cent per year. With --circuit the
salt outside the core is that of the design file, not scaled from the DMSR; files end in _circuit.
With --vessel it is that of the one-vessel layout (minor.design.integral), and so are the temperatures;
files end in _vessel. The file without a tag was made with 5.09 m^3 and 949.8 K, _vessel2 with 5.92 m^3 and _vessel3
with the groove; from _vessel3 on, first enrichment and lithium are those of the layout too.
BURN_THREADS sets the threads of each core (3 without it). --seed 1 and up repeats a run with other random
numbers; files end in _seedN. The difference shows how far chance alone moves a result.

Needs OpenMC, OPENMC_CROSS_SECTIONS (validation/msre_openmc/README.md) and OPENMC_CHAIN_FILE
(validation/depletion/README.md). An OpenMC run of the core with the salt of that moment starts
every step. Its cross sections in two groups give the feed that holds keff to the next moment.
What the next run finds instead goes into the feed after it, and the step after allows for the same
miss, so errors do not add up. A stopped run goes on where it was: every step is kept in work/.
"""

import argparse
import os
import pickle
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
YEAR = 365.25 * 86400
YEARS = (0, 0.05, 0.15, 0.3, 0.6, 1, 1.5, 2.2, 3, 4, 5.5, 7.5, 10, 13, 16.5, 20, 25, 30)
WARM = (0, 1, 5.5, 16.5, 30)  # years at which the temperature coefficients are found too
SIZE = {"particles": 6000, "batches": 80, "inactive": 30}
TOGETHER, THREADS = 3, int(os.environ.get("BURN_THREADS", "3"))
NAMES = ("salt_fraction", "diameter", "pitch", "enrichment")
FISSILE = ("U235", "Pu239", "Pu241")
FERTILE = ("U234", "U238", "Pu238", "Pu240")


def report(salt: dict, rates) -> dict:
    """What is in the salt and where its neutrons go."""
    from minor.design.burnup import AVOGADRO, TRIVALENT, by_element, mole_fractions
    from minor.species.depletion import element

    def kg(names):
        return sum(v / AVOGADRO * int("".join(filter(str.isdigit, n.split("_")[0][1:]))) / 1000
                   for n, v in salt.items() if n in names)

    uranium = {n for n in salt if element(n) == "U"}
    plutonium = {n for n in salt if element(n) == "Pu"}
    one = rates.micro(rates.ratio(salt))
    _, lost, outside = rates.neutrons(salt)
    loss: dict = {}
    for (name, reaction), sigma in one.items():
        if reaction in ("(n,2n)", "(n,3n)", "(n,4n)"):
            continue
        rate = salt.get(name, 0.0) * sigma / lost
        kind = name if name in ("U235", "U238") else element(name)
        kind = {"Li": "carrier", "Be": "carrier", "F": "carrier"}.get(kind, kind)
        if kind not in ("U235", "U238", "U", "Pu", "carrier", "Zr", "Sm", "Xe"):
            kind = "actinides" if kind in ("Np", "Am", "Cm") else "fission_products"
        loss[kind] = loss.get(kind, 0.0) + rate
    loss["outside_salt"] = outside / lost

    def captured(names, reactions):
        return sum(salt.get(n, 0.0) * one.get((n, r), 0.0) for n in names for r in reactions)

    parts = mole_fractions(salt)
    atoms = by_element(salt)
    return {
        "uranium": kg(uranium), "u235": kg({"U235"}), "plutonium": kg(plutonium),
        "fissile_plutonium": kg({"Pu239", "Pu241"}), "enrichment": kg({"U235"}) / kg(uranium),
        "uf4_fraction": parts["UF4"], "puf3_fraction": parts["PuF3"],
        "trifluoride_fraction": parts["trifluorides"] + parts["PuF3"],
        "lanthanide_atoms": sum(atoms.get(e, 0.0) for e in TRIVALENT[:-4]),
        "li6": salt["Li6"],
        "conversion_ratio": captured(FERTILE, ("(n,gamma)",))
        / captured(FISSILE, ("(n,gamma)", "fission")),
        **{f"loss_{n}": v for n, v in sorted(loss.items())},
    }


def burn(name: str, design: dict, years=YEARS, size: dict = SIZE, warm=WARM,
         folder: Path = HERE / "work", purge: float = 0.0,
         outside: float | None = None, operation: dict | None = None, lithium: float = 1.0, again: int = 0) -> list[dict]:
    from minor.adapters.openmc_burnup import coefficients, transport
    from minor.adapters.openmc_msre import load_spec
    from minor.adapters.openmc_smr import enriched
    from minor.design.burnup import (
        AVOGADRO,
        BARN,
        NoFeed,
        Rates,
        _balance,
        advance,
        carrier_of,
        expected_miss,
        start_salt,
        that_matter,
    )
    from minor.design.smr import assess, load_limits, target_keff
    from minor.species.msre_depletion import load_chain, load_msre_micro

    limits, chain, spec = load_limits() | (operation or {}), load_chain(), load_spec()
    if outside is not None:
        limits = limits | {"loop_volume": outside}
    spec["salt"]["li7_atom_fraction"] = 1 - lithium * (1 - spec["salt"]["li7_atom_fraction"])
    power, aim = limits["thermal_power"] * limits["capacity_factor"], target_keff(limits)
    chain_file = os.environ["OPENMC_CHAIN_FILE"]
    core = {n: design[n] for n in NAMES}
    volume = float(assess(core, {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13},
                          limits)["salt_volume"])
    salt = start_salt(enriched(spec, core["enrichment"]), volume)

    replaced = {"purge": purge / YEAR, "carrier": carrier_of(salt)}

    # which nuclides matter, from a rough burnup with cross sections of the MSRE
    micro = load_msre_micro() | {
        ("U238", "(n,gamma)"): 2.5 * BARN, ("Li6", "(n,t)"): 100 * BARN}
    nu = {"U235": 2.43, "Pu239": 2.87, "Pu241": 2.93}
    made, lost = _balance(salt, micro, micro, nu, 1.0)
    # these cross sections leave a salt with little uranium-235 below the keff asked for; the rough burnup then runs lower
    level = aim if made / lost > aim else 0.97 * made / lost
    rough = Rates.balanced(level, salt, micro, micro, nu, ratio=1.0, thermal_share=1.0)
    salts = [salt]
    for span in (0.1, 2, 5, 10, 10):
        salts.append(advance(chain, salts[-1], rough, power, span * YEAR, level).salt)
    nuclides = that_matter(salts, micro)

    folder.mkdir(exist_ok=True)
    saved = folder / f"{name}.pickle"
    rows, runs = pickle.loads(saved.read_bytes()) if saved.exists() else ([], [])
    if runs:
        if "next" not in runs[-1]:  # 30 years done, or no feed could go on
            return rows
        salt = runs[-1]["next"]
    for i in range(len(rows), len(years)):
        found = transport(spec, core, salt, volume, chain_file, nuclides,
                          runs[-1]["rates"] if runs else None, seed=1000 * again + i + 1, threads=THREADS, **size)
        rates = found.pop("rates")
        heat = assess(core, found, limits)
        row = {"year": years[i], **found, "keff_aim": aim,
               "keff_expected": runs[-1]["expected"] if runs else aim,
               "graphite_temperature": float(heat["graphite_temperature"]),
               "graphite_life": float(heat["graphite_life"]), **report(salt, rates)}
        if years[i] in warm:
            warmer = coefficients(spec, core, salt, volume, rates, seed=1000 * again + 50 + i, threads=THREADS, **size)
            row |= {n: v for n, v in warmer.items() if "coefficient" in n}
        run = {"year": years[i], "salt": salt, "rates": rates}
        if i + 1 < len(years):
            span = years[i + 1] - years[i]
            miss = 0.0
            if runs:  # what the last step got wrong it gets wrong again, as long as it is as long
                miss = expected_miss(row["keff"], runs[-1]["model"], span, years[i] - years[i - 1])
            try:
                step = advance(chain, salt, rates, power, span * YEAR, aim - miss, **replaced)
            except NoFeed as error:
                # a result, not a fault: more of this feed no longer raises keff enough
                rows.append(row)
                runs.append(run)
                saved.write_bytes(pickle.dumps((rows, runs)))
                print(name, f"ends at {years[i]:g} y, keff {row['keff']:.4f}: {error}", flush=True)
                return rows
            gone = sum(step.discarded.values()) / AVOGADRO * 0.238
            u235_gone = step.discarded.get("U235", 0.0) / AVOGADRO * 0.235
            row |= {"feed_rate": step.feed * YEAR / AVOGADRO * 0.238, "flux": step.flux / 1e4,
                    "discarded_heavy": gone, "discarded_u235": u235_gone}
            run |= {"next": step.salt, "model": step.keff, "expected": step.keff + miss}
            salt = step.salt
        rows.append(row)
        runs.append(run)
        saved.write_bytes(pickle.dumps((rows, runs)))
        print(name, f"{row['year']:g} y keff {row['keff']:.4f} (expected {row['keff_expected']:.4f})"
              f" feed {row.get('feed_rate', 0):.0f} kg/y U {row['uranium']:.0f} kg", flush=True)
    return rows


def write(name: str, design: dict, rows: list[dict], outside: float | None = None, operation: dict | None = None):
    lines = ["# Written by run.py. years, K, kg, kg of uranium per year until the next row, 1/K,",
             "# 1/(cm^2 s); loss_: share of all neutrons lost.", "\n[design]",
             *(f"{n} = {design[n]}" for n in NAMES)]
    if outside is not None:
        lines.append(f"salt_outside = {outside}  # m^3, core and plenums not included")
    lines += [f"{n} = {v}" for n, v in (operation or {}).items()]
    for row in rows:
        lines.append("\n[[step]]")
        lines += [f"{n} = {float(v):.6g}" for n, v in row.items()]
    (HERE / f"{name}.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def made_with(name: str) -> float | None:
    """Salt outside the core, m^3, in a result file of an earlier run; None without such a file."""
    path = HERE / f"{name}.toml"
    if not path.exists():
        return None
    return tomllib.loads(path.read_text(encoding="utf-8"))["design"].get("salt_outside")


def designs() -> dict:
    """The picks of cores.py; the reference core as the design file gives it."""
    from minor.design.reference import load_design

    picks = tomllib.loads((HERE / "cores.toml").read_text(encoding="utf-8"))["design"]
    picks["long_life"] = picks["long_life"] | load_design()["core"]
    return picks


def main():
    picks = designs()
    options = argparse.ArgumentParser()
    options.add_argument("--purge", type=float, default=0.0, help="share of the salt per year")
    options.add_argument("--circuit", action="store_true", help="salt of the sized circuit")
    options.add_argument("--vessel", action="store_true", help="salt of the one-vessel layout")
    options.add_argument("--tag", default="", help="added to the names, to keep the files of an earlier round")
    options.add_argument("--seed", type=int, default=0, help="repeat with other random numbers")
    options.add_argument("cores", nargs="*", default=[])
    given = options.parse_args()
    if given.circuit and given.vessel:
        options.error("--circuit and --vessel give different volumes: choose one")
    names, purge = given.cores or list(picks), given.purge
    mark = f"_purge{100 * purge:g}" if purge else ""
    outside, operation, lithium = None, None, 1.0
    if given.circuit:
        from minor.design.reference import load_design

        mark, outside = mark + "_circuit" + given.tag, load_design()["salt"]["outside_core"]
    if given.vessel:
        from minor.adapters.openmc_msre import load_spec
        from minor.design.integral import build, load_choices

        mark, outside = mark + "_vessel" + given.tag, round(build()["outside"], 4)
        choices = load_choices()
        operation = {"outlet_temperature": choices["operation"]["outlet_temperature"]}
        lithium = choices["fuel"]["lithium_6"] / (1 - load_spec()["salt"]["li7_atom_fraction"])
        picks = {n: picks[n] | {"enrichment": choices["fuel"]["enrichment"]} for n in names}
    mark += f"_seed{given.seed}" if given.seed else ""
    if outside is not None:
        for name in names:
            made = made_with(name + mark)
            if made not in (None, outside):
                raise SystemExit(f"{name + mark}.toml was made with {made} m^3 of salt outside the core, "
                                 f"the design says {outside}: move it and its file in work/ first")
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    with ProcessPoolExecutor(TOGETHER) as pool:
        jobs = {pool.submit(burn, n + mark, picks[n], purge=purge, outside=outside, operation=operation, lithium=lithium,
                            again=given.seed): n for n in names}
        for job in as_completed(jobs):
            name = jobs[job]
            if job.exception():
                print(name, "failed:", repr(job.exception()), flush=True)
            else:
                write(name + mark, picks[name], job.result(), outside, operation)


if __name__ == "__main__":
    main()
