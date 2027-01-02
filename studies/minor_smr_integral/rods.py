"""Control rods with the salt of 30 years: what they hold, what their guides cost, how they fall. Writes rods.toml.

    PYTHONPATH=. python studies/minor_smr_integral/rods.py          OpenMC, about an hour; finished cases are kept in rods_keff.toml
    PYTHONPATH=. uv run python studies/minor_smr_integral/rods.py --judge    the rest, minutes

Core and reflector as in surroundings.py. Six rods on a circle, over the whole height. Targets L1 to L5: docs/design/design-review.md.
Salts: minor_smr_burnup/work/, written by run.py. One seed a case.
"""

import argparse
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
BURNUP = "long_life_purge5_vessel3"
YEARS = (0, 1, 5.5, 16.5, 30)
COUNT, CIRCLE = 6, 60.0  # cm
ABSORBER, SKIN = 5.0, 0.1  # radius and thickness, cm
TUBE_INSIDE, TUBE_WALL, HOLE = 5.5, 0.2, 5.6  # cm
COLD, WARM = 823.0, 900.0  # K
KEFF = HERE / "rods_keff.toml"
WORKERS, THREADS = int(os.environ.get("WORKERS", "3")), int(os.environ.get("THREADS", "3"))
IN = [(ABSORBER, "absorber"), (ABSORBER + SKIN, "metal")]
GUIDES = {
    "tube": (IN + [(TUBE_INSIDE, None), (TUBE_INSIDE + TUBE_WALL, "metal")], [(TUBE_INSIDE, None), (TUBE_INSIDE + TUBE_WALL, "metal")]),
    "hole": (IN + [(HOLE, "salt")], [(HOLE, "salt")]),
}


def places():
    return [(CIRCLE * math.cos(2 * math.pi * i / COUNT), CIRCLE * math.sin(2 * math.pi * i / COUNT)) for i in range(COUNT)]


def cases() -> dict[str, tuple]:
    """name: year, guide, temperature, rods in, salt at rest"""
    found = {}
    for year in YEARS:
        found[f"bare_warm_{year:g}"] = (year, None, WARM, 0, False)
        for guide in GUIDES if year == 0 else ("hole",):  # the tube fails L2 eight times over with fresh salt
            found[f"{guide}_warm_{year:g}"] = (year, guide, WARM, 0, False)
            found[f"{guide}_rest_{year:g}"] = (year, guide, COLD, 5, True)
    for year in (0, 30):
        found[f"hole_one_in_{year:g}"] = (year, "hole", WARM, 1, False)
    return found


def keff(case: tuple) -> tuple[float, float]:
    import openmc

    sys.path.insert(0, str(HERE))
    from surroundings import model
    from tank import at_rest

    from minor.adapters.openmc_burnup import with_salt
    from minor.data.salt import load_salt
    from minor.design.smr import assess, load_limits

    warnings.simplefilter("ignore")
    year, guide, temperature, count, rest = case
    study = HERE.parent / "minor_smr_burnup"
    design = tomllib.loads((study / f"{BURNUP}.toml").read_text(encoding="utf-8"))["design"]
    limits = load_limits() | {"loop_volume": design["salt_outside"]}
    volume = float(assess(design, {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13}, limits)["salt_volume"])
    _, runs = pickle.loads((study / "work" / f"{BURNUP}.pickle").read_bytes())
    state = next(r for r in runs if r["year"] == year)
    spots = places()
    built = model(temperature, spots[:count], guides=(spots, *GUIDES[guide]) if guide else None)
    density = load_salt("msre_fuel").density
    salt = at_rest(state["salt"]) if rest else state["salt"]
    with_salt(built, salt, volume, density(temperature) / density(WARM), state["rates"])
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(built.run(cwd=folder, output=False, threads=THREADS)) as found:
        return found.keff.n, found.keff.s


def run():
    done = tomllib.loads(KEFF.read_text(encoding="utf-8")) if KEFF.exists() else {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(keff, case): name for name, case in cases().items() if name not in done}
        for job in as_completed(jobs):
            done[jobs[job]] = list(job.result())
            lines = ["# Written by rods.py. keff and its standard error; names: guide, state, year.",
                     *(f'"{n}" = [{done[n][0]:.5f}, {done[n][1]:.5f}]' for n in cases() if n in done)]
            KEFF.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(jobs[job], *done[jobs[job]], flush=True)


SPEED = 0.0127  # m/s of the drive, 0.5 in. a second, assumed
TRIP, LATE = 20.0, 10.0  # K over the outlet in operation, s until the rods are let go
RULES = {"speed": 0.0032, "late": 1.0}  # what the start-up asks for since round 17: slower drives, rods let go within a second
HOT = 977.6  # K, 1300 F, up to which the allowable stress of the alloy is given
AGES = (1, 5.5, 16.5, 30)
RADIAL = 1.7  # radial power peak, burnup


def reactivity(value: list[float]) -> tuple[float, float]:
    k, error = value
    return 1e5 * (1 - 1 / k), 1e5 * error / k**2


def coefficients(year: float, weak: bool = False) -> dict:
    """Of the salt alone and of the graphite, and the delayed neutrons of this salt; the finer runs where there are any. `weak`: both sums two standard errors up."""
    study = HERE.parent / "minor_smr_burnup"
    row = next(s for s in tomllib.loads((study / f"{BURNUP}.toml").read_text(encoding="utf-8"))["step"] if s["year"] == year)
    salt, total = (row[k] + 2 * weak * row[f"{k}_sigma"] for k in ("salt_coefficient", "total_coefficient"))
    for case in tomllib.loads((study / "coefficients.toml").read_text(encoding="utf-8"))["case"]:
        if case["core"] == BURNUP and case["year"] == year:
            salt, total = (case[k][0] + 2 * weak * case[k][1] for k in ("salt_coefficient", "total_coefficient"))
    found = tomllib.loads((HERE.parent / "minor_smr_plant" / f"kinetics_{BURNUP}.toml").read_text(encoding="utf-8"))["case"]
    delayed = next(c for c in found if c["year"] == year)
    return {"salt_coefficient": salt, "graphite_coefficient": total - salt, "generation_time": delayed["generation_time"],
            "delayed_fractions": tuple(delayed["beta_born"]), "decay_constants": tuple(delayed["decay_constants"])}


def plant_of(values: dict):
    from minor.coupling.plant import Plant, first_guess
    from minor.design.integral_plant import integral_thermal
    from minor.design.plant import smr_kinetics
    from minor.design.smr import load_limits
    from minor.species.decay_heat import DecayHeat

    thermal = integral_thermal(freezing=True)
    parts = {"neutronics": smr_kinetics(thermal, **values), "decay_heat": DecayHeat(mesh=thermal.core_mesh), "thermal": thermal}
    return Plant(parts, first_guess(thermal, load_limits()["thermal_power"])), thermal


def pulled(worth: float, values: dict, hold: float | None, drop: float, length: float, span: float = 500.0, step: float = 1.0,
           speed: float = SPEED, late: float = LATE) -> dict[str, float]:
    """One rod with `worth` pcm goes out at `speed`. `hold`: pcm of the rods that fall in `drop` s after the trip; None: no shutdown."""
    warnings.simplefilter("ignore")
    plant, thermal = plant_of(values)
    outlet = thermal.fuel.cells["core"]
    last = outlet.stop - 1 if isinstance(outlet, slice) else outlet[-1]
    def seen():
        return float(plant.fields["fuel_temperature"].values[last]), float(plant.fields["graphite_temperature"].values.max()), float(plant.fields["power"].values.ravel()[0]) / 1e6
    start, most, let_go = seen(), list(seen()), None
    while plant.time < span:
        now = plant.time + step
        way = min(now * speed / length, 1)
        added = worth * (way - math.sin(2 * math.pi * way) / 2 / math.pi)  # a sine of the flux over the height
        if let_go is not None and hold is not None and now > let_go:
            added -= hold * min((now - let_go) / drop, 1)
        plant.step(step, inserted_reactivity=1e-5 * added, pump_drive=1.0, coolant_drive=1.0, sink_fraction=1.0)
        values_now = seen()
        most = [max(a, b) for a, b in zip(most, values_now, strict=True)]
        if let_go is None and values_now[0] > start[0] + TRIP:
            let_go = now + late
        if hold is not None and let_go is not None and now > let_go + 30:
            break
    return {"outlet_start": start[0], "outlet": most[0], "graphite": most[1], "power": most[2], "let_go": let_go or math.inf}


def by_the_rules(worth: float, year: float, weak: bool, drop: float, length: float) -> dict[str, float]:
    """The same with the drive and the delay of RULES; the slow rod gets the time to leave the core."""
    return pulled(worth, coefficients(year, weak), 2500.0, drop, length, span=length / RULES["speed"], step=0.25, **RULES)


def allowed(values: dict, length: float) -> float:
    """pcm that one rod may hold in operation, so that its loss alone keeps the outlet below HOT."""
    low, high = 0.0, 600.0
    for _ in range(7):
        middle = (low + high) / 2
        low, high = (middle, high) if pulled(middle, values, None, 1.0, length)["outlet"] < HOT else (low, middle)
    return low


def lost_precursors() -> float:
    """pcm that delayed neutrons cost because the salt goes round."""
    plant, _ = plant_of({"salt_coefficient": 0.0, "graphite_coefficient": 0.0})
    return 1e5 * float(plant.fields["reactivity"].values[0])


def empty_hole(rise: float) -> dict[str, float]:
    """Salt that goes up the hole while the rod is out and may warm by `rise` K: speed, and how much hotter it is at the wall."""
    from minor.data.salt import load_salt
    from minor.design.channel import wall_over_mean
    from minor.design.integral import build, load_operation
    from minor.design.reference import load_design

    core, limits, salt = load_design()["core"], load_operation(), load_salt("msre_fuel")
    height, wide = core["diameter"] / 100, 2 * HOLE / 100
    middle = (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2
    density, viscosity, heat, conducts = (float(f(middle)) for f in (salt.density, salt.viscosity, salt.heat_capacity, salt.conductivity))
    # the radial peak, for rods near the axis; all of the salt's fissions as in a channel there
    own = limits["thermal_power"] * (1 - limits["graphite_heat_fraction"]) / (math.pi / 4 * height**3) / core["salt_fraction"] * RADIAL
    speed = own * height / (density * heat * rise)
    share = wall_over_mean(density * speed * wide / viscosity, round(viscosity * heat / conducts, 3))[1]
    flow = COUNT * math.pi / 4 * wide**2 * speed * density / build()["flow"]
    return {"rise": rise, "speed": speed, "wall_over_mean": share * own * wide**2 / conducts, "share_of_the_flow": flow}


def judge() -> dict[str, dict]:
    from minor.data.salt import load_salt
    from minor.design.integral import build, load_operation
    from minor.design.reference import load_design
    from minor.design.rods import Rod, fall
    from minor.design.smr import load_limits, target_keff

    done = tomllib.loads(KEFF.read_text(encoding="utf-8"))
    length, cold = load_design()["core"]["diameter"] / 100, load_operation()["inlet_temperature"]
    salt, lost = load_salt("msre_fuel"), lost_precursors()
    # the pumps may still run: the pressure that drives salt up the core also lifts the rod
    push = build()["drops"]["core"] * math.pi * ((ABSORBER + SKIN) / 100) ** 2
    # the model at its aim holds next to no xenon; the real core is critical with the xenon of the reserve, which then decays
    limits = load_limits()
    xenon = 1e5 * limits["xenon_reserve"] / target_keff(limits) ** 2
    out, held = {"count": {"lost_precursors": lost, "xenon": xenon, "push_N": push}}, {}
    out |= {f"empty_hole.rise_{rise:g}_K": empty_hole(rise) for rise in (100, 50, 25)}
    rho = {name: reactivity(value) for name, value in done.items()}
    for guide in GUIDES:
        years = [y for y in YEARS if f"{guide}_warm_{y:g}" in done]
        for year in years:
            warm, rest, bare = (rho[f"{kind}_{year:g}"] for kind in (f"{guide}_warm", f"{guide}_rest", "bare_warm"))
            out[f"{guide}.year_{year:g}"] = {
                "below_critical": warm[0] - rest[0] - lost - xenon, "below_critical_error": math.hypot(warm[1], rest[1]),
                "guides_cost": bare[0] - warm[0], "guides_cost_error": math.hypot(bare[1], warm[1])}
        rows = [out[f"{guide}.year_{year:g}"] for year in years]
        weights = [1 / r["guides_cost_error"] ** 2 for r in rows]
        cost = sum(w * r["guides_cost"] for w, r in zip(weights, rows, strict=True)) / sum(weights)
        held[guide] = min(r["below_critical"] for r in rows)
        rod = Rod(ABSORBER / 100, SKIN / 100, (TUBE_INSIDE if guide == "tube" else HOLE) / 100, length)
        gas = (0.6, 4.2e-5)  # helium-like gas at 840 K, kg/m3 and Pa s, rounded
        way = fall(rod, *(gas if guide == "tube" else (salt.density(cold), salt.viscosity(cold))),
                   drag=0.0 if guide == "tube" else push)
        out[f"{guide}.all"] = {"least_below_critical": held[guide], "guides_cost_mean": cost, "guides_cost_mean_error": sum(weights) ** -0.5,
                               "fall_s": way["time"], "fall_speed": way["speed"],
                               "L1": held[guide] >= 1000, "L2": cost <= 500, "L3": way["time"] <= 20}
    values = {y: coefficients(y) for y in AGES}
    with ProcessPoolExecutor(8) as pool:
        jobs = {}
        single = {f"one_rod_year_{y}": rho[f"hole_warm_{y}"][0] - rho[f"hole_one_in_{y}"][0] for y in (0, 30)}
        out["hole.all"] |= single
        for y in AGES:
            jobs[f"hole.pulled_year_{y:g}"] = pool.submit(pulled, max(single.values()), values[y], None, 1.0, length)
            # steps of 0.25 s: with 1 s the outlet comes out 1.4 K too low
            jobs[f"hole.pulled_and_trip_year_{y:g}"] = pool.submit(pulled, max(single.values()), values[y], 2500.0, out["hole.all"]["fall_s"], length, step=0.25)
            jobs[f"hole.pulled_and_trip_weak_year_{y:g}"] = pool.submit(pulled, max(single.values()), coefficients(y, True), 2500.0, out["hole.all"]["fall_s"], length, step=0.25)
            for weak in (False, True):
                jobs[f"hole.by_the_rules{'_weak' * weak}_year_{y:g}"] = pool.submit(by_the_rules, max(single.values()), y, weak, out["hole.all"]["fall_s"], length)
        jobs["hole.pulled_and_trip_own_worth_year_30"] = pool.submit(pulled, single["one_rod_year_30"], values[30], 2500.0, out["hole.all"]["fall_s"], length, step=0.25)
        most = {f"year_{y:g}{'_weak' * weak}": pool.submit(allowed, coefficients(y, weak), length) for y in YEARS for weak in (False, True)}
        for name, job in jobs.items():
            out[name] = job.result()
        out["allowed_in_operation"] = {name: job.result() for name, job in most.items()}
    out["hole.all"] |= {"L4": all(out[f"hole.pulled_year_{y:g}"]["outlet"] < HOT for y in AGES),
                        "L5": all(out[f"hole.pulled_and_trip_year_{y:g}"]["outlet"] < HOT for y in AGES),
                        "L5_by_the_rules": all(row["outlet"] < HOT for name, row in out.items() if name.startswith("hole.by_the_rules"))}
    return out


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--judge", action="store_true")
    if options.parse_args().judge:
        lines = ["# Written by rods.py --judge. pcm, K, MW, s; L1 to L5: target met."]
        for name, row in judge().items():
            table = ".".join(f'"{part}"' if "." in part else part for part in name.split(".", 1))
            lines += [f"\n[{table}]", *(f"{f'{k!r}' if '.' in k else k} = {str(v).lower() if isinstance(v, bool) else f'{v:.5g}'}" for k, v in row.items())]
        (HERE / "rods.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    run()


if __name__ == "__main__":
    main()
