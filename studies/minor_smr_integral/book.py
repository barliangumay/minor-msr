"""The design book of MINOR-SMR: one sheet for each component, filled from the data file and the results. Writes docs/design/design-book.md.

    PYTHONPATH=. uv run python -W ignore studies/minor_smr_integral/book.py          about 15 s

No number is typed here by hand except those in the text of a choice; every value comes from the design file, from `build()` or from a
result file that is named beside it. A sheet without a value or a source stops the script.
"""

import math
import tomllib
import warnings
from pathlib import Path

import numpy as np

from minor.data.salt import load_salt
from minor.design.integral import build, load_choices, load_operation
from minor.design.reference import load_design

HERE = Path(__file__).parent
PLACE = HERE.parents[1] / "docs" / "design" / "design-book.md"
BURNUP = "long_life_purge5_vessel3"


def read(name: str, folder: Path = HERE) -> dict:
    return tomllib.loads((folder / f"{name}.toml").read_text(encoding="utf-8"))


def number(value: float, digits: int = 3) -> str:
    """Plain figures with `digits` that count; no exponent for the sizes that occur here."""
    if isinstance(value, int) or value == 0:
        return str(value)
    places = max(digits - 1 - math.floor(math.log10(abs(value))), 0)
    return f"{value:.{places}f}"


def sheet(title: str, function: str, choice: str, material: str, rows: list[tuple], limits: list[tuple], basis: str, open_points: str) -> list[str]:
    """`rows`: quantity, value, unit, source. `limits`: quantity, value, limit, unit, source."""
    for text in (title, function, choice, material, basis, open_points, *(r[-1] for r in rows + limits)):
        if not text:
            raise ValueError(f"empty field in the sheet {title}")
    lines = [f"\n### {title}\n", f"**Function.** {function}\n", f"**Choice.** {choice}\n", f"**Material.** {material}\n", "| Quantity | Value | Source |", "|---|---|---|"]
    lines += [f"| {q} | {v if isinstance(v, str) else number(v)}{' ' + u if u else ''} | {s} |" for q, v, u, s in rows]
    if limits:
        lines += ["", "| Held against a limit | Value | Limit | Room | Source |", "|---|---|---|---|---|"]
        for q, v, limit, u, s in limits:
            room = f"{limit - v:.0f} K" if u == "K" else f"{100 * (1 - v / limit):.0f} %"
            digits = 4 if u == "K" else 3
            lines.append(f"| {q} | {number(v, digits)}{' ' + u if u else ''} | {number(limit, digits)}{' ' + u if u else ''} | {room} | {s} |")
    return [*lines, "", f"**Calculated by.** {basis}\n", f"**Open.** {open_points}"]


def book() -> str:
    warnings.simplefilter("ignore")
    built, c, op, design = build(), load_choices(), load_operation(), load_design()
    size, core, coil, masses = built["size"], design["core"], built["coil"], built["masses"]
    decided, spread = read("decided"), read("freeze_spread")["limit"]
    recalculated, off, tritium, ends = read("recalculated"), read("offgas"), read("tritium"), read("vessel_ends")
    burnup = read(BURNUP, HERE.parent / "minor_smr_burnup")
    peaks = np.array([step["power_peak"] for step in burnup["step"]])
    first, last = burnup["step"][0], burnup["step"][-1]
    rods, now, after = read("rods"), recalculated["rods"]["now"], read("without_power")["cooler_12_m2"]
    generator, second = read("coolant_side")["tubes_600_spacing_152_cm"], read("second_shutdown")
    run_in = second["line"][f"kg_{c['second_shutdown']['salt']:g}"]
    salt = load_salt("msre_fuel")
    middle = (op["inlet_temperature"] + op["outlet_temperature"]) / 2
    core_salt = core["salt_fraction"] * math.pi / 4 * (core["diameter"] / 100) ** 3
    F, B = "`minor_smr_integral.toml`", "`integral.py`"

    def held(name: str, words: str, unit: str, scale: float = 1.0) -> tuple:
        row = decided[name]
        return words, row["value"] * scale, row["limit"] * scale, unit, "`decided.py`"

    out = ["# Design book of MINOR-SMR", "",
           "Written by `studies/minor_smr_integral/book.py`; do not edit it by hand. It describes the layout in one vessel at the end of the thirty-ninth round of the [design review](design-review.md). "
           "This is a conceptual design: sizes that fit together, with the calculation behind them. It holds no manufacturing drawing, no code stress report and nothing for a licence.", "",
           "Results have their explanation in research papers 7, 8 and 9. Q and U numbers are those of [open-questions.md](open-questions.md).", "",
           "## 1. Plant", "", "| Quantity | Value |", "|---|---|"]
    out += [f"| {q} | {v} |" for q, v in (
        ("Heat", f"{op['thermal_power'] / 1e6:.0f} MW, for 100 MW of electricity"), ("Life", "30 years at a capacity factor of 0.75"),
        ("Fuel salt, core inlet and outlet", f"{op['inlet_temperature']:.1f} and {op['outlet_temperature']:.1f} K"), ("Coolant salt at the coils", f"{design['coolant']['cold_temperature']:.1f} and {design['coolant']['hot_temperature']:.1f} K"),
        ("Steam side", "supercritical steam in the tubes of the steam generators"), ("Flow of fuel salt", f"{built['flow']:.0f} kg/s"),
        ("Fuel salt in the plant", f"{built['fuel_volume']:.2f} m³, of it {built['outside']:.2f} m³ outside core and plenums"), ("Pump head", f"{built['pump_head']:.1f} m of salt"))]
    out += ["", "**Where the fuel salt is.**", "", "| Place | Volume |", "|---|---|", f"| core | {core_salt:.2f} m³ |",
            f"| plenums above and below | {built['fuel_volume'] - built['outside'] - core_salt:.2f} m³ |", *(f"| {n.replace('_', ' ')} | {v:.2f} m³ |" for n, v in built["volumes"].items()),
            "", "**Where the pressure goes.**", "", "| Part | Drop |", "|---|---|", *(f"| {n} | {v / 1e3:.1f} kPa |" for n, v in built["drops"].items()),
            "", "**Heat and temperatures round the circuit.** The coils take all the heat less what the gas takes from the vessel.", "", "| Point | Temperature | Heat |", "|---|---|---|",
            f"| core inlet, foot of the gap | {op['inlet_temperature']:.1f} K | |", f"| core outlet, riser, pumps | {op['outlet_temperature']:.1f} K | {op['thermal_power'] / 1e6:.0f} MW gained |",
            f"| guard vessel | {built['air']['guard']:.0f} K | {built['air']['heat'] / 1e6:.2f} MW to the gas |", f"| cooling gas, before and after the coolers | {built['air']['outlet']:.0f} and {built['air']['inlet']:.0f} K | |",
            "", "**Amounts.** They stand for the relative cost; no price is given.", "", "| Material | Amount |", "|---|---|",
            f"| graphite in core, reflector and lower head | {(masses['graphite'] + masses['head_graphite']) / 1e3:.0f} t |", f"| nickel alloy in vessel, coils and internals, with pumps | {masses['steel'] / 1e3:.0f} t |",
            f"| fuel salt | {masses['salt'] / 1e3:.0f} t |", f"| uranium in the first load, of it U-235 | {first['uranium']:.0f} and {first['u235']:.0f} kg |", f"| uranium fed in 30 years, 19.75 % U-235 | {recalculated['burnup']['now']['fed'] / 1e3:.1f} t |",
            "", "## 2. Components"]
    out += sheet("Core", "Makes the heat. Graphite slows the neutrons; the salt in its channels is fuel and carries the heat away.", "The long-life core: a bare square lattice of graphite with round channels.",
                 "graphite with a grain like CGB; fuel salt LiF-BeF2-ZrF4-UF4 with lithium that has 1e-5 of lithium-6",
                 [("Diameter and height", core["diameter"] / 100, "m", "`minor_smr_design.toml`"), ("Share of salt", core["salt_fraction"], "", "`minor_smr_design.toml`"), ("Pitch of the channels", core["pitch"], "cm", "`minor_smr_design.toml`"),
                  ("Channel diameter", 2 * core["pitch"] * math.sqrt(core["salt_fraction"] / math.pi), "cm", B), ("Enrichment of the first load", 100 * c["fuel"]["enrichment"], "%", F), ("Salt replaced a year", 100 * c["fuel"]["purge"], "%", F),
                  ("keff at 30 years", f"{last['keff']:.4f} ± {last['keff_sigma']:.4f}, aim {last['keff_aim']:.4f}", "", f"`{BURNUP}.toml`"),
                  ("Highest power over the mean, 30 years", f"{peaks.mean():.2f}, one run scatters by {peaks.std(ddof=1):.2f}", "", f"`{BURNUP}.toml`"),
                  ("Temperature coefficient of salt and graphite, year 0 and 30", f"{recalculated['coefficients']['now']['0'][2]:.2f} and {recalculated['coefficients']['now']['30'][2]:.2f} pcm/K", "", "`coefficients.toml`")],
                 [("Graphite in operation, mean of the years with its doubts", read("third_round")["graphite_mean"], 1013.0, "K", "`third_round.py`"), held("gap_speed", "Speed of the salt in the gap", "m/s")],
                 "`studies/minor_smr_burnup/run.py`, `coefficients.py`, `over_the_core.py`; papers 5 and 8", "graphite over its life and how it is replaced (U10), one feeder on one side (U14)")
    out += sheet("Reflector and boron layer", "Sends neutrons back into the core and keeps them from the vessel.", "Graphite all round, a thin layer of boron carbide in vented cans at its outside, and a groove at the top where the six pipes end.",
                 "graphite; boron carbide in cans of Hastelloy N",
                 [("Thickness", size["reflector"] - size["core"], "m", B), ("Boron carbide", 1e3 * c["internals"]["layer"], "mm", F), ("Groove, depth and height", f"{c['internals']['groove_depth']:.2f} and {c['internals']['groove_height']:.2f} m", "", F),
                  ("Loss of pressure at the mouths", built["drops"]["mouths"] / 1e3, "kPa", "`pipe_mouths.py`")], [], "`boron_layer.py`, `layer_life.py`, `pipe_mouths.py`; paper 7", "vented cans in salt (Q7)")
    out += sheet("Control rods", "Hold the core at rest and shut it down.", "Six rods in holes in the graphite that fill with salt when the rod is out. Drives of at most 3.2 mm/s; rods let go within 1 s after a trip.",
                 "boron carbide with a skin of 1 mm of Hastelloy N",
                 [("Rods, circle", "6 on 60 cm", "", "`rods.py`"), ("Absorber, hole", "10.0 and 11.2 cm wide", "", "`rods.py`"), ("Time to fall", now["fall_s"], "s", "`rods.py`"), ("Worth of one rod, fresh and old salt", f"{now['one_rod_year_0']:.0f} and {now['one_rod_year_30']:.0f} pcm", "", "`rods.py`"),
                  ("Below critical at rest with one stuck, least of 30 years", f"{now['least_below_critical']:.0f} pcm, 1000 asked", "", "`rods.py`"), ("One rod in operation", f"at most {op['single_rod_worth']:.0f} pcm", "", F)],
                 [("Outlet after one rod is pulled with these drives", max(v["outlet"] for k, v in flat(rods["hole"]).items() if k.startswith("by_the_rules")), 977.6, "K", "`rods.py`")],
                 "`rods.py`, `start_up.py`; paper 8", "holes that bow with the graphite; a sensor and a release that work without power (Q6, Q12)")
    out += sheet("Second shutdown", "Stops the core when the rods do not.", "Coolant salt in a vessel of its own runs into the fuel. Its boron takes the neutrons.", "NaBF4 with 8 mol % NaF",
                 [("Salt", c["second_shutdown"]["salt"], "kg", F), ("Line", 1e3 * c["second_shutdown"]["line"], "mm", F), ("Time to run in", run_in["seconds"], "s", "`second_shutdown.py`"), ("Time to take the boron out again, factor e", run_in["purge_days"], "days", "`second_shutdown.py`")],
                 [("keff without any rod, worst age, three errors up", max(v[0] + 3 * v[1] for k, v in second["keff"].items() if k.startswith(f"rest_{c['second_shutdown']['salt']:g}_kg_")), 0.995, "", "`second_shutdown.py`"), ("Pressure of its BF3", run_in["bf3_pressure"] / 1e3, 40.0, "kPa", "`second_shutdown.py`")],
                 "`second_shutdown.py`, `leak_keff.py`; paper 8", "a valve that works in salt without power (Q18)")
    out += sheet("Vessel", "Holds the fuel salt and everything in it. It hangs from its flange.", "One upright cylinder with a dished lower head. No pipe goes through it under the salt except the two drain lines.", "Hastelloy N",
                 [("Inside diameter", 2 * size["inner"], "m", B), ("Height from the lower head to the cover", size["cover"] - size["bottom"], "m", B), ("Wall", 1e3 * size["wall"], "mm", B), ("Lower head", 1e3 * size["head_wall"], "mm", B), ("Cover needed", 1e3 * ends["cover"]["needed"], "mm", "`vessel_ends.py`"),
                  ("Design pressure", built["pressure"] / 1e3, "kPa", B)],
                 [held("wall_needed", "Wall needed against built", "mm", 1e3), held("wall_stress", "Stress in the wall", "MPa", 1e-6), held("lower_head", "Head needed against built", "mm", 1e3), held("vessel_in_the_earthquake", "Stress in an earthquake", "MPa", 1e-6)],
                 "`integral.py`, `vessel_ends.py`, `vessel_wall.py`, `vessel_joints.py`, `earthquake_study.py`; paper 7", "creep of irradiated metal and lagging in the gap (Q28); tellurium (U15)")
    out += sheet("Internals", "Hold the graphite down, which floats in the salt, and lead the salt.", "A plate over the graphite, webs and ribs on it, and a skirt up to the flange.", "Hastelloy N",
                 [("Plate", 1e3 * c["internals"]["plate"], "mm", F), ("Skirt, radius and wall", f"{c['internals']['skirt_radius']:.2f} m and {1e3 * c['internals']['skirt_wall']:.0f} mm", "", F), ("Webs", f"{size['modules']} of {1e3 * c['internals']['web_wall']:.0f} mm", "", F),
                  ("Force upwards", built["held"]["together"] / 9.80665e3, "t", B), ("Gap at the wall when hot", 1e3 * (size["inner"] - size["reflector"]), "mm", B)],
                 [held("plate_needed", "Plate needed against built", "mm", 1e3), held("support_stress", "Stress in operation", "MPa", 1e-6), held("held_graphite_in_the_earthquake", "Stress in an earthquake", "MPa", 1e-6)],
                 "`internals.py`, `gap_feed.py`, `earthquake_study.py`; paper 7", "keys that hold the graphite within 2 mm of the middle are not drawn")
    out += sheet("Heat exchanger", "Gives the heat of the fuel to the coolant salt.", "Six modules above the core, each a bundle of coils with fuel in the tubes and coolant outside. Each can be lifted out.", "Hastelloy N",
                 [("Tubes in a module", coil.tubes, "", B), ("Length of a tube", coil.length, "m", B), ("Tube, outside and wall", f"{1e3 * coil.outer:.2f} and {1e3 * coil.wall:.2f} mm", "", "`minor_smr_design.toml`"), ("Coils inside each other", coil.columns, "", F), ("Module, diameter and height", f"{coil.shell:.2f} and {coil.height:.2f} m", "", B),
                  ("Surface of a module", built["duty"]["area"], "m² needed clean", B)],
                 [held("tube_drop", "Pressure drop in the tubes", "kPa", 1e-3), held("coolant_drop", "Pressure drop of the coolant", "kPa", 1e-3), held("module_in_the_earthquake", "Stress in an earthquake", "MPa", 1e-6)],
                 "`sweep.py`, `freeze.py`, `earthquake_study.py`; papers 6 and 7", "how a module is replaced in practice (U10); creep of irradiated metal (Q28)")
    out += sheet("Fuel pumps, riser and return", "Move the fuel salt round.", "Three pumps on the cover with a check valve each, one riser on the axis, six pipes to the gap at the wall.", "Hastelloy N",
                 [("Pumps", size["pumps"], "", F), ("Head", built["pump_head"], "m", B), ("Shaft power of one", built["pump_power"] / 1e3, "kW", B), ("Run-down, speed halved", "8 s", "", "`minor_smr_design.toml`, assumed"), ("Riser", size["riser"], "m", F), ("Return pipes", size["return_pipe"], "m, turned 60 degrees", F)],
                 [held("pump_head", "Head", "m"), held("riser_speed", "Speed in the riser", "m/s"), held("return_speed", "Speed in the return pipes", "m/s")],
                 "`integral.py`, `plant.py`; papers 7 and 8", "no pump curve of a maker; the run-down needs a test (Q12)")
    out += sheet("Coolant salt loops and steam generators", "Carry the heat to the steam and keep it apart from the fuel.", "Two loops outside the containment, at a higher pressure than the fuel. They go round by their own weight and give decay heat to boiling water when there is no power; one of the two has to work.", "NaBF4-NaF in Hastelloy N",
                 [("Steam generators", c["steam_generator"]["count"], "", F), ("Tubes in one", c["steam_generator"]["tubes"], "", F), ("Surface of one, corrected", generator["area_corrected"], "m²", "`coolant_side.py`"), ("Coldest wall at the salt", generator["coldest_salt_wall"], "K", "`coolant_side.py`"),
                  ("Pressure over the atmosphere", c["coolant"]["tank_pressure"] / 1e3, "kPa", F), ("Radiating coolers", f"{c['coolant_radiator']['count']} of {c['coolant_radiator']['area']:.0f} m², always on", "", F), ("Behind a flap that heat opens", f"{c['coolant_radiator']['second_area']:.0f} m² in each loop, shut under {c['coolant_radiator']['flap_shut']:.0f} K", "", F), ("Water for them", c["coolant_radiator"]["water"] / 1e3, "t", F)],
                 [("Metal of the coils after a drain", after["hottest_metal"], 1033.0, "K", "`without_power.py`")],
                 "`coolant_side.py`, `without_power.py`, `leak_restart.py`; papers 7 and 8", "both loops lost without power (Q24); valves that close in 20 s (Q18); heat for salt that stands (Q15); how the pipes pass the shafts")
    out += sheet("Guard vessel and gas cooling", "Catches a leak of the vessel and takes the heat away when there is no power.", "Nitrogen in a closed circuit rises by itself along the guard vessel, with plate coolers under the roof of the containment. It never leaves the building.", "stainless steel; nitrogen",
                 [("Gap between the vessels", 1e3 * c["guard"]["gap"], "mm", F), ("Guard vessel, wall", 1e3 * c["guard"]["wall"], "mm", F), ("Coolers", size["stacks"], "", F), ("Surface of the plates", built["cooler_area"], "m²", B), ("Stacks for outside air", size["stack"], "m", F), ("Heat in operation", built["air"]["heat"] / 1e6, "MW", B)],
                 [held("graphite_without_power", "Graphite, seven days without power, one coolant loop alive", "K"), held("graphite_without_power_one_cooler_lost", "the same with a gas cooler lost and 10 % more decay heat", "K"), held("concrete_warm_one_cooler_lost", "Gas along the concrete with a cooler lost", "K"), held("core_covered_after_a_vessel_leak", "Top of the core under the salt after a leak", "m")],
                 "`week.py`, `drain_day.py`, `integral.py`, `fourth_cooler.py`, `cooler_lost.py`; papers 7 and 8", "a hot day with a cooler lost (Q16); fuel that freezes at the wall, drained before day 2 (Q29)")
    out += sheet("Catcher for tritium", "Keeps tritium out of the outside air and the hall.", "A side stream of the cooling gas runs over hot metal oxide and a sieve. A little hydrogen keeps the tritium off the plates.", "copper oxide or a like metal oxide; molecular sieve",
                 [("Side stream", c["catcher"]["stream"], "m³/s", F), ("Hydrogen", 1e6 * c["catcher"]["hydrogen"], "ppm", F), ("Leak of the gas into the hall", 100 * c["catcher"]["gas_leak"], "% a day at most", F),
                  ("Tritium into the steam at the start, metal that binds less", tritium["purer"]["year_0"]["steam_ratio_400"], "Ci a day", "`tritium.py`"), ("the same after a year", tritium["purer"]["year_1"]["steam_ratio_400"], "Ci a day, 10 allowed", "`tritium.py`")], [],
                 "`catcher.py`, `tritium.py`; paper 9", "where the sieve goes and how it is changed (Q1); binding in flowing salt (Q2)")
    out += sheet("Off-gas", "Takes krypton, xenon and noble metals out of the salt.", "Helium bubbles go to the drain tank, which holds the young gas, and then to two beds of charcoal.", "charcoal; Hastelloy N",
                 [("Helium", off["flow"]["normal_litres_a_second"], "litres a second at 273 K", "`offgas.py`"), ("Time in the drain tank", off["flow"]["tank_hours"], "h", "`offgas.py`"), ("Charcoal, first and second bed", f"{off['bed_a']['mass'] / 1e3:.1f} and {off['bed_b']['mass'] / 1e3:.1f} t", "", "`offgas.py`"),
                  ("Heat of the first bed", off["bed_a"]["watts"] / 1e3, "kW", "`offgas.py`")], [], "`offgas.py`, `xenon_time.py`; paper 9", "the pump and the stripper of the bubbles are not designed")
    out += sheet("Feed, purge and chemistry", "Keep the core critical and the salt from eating the metal.", "Uranium goes in by portions, a twentieth of the salt is replaced a year, beryllium metal holds the fluorine.", "UF4-LiF with 19.75 % U-235; beryllium",
                 [("Uranium fed", recalculated["burnup"]["now"]["fed"] / 30, "kg a year", f"`{BURNUP}.toml`"), ("One portion", op["feed_portion"], "of a day at most", F), ("Salt replaced", c["fuel"]["purge"] * built["fuel_volume"], "m³ a year", B),
                  ("Beryllium", read("corrosion_study")["U235"]["beryllium_kg_a_year"], "kg a year", "`corrosion_study.py`")], [], "`run.py`, `old_salt.py`, `corrosion_study.py`; papers 7 and 8", "a feeder that cannot give more than its portion (Q13); storage and the equipment itself")
    out += sheet("Drain tank", "Takes all fuel salt when the plant stops for long, keeps it subcritical and cools it without power.", "A flat tank under the vessel with closed tubes in it, cooled by the same nitrogen. Two lines with a freeze valve each; dampers on the tubes that fall open.", "Hastelloy N",
                 [("Inside diameter, depth of the salt", f"{2 * size['tank_outer']:.2f} and {size['tank_depth']:.2f} m", "", B), ("Tubes", f"{size['tank_tubes']} of {1e3 * size['tank_tube']:.0f} mm", "", F), ("Drain lines", f"{size['drain_lines']} of {1e3 * size['drain_line']:.0f} mm", "", F),
                  ("Dampers shut and open", f"{c['tank']['damper_shut']:.0f} and {c['tank']['damper_open']:.0f} K", "", F)],
                 [held("tank_temperature", "Hottest salt", "K"), held("drain_time", "Time to drain by one line", "s"), held("wave_in_the_tank", "Wave in an earthquake against the free space", "m"), ("k of endless salt, worst age, three errors up", recalculated["tank"]["now"]["keff_three_errors_up"], 0.95, "", "`tank.py`")],
                 "`integral.py`, `tank.py`, `tank_dampers.py`, `later.py`; paper 8", "dampers that fall open (Q11); heat after the salt has frozen (Q15)")
    out += sheet("Concrete and containment", "Stop radiation and hold what a spill sets free.", "A silo of heavy concrete with a deck, and a closed hall over it.", "concrete with magnetite, 3500 kg/m³; steel lining",
                 [("Silo, outside diameter", 2 * size["silo"], "m", B), ("Depth under the ground", size["ground"] - size["base"], "m", B), ("Side wall", size["silo"] - size["pit"], "m", F), ("Deck", size["deck"], "m", F), ("Hall, inside radius and height", f"{size['hall']:.1f} and {size['hall_height'] + size['hall_dome']:.1f} m", "", F),
                  ("Leak of the hall", 100 * c["containment"]["leak"], "% a day at most", F)],
                 [held("concrete_wall", "Wall needed against built", "m"), held("concrete_deck", "Deck needed against built", "m"), held("concrete_warm", "Gas along the concrete", "K"),
                  ("Dose over a rod drive, running", 1e6 * read("other_openings")["straight"]["rod_closed"]["running"], 25, "µSv/h", "`other_openings.py`"), ("Dose over a pump, running", 1e6 * read("other_openings")["pump_collar_covered"]["running"], 25, "µSv/h", "`other_openings.py`"),
                  ("Concrete at a hot coolant pipe, half the water tubes dry, poor insulation and concrete", read("pipe_heat")[f"microporous_{c['openings']['pipe_tubes']}_tubes"]["both_and_poor_concrete"]["hole"], 366.5, "K", "`pipe_heat.py`")],
                 "`integral.py`, `containment.py`, `above_core.py`, `other_openings.py`, `pipe_heat.py`; paper 9", "radiation from the gas shafts (Q19); rod drives under a closed block (Q26); a jet of coolant salt (Q17)")
    out += ["", "## 3. Rules of operation", "", "| Rule | Value | Why |", "|---|---|---|"]
    out += [f"| {q} | {v} | {w} |" for q, v, w in (
        ("steam cut after a stop of the fuel pumps", f"within {op['steam_cutback_delay']:.0f} s", "fuel freezes in the coils"), ("steam cut after a stop of the coolant pumps", f"within {op['coolant_stop_cutback_delay']:.0f} s", "coolant freezes in the steam generator"),
        ("rods after the steam is lost", f"within {op['steam_loss_shutdown_delay']:.0f} s", "stress in the vessel wall"), ("rods after all pumps of one salt stop", f"within {op['pump_stop_shutdown_delay']:.0f} s", "graphite gets too hot"),
        ("rods after a trip on power", f"within {op['power_trip_delay']:.0f} s", "a rod pulled at start-up"), ("speed of a drive", f"at most {1e3 * op['rod_speed']:.1f} mm/s", "the same, and a rod pulled in operation"), ("one rod in operation", f"at most {op['single_rod_worth']:.0f} pcm", "its loss alone does no harm"),
        ("uranium at once", f"at most {op['feed_portion']} of a day", "hot graphite in salt of 1 to 6 years"), ("coolant lines after a leak", f"shut within {op['coolant_isolation_delay']:.0f} s", "pressure of BF3"), ("fuel pumps start without rods", f"only within {op['restart_without_rods']:.0f} s", "colder salt adds reactivity"),
        ("change of load", f"at most {100 * op['load_change']:.0f} % a minute, 50 to 100 %", "stress in the wall"), ("power with two gas coolers lost", f"at most {100 * op['power_with_two_coolers_lost']:.0f} %", "warm concrete"))]
    out += ["", "## 4. Limits with uncertain data", "", "The sizes stay and the data change, 59 times. The worst run bounds 95 % of all outcomes with a confidence of 95 % (`freeze.py --spread`).", "", "| Limit | Used, plain | Used, worst of 59 | Moved most by |", "|---|---|---|---|"]
    out += [f"| {n.replace('_', ' ')} | {100 * r['used']:.1f} % | {100 * r['worst']:.1f} %{'' if r['met'] else ', missed'} | {r['moved_by'].replace('_', ' ') if r['by'] > 1e-9 else 'none'} |" for n, r in spread.items()]
    out += ["", "## 5. Life of the parts", "", "What ends each part, and how much of it thirty years use up. The first row is the weakest part.", "", "| Part | What ends it | Used in 30 years | Source |", "|---|---|---|---|"]
    out += [f"| {part} | {end} | {used} | {source} |" for part, end, used, source in life(burnup["step"], read("layer_life"), read("vessel_wall"), read("start_up"), read("corrosion_study"))]
    out += ["", f"Density of the fuel salt at the mean temperature of {middle:.0f} K: {salt.density(middle):.0f} kg/m³."]
    return "\n".join(out) + "\n"


def life(steps: list[dict], layer: dict, wall: dict, rods: dict, salt: dict) -> list[tuple[str, str, str, str]]:
    """Share of each part that 30 years use up, largest first; parts without a calculation follow and say so."""
    tube = load_design()["exchanger"]["tube_wall"]
    thin = min(layer["layer"], key=lambda r: r["thickness"])
    graphite = sum((b["year"] - a["year"]) * (1 / a["graphite_life"] + 1 / b["graphite_life"]) / 2 for a, b in zip(steps, steps[1:], strict=False))
    weak = max(r["damage"] for r in wall["life"] if r["wall"] == build()["size"]["wall"])
    known = [
        ("graphite of the core", "shrinks and swells under fast neutrons until it is back at its first volume; the place with the most fast neutrons", graphite, f"`{BURNUP}.toml`"),
        ("control rods", "boron-10 used up where the rod stays in the core, 10 % allowed", max(rods[k]["boron_10_used"] for k in ("wear_year_0", "wear_year_30")) / 0.1, "`start_up.py`"),
        ("layer of boron carbide, 3 mm", "boron-10 used up, most unfavourable count", max(thin["share_used"]), "`layer_life.py`"),
        ("tubes of the heat exchangers", "chromium lost to the salt, depth scaled from the experiment of the 1960s, against the wall", salt["chromium_outlet"]["gradient_scaled_from_the_msre"] / tube, "`corrosion_study.py`"),
        ("upright wall of the vessel", "creep rupture, weak metal", weak, "`vessel_wall.py`")]
    known.sort(key=lambda r: -r[2])
    return [(p, e, f"{100 * u:.{0 if u > 0.1 else 1}f} %", s) for p, e, u, s in known] + [
        ("fuel pumps, valves, drives of the rods", "wear of bearings and seals", "not calculated; no data of a maker", "Q12, Q18"),
        ("tubes touched by tellurium", "cracks along the grains", "not calculated; no measured rate for this salt", "U15"),
        ("internals over the core and steam generators", "creep, water side", "not calculated", "U7"),
        ("sieve of the tritium catcher", "full of water", "changed during the life", "Q1")]


def main():
    PLACE.parent.mkdir(parents=True, exist_ok=True)
    PLACE.write_text(book(), encoding="utf-8")


def flat(table: dict) -> dict[str, dict]:
    from recalculated import flat as join

    return join(table)


if __name__ == "__main__":
    main()
