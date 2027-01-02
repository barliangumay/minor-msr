"""MINOR-SMR in one vessel: core below, coil exchangers above it, all in a concrete silo.

Fuel rises through the core and one riser to the pumps, falls through the coils and returns
through the gap between reflector and vessel wall. A plate on a skirt holds the graphite down. The vessel hangs by its flange from the concrete. Everything
here is a hand calculation of the concept stage; heights are over the middle of the core, m.
"""

import math
import tomllib
from dataclasses import replace
from functools import lru_cache
from importlib.resources import files

from minor.data.fission import load_fission_products
from minor.data.reactor import check_source
from minor.data.salt import load_salt
from minor.design.circuit import GRAVITY, Pipe, _core_drop, fuel_flow, pipe_drop, streams
from minor.design.coil import Coil, coil_duty, tube_drop
from minor.design.cooler import NITROGEN, Cooler
from minor.design.drain import Thimbles, cool_down, drain_time
from minor.design.internals import (
    Annulus,
    hold_down,
    plate_thickness,
    rib_stress,
    shell_load,
    web_stress,
    widening,
)
from minor.design.plant import GRAPHITE_DENSITY, GRAPHITE_HEAT_CAPACITY
from minor.design.reference import HASTELLOY, load_circuit, load_design
from minor.design.smr import load_limits
from minor.thermal.friction import pipe as friction

STEEL = 8860.0  # kg/m^3, Hastelloy N, ORNL-4541 table S.1
STEFAN = 5.670e-8
FISSION = 3.2e-11  # J


def load_choices() -> dict[str, dict[str, float]]:
    text = (files("minor.data") / "minor_smr_integral.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    sources = data.pop("sources")
    for part, entries in data.items():
        for name, entry in entries.items():
            check_source(entry | {"unit": "1", "uncertainty": "not_reported"}, sources, f"{part}.{name}")
    return {part: {name: entry["value"] for name, entry in entries.items()} for part, entries in data.items()}


def load_operation() -> dict[str, float]:
    """The limits and temperatures of the project with those that this layout has of its own."""
    return load_limits() | load_choices()["operation"]


def allowance(limits: dict) -> float:
    """Area built over area needed clean, as in the circuit study."""
    return (1 + limits["area_allowance"]) / (1 - limits["fouling_share"]) / (1 - limits["plugged_share"])


def size_coil(choices: dict, limits: dict) -> tuple[Coil, dict]:
    hx, tube = choices["exchanger"], load_design()["exchanger"]
    fuel, coolant = streams(replace(load_circuit(), loops=int(hx["modules"])), limits)
    outer, wall = tube["tube_outer"], tube["tube_wall"]
    middle = fuel.salt.density((fuel.inlet + fuel.outlet) / 2)
    tubes = math.ceil(fuel.mass_flow / middle / hx["tube_speed"] / (math.pi / 4 * (outer - 2 * wall) ** 2))
    coil = Coil(tubes, outer, wall, 1.0, int(hx["columns"]), hx["first_coil"], hx["across_ratio"] * outer,
                hx["along_ratio"] * outer, HASTELLOY)
    coil = replace(coil, length=coil_duty(coil, fuel, coolant)["area"] * allowance(limits) / coil.area)
    return coil, coil_duty(coil, fuel, coolant)


def heights(choices: dict, coil: Coil, core: dict, limits: dict) -> dict[str, float]:
    """Radii and heights of the parts, from the core outwards and downwards."""
    vessel, guard, air, concrete, tank = (choices[k] for k in ("vessel", "guard", "air", "concrete", "tank"))
    radius = core["diameter"] / 200
    plenum = limits["plenum_salt_depth"]
    reflector = radius + limits["reflector_thickness"]
    end = reflector + plenum  # of the reflector, above and below
    # the core is given as it is when hot, so the wall lies where the metal is when hot
    inner = reflector + vessel["standoff"] + (widening(reflector, limits["inlet_temperature"]) if vessel["downcomer"] else 0.0)
    low = end + 0.55
    high = low + coil.height
    surface = high + choices["pump"]["submergence"]
    cover = surface + 0.75  # gas space over the bowls, then the flange
    return {"core": radius, "plenum": plenum, "reflector": reflector, "end": end, "inner": inner,
            "coil_low": low, "coil_high": high, "surface": surface, "cover": cover,
            "head": vessel["head_depth_share"] * inner}


def hot_wall(choices: dict, place: dict, salt, limits: dict, circuit_drop: float) -> dict[str, float]:
    """Pressure at the lowest point, and thickness of the upright wall, m, against that at its own foot: static head, gas and the drop from the lower plenum on."""
    vessel = choices["vessel"]
    each = salt.density(limits["inlet_temperature"]) * GRAVITY
    foot = vessel["gas_pressure"] + each * (place["surface"] + place["end"]) + circuit_drop
    strength = vessel["allowable_stress"] * vessel["weld_efficiency"]
    needed = foot * place["inner"] / (strength - 0.6 * foot) + vessel["corrosion"]
    return {"pressure": foot + each * place["head"], "foot": foot, "needed": needed, "wall": max(vessel["least_wall"], math.ceil(needed * 1e3) / 1e3)}


def _exponential_integral_2(x: float) -> float:
    """E2(x) for x > 1, by its continued fraction."""
    tail = 0.0
    for n in range(60, 0, -1):
        tail = n * (n + 1) / (x + 2 + 2 * n - tail)
    return math.exp(-x) / (x + 2 - tail)


# kind: particles per fission, 1/cm in graphite of the core and reflector, in steel, in concrete of
# 2.3 g/cm3, dose per fluence in Sv cm2. Photons of 3 and 6 MeV hold 12 and 2 MeV of a fission
# (assumed split); fast neutrons by removal. Coefficients: NIST XCOM and ICRP 74, rounded.
RAYS = {"gamma_3": (4.0, 0.068, 0.32, 0.0836, 1.5e-11), "gamma_6": (0.33, 0.047, 0.27, 0.0620, 2.5e-11),
        "neutron": (2.43, 0.065, 0.168, 0.089, 4.0e-10)}


def shield(power_density: float, own: float, graphite: float, steel: float, limit: float, heavy: float = 1.0) -> dict[str, float]:
    """Concrete (m) that brings each kind of radiation of a thick source below `limit` (Sv/h).

    A half space of source with `power_density` (W/cm3) behind slabs of graphite and steel (cm). `own`
    scales the attenuation in the source for its density; `heavy` is the density of the concrete over
    2300 kg/m3 and helps against photons only. Build-up of photons is 1 + mu x. Not counted: photons
    from captures in steel and concrete, streaming through pipes and gaps.
    """
    found = {}
    for kind, (yield_, carbon, metal, concrete, dose) in RAYS.items():
        source = power_density / FISSION * yield_
        concrete *= heavy if kind != "neutron" else 1.0
        def rate(x, source=source, carbon=carbon, metal=metal, concrete=concrete, dose=dose, kind=kind):
            paths = carbon * graphite + metal * steel + concrete * x * 100
            build = 1 + paths if kind != "neutron" else 1.0
            return source / 2 / (carbon * own) * _exponential_integral_2(max(paths, 1.0)) * build * dose * 3600
        low, high = 0.0, 8.0
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if rate(middle) > limit else (low, middle)
        found[kind] = high
    return found


class Natural:
    """Flow of fuel salt with every pump stopped and the coils cooled."""

    def __init__(self, choices, place, coil, core, limits):
        self.salt, self.limits, self.core, self.coil = load_salt("msre_fuel"), limits, core, coil
        self.modules = int(choices["exchanger"]["modules"])
        self.riser = Pipe(choices["ducts"]["riser"], place["surface"] - place["core"], 2)
        self.ring, self.heads = None, choices["internals"]["gap_heads"]
        self.back = Pipe(choices["ducts"]["return_pipe"], place["coil_low"] + place["core"] + 0.6, 3)
        if choices["vessel"]["downcomer"]:
            self.ring = Annulus(place["reflector"], place["inner"] - place["reflector"], 2 * place["end"])
            self.back = Pipe(choices["ducts"]["return_pipe"], choices["internals"]["stub"], 1)
        self.lift = (place["coil_low"] + place["coil_high"]) / 2

    def drops(self, flow: float, cold: float, hot: float) -> dict[str, float]:
        salt, limits, part = self.salt, self.limits, flow / fuel_flow(self.limits)
        middle = (cold + hot) / 2
        channel = 2 * self.core["pitch"] / 100 * math.sqrt(self.core["salt_fraction"] / math.pi)
        height = self.core["diameter"] / 100
        mass = flow / (math.pi / 4 * height**2 * self.core["salt_fraction"])
        return {
            "core": friction(mass * channel / salt.viscosity(middle)) * height / channel * mass**2 / 2 / salt.density(middle),
            "vessel": limits["vessel_head"] * GRAVITY * salt.density(cold) * part**2,
            "riser": pipe_drop(self.riser, salt, flow, hot, limits["bend_loss"]),
            "coils": tube_drop(self.coil, salt, flow / self.modules, middle),
            "return": pipe_drop(self.back, salt, flow / self.modules, cold, limits["bend_loss"]),
            "gap": self.ring.drop(salt, flow, cold, self.heads) if self.ring else 0.0,
        }

    def flow(self, heat: float, cold: float) -> tuple[float, float]:
        """(kg/s, K at the core outlet) for `heat` W with the salt leaving the coils at `cold`."""
        capacity = self.salt.heat_capacity(cold)
        low, high = 0.1, fuel_flow(self.limits)
        for _ in range(60):
            middle = math.sqrt(low * high)
            hot = cold + heat / middle / capacity
            drive = GRAVITY * self.lift * (self.salt.density(cold) - self.salt.density(min(hot, 1800.0)))
            low, high = (middle, high) if drive > sum(self.drops(middle, cold, min(hot, 1800.0)).values()) else (low, middle)
        return high, cold + heat / high / capacity


def build_cooler(choices: dict) -> Cooler:
    """All coolers of the closed circuit as one, with outside air on the other side of the plates."""
    air, part = choices["air"], choices["cooler"]
    stacks = int(air["stacks"])
    return Cooler(stacks * int(part["channels"]), part["gap"], part["width"], part["length"], air["inlet"],
                  air["stack"] - part["height"], part["loss"], stacks * math.pi / 4 * air["stack_inside"] ** 2)


class GasCooling:
    """Gas of the closed circuit rising by itself along the guard vessel, heated by the vessel through radiation."""

    def __init__(self, choices, place, wall, ground: float):
        air, guard = choices["air"], choices["guard"]
        self.air, self.fins, self.gas, self.cooler = air, guard["fins"], NITROGEN, build_cooler(choices)
        outer = place["inner"] + wall
        self.guard = outer + guard["gap"] + guard["wall"]
        # only the part beside the core and the lower head carries the heat
        self.height = 2 * place["end"]
        # lagging leaves only a share of the loss of the head and of the uppermost strip of the wall
        vessel = choices["vessel"]
        head, side = vessel["lagging_head"], self.height - (1 - vessel["lagging_wall"]) * vessel["lagging_below"]
        self.vessel_area = 2 * math.pi * outer * side + head * math.pi * outer**2
        self.area = 2 * math.pi * self.guard * side + head * math.pi * self.guard**2
        self.flow_area = math.pi * ((self.guard + air["gap"]) ** 2 - self.guard**2)
        self.draft = ground + choices["cooler"]["height"]  # from the middle of the core to that of the coolers
        self.exchange = 1 / (2 / air["emissivity"] - 1)

    def _gas_side(self, guard: float, start: dict | None = None) -> dict[str, float]:
        """W taken by the gas and its state with the guard vessel at `guard` K; `start` is a state near it."""
        gas, gap = self.gas, self.air["gap"]
        inlet, out = (start["inlet"], start["outlet"]) if start else (self.air["inlet"] + 5.0, self.air["inlet"] + 55.0)
        for _ in range(300):
            mean = (inlet + out) / 2
            drive = GRAVITY * self.draft * (gas.density(inlet) - gas.density(out))
            line = self.cooler.resistance(gas, mean)
            flow = 5.0 * self.flow_area
            for _ in range(20):
                reynolds = flow / self.flow_area * 2 * gap / gas.mu(mean)
                losses = self.air["loss"] + friction(reynolds) * 2 * self.draft / (2 * gap)
                square = losses / 2 / gas.density(mean) / self.flow_area**2
                flow = (-line + math.sqrt(line**2 + 4 * square * drive)) / 2 / square
            film = 0.023 * reynolds**0.8 * 0.7**0.4 * gas.k(mean) / (2 * gap)
            # the baffle gets heat by radiation and gives it to the same gas
            low, high = mean, guard
            for _ in range(40):
                baffle = (low + high) / 2
                low, high = (baffle, high) if self.exchange * STEFAN * (guard**4 - baffle**4) > film * (baffle - mean) else (low, baffle)
            heat = self.area * film * (self.fins * (guard - mean) + baffle - mean)
            new = min(inlet + heat / flow / gas.heat_capacity, guard)
            cooled = self.cooler.cool(new, flow)
            if abs(new - out) + abs(cooled["gas_outlet"] - inlet) < 2e-3:
                break
            out, inlet = (out + new) / 2, (inlet + cooled["gas_outlet"]) / 2
        return {"heat": heat, "flow": flow, "outlet": out, "inlet": inlet, "air_outlet": cooled["air_outlet"], "air_flow": cooled["air_flow"]}

    def remove(self, vessel: float) -> dict[str, float]:
        """W and the state of gas and outside air with the vessel wall at `vessel` K."""
        low, high, state = self.air["inlet"] + 20, vessel, None
        for _ in range(26):
            guard = (low + high) / 2
            given = self.exchange * STEFAN * self.vessel_area * (vessel**4 - guard**4)
            state = self._gas_side(guard, state)
            low, high = (guard, high) if given > state["heat"] else (low, guard)
        return state | {"guard": guard}


@lru_cache
def _decay_heat() -> dict:
    return load_fission_products()["decay_heat"]


def afterheat(time: float, power: float) -> float:
    """W, `time` s after a long run: the groups of the plant model."""
    groups = _decay_heat()
    return power * float((groups["fraction"] * [math.exp(-k * time) for k in groups["decay_constant"]]).sum())


def drain_tubes(choices: dict, draft: float) -> Thimbles:
    """The cooling tubes of the drain tank, with the coolers `draft` above its middle."""
    tank, air = choices["tank"], choices["air"]
    return Thimbles(int(tank["tubes"]), tank["tube_outer"], tank["tube_wall"], tank["inner_ratio"] * tank["tube_outer"], tank["depth"],
                    draft, air["inlet"], tank["loss"], air["emissivity"], HASTELLOY, build_cooler(choices),
                    (tank["damper_shut"], tank["damper_open"], tank["damper_leak"]))


def without_power(air: GasCooling, place: dict, masses: dict, limits: dict, days: float = 7.0, heat_of=None) -> dict:
    """Salt and graphite as one mass, cooled only by the gas outside through reflector and vessel wall.

    Nothing leaves through the coils and the salt stays in the core. The fission power is zero.
    `heat_of(t)`: decay heat in W, that of the plant model if not given.
    """
    salt = load_salt("msre_fuel")
    capacity = masses["graphite"] * GRAPHITE_HEAT_CAPACITY + masses["salt"] * salt.heat_capacity(900.0)
    conduct = 2 * math.pi * limits["graphite_conductivity"] * 2 * place["end"] / math.log(place["reflector"] / place["core"])
    grid = [500.0 + 25 * i for i in range(33)]
    table = [air.remove(t)["heat"] for t in grid]  # by temperature of the wall

    def taken(wall):
        i = min(max(int((wall - 500) / 25), 0), len(grid) - 2)
        return table[i] + (table[i + 1] - table[i]) * (wall - grid[i]) / 25

    mean = (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2
    t, trace, peak, wall_peak = 0.0, [], (mean, 0.0), 0.0
    step = 120.0
    while t <= days * 86400:
        low, high = 500.0, mean
        for _ in range(40):
            wall = (low + high) / 2
            low, high = (wall, high) if conduct * (mean - wall) > taken(wall) else (low, wall)
        heat, lost = heat_of(t) if heat_of else afterheat(t, limits["thermal_power"]), taken(wall)
        if round(t) % 21600 == 0:
            trace.append((t / 86400, mean, wall, heat, lost))
        peak = max(peak, (mean, t))
        wall_peak = max(wall_peak, wall)
        mean += step * (heat - lost) / capacity
        t += step
    return {"peak": peak[0], "peak_time": peak[1], "wall_peak": wall_peak, "trace": trace, "end": mean}


def held_down(choices: dict, place: dict, graphite: float, rho: float, drag: float) -> dict[str, float]:
    """What holds `graphite` kg down in salt of `rho`: forces in N, sizes in m, stresses in Pa, steel in kg."""
    part, allowed = choices["internals"], choices["vessel"]["allowable_stress"]
    area, length = math.pi * place["inner"] ** 2, place["cover"] - place["end"]
    forces = hold_down(graphite, GRAPHITE_DENSITY, rho, place["surface"] - place["end"], area, drag)
    # panels of the plate: from the axis to the rib between two webs, and from the rib to the skirt
    webs, circle, pressure = int(choices["exchanger"]["modules"]), part["rib_circle"], forces["together"] / area
    corner = math.sin(math.pi / webs)
    span = max(circle * corner / (1 + corner), (part["skirt_radius"] - circle) / 2)
    chord = 2 * circle * corner
    shell = shell_load(forces["together"], part["skirt_radius"], part["skirt_wall"], length, part["modulus"])
    return forces | {"plate_needed": plate_thickness(pressure, span, allowed), "span": span,
                     "plate_unsupported": plate_thickness(pressure, place["inner"], allowed),
                     "web_stress": web_stress(forces["together"], part["skirt_radius"], webs, part["web_height"], part["web_wall"]),
                     "rib_stress": rib_stress(pressure, 2 * span, chord, part["plate"] + part["rib_height"], part["rib_width"]),
                     "skirt_stress": shell["stress"], "skirt_buckling": shell["buckling"],
                     "steel": STEEL * (area * part["plate"] + 2 * math.pi * part["skirt_radius"] * part["skirt_wall"] * length
                                       + webs * (part["skirt_radius"] - 0.3) * part["web_height"] * part["web_wall"]
                                       + webs * chord * part["rib_height"] * part["rib_width"])}


def salt_volumes(choices: dict, coil: Coil, place: dict, natural: "Natural", limits: dict) -> dict[str, float]:
    """Fuel salt outside core and plenums, m^3."""
    modules, whole = int(choices["exchanger"]["modules"]), fuel_flow(limits)
    part = choices["internals"]
    return {
        "tubes": modules * coil.tube_volume,
        "heads": limits["exchanger_head_share"] * modules * coil.tube_volume,
        "pump_bowls": limits["pump_bowl_time"] * whole / natural.salt.density(limits["outlet_temperature"]),
        "riser": natural.riser.area * (place["surface"] - place["core"] - place["plenum"]),
        "returns": modules * natural.back.area * natural.back.length,
        "standoff": math.pi * (place["inner"] ** 2 - place["reflector"] ** 2) * 2 * place["end"],
        "groove": math.pi * (place["reflector"] ** 2 - (place["reflector"] - part["groove_depth"]) ** 2) * part["groove_height"],
    }


@lru_cache
def build() -> dict:
    """The module with the choices of the data file. The week without power comes from the model in cells, `week_alone`, and not from the quick one."""
    built = work_out(load_choices())
    week = load_week()["plain"]
    return built | {"loss": built["loss"] | week, "checks": built["checks"] | week_checks(week, built["checks"])}


def load_week() -> dict[str, dict[str, float]]:
    """Results of `week_alone` for the design as built: `plain`, and `fault` with several things lost at once. Peaks in K, time in s."""
    return tomllib.loads((files("minor.data") / "minor_smr_week.toml").read_text(encoding="utf-8"))


def week_checks(week: dict[str, float], checks: dict) -> dict[str, tuple[float, float]]:
    """The two checks of the week without power with the peaks of `week` and the limits that `checks` has."""
    return {f"{part}_without_power": (week[key], checks[f"{part}_without_power"][1]) for part, key in (("graphite", "peak"), ("wall", "wall_peak"))}


def work_out(choices: dict) -> dict:
    """The whole module: sizes for the drawing, results and the checks {name: (value, limit)}."""
    limits, design = load_limits() | choices["operation"], load_design()
    core, salt = design["core"], load_salt("msre_fuel")
    coil, duty = size_coil(choices, limits)
    place = heights(choices, coil, core, limits)
    natural = Natural(choices, place, coil, core, limits)
    modules, pumps = int(choices["exchanger"]["modules"]), int(choices["pump"]["count"])
    cold, hot = limits["inlet_temperature"], limits["outlet_temperature"]
    whole = fuel_flow(limits)
    drops = natural.drops(whole, cold, hot) | {"core": _core_drop(core, limits), "coils": duty["tube_drop"]}
    if choices["internals"]["mouth_loss"]:
        drops["mouths"] = choices["internals"]["mouth_loss"]
    total = sum(drops.values())
    rho, rho_cold = salt.density(hot), salt.density(cold)
    volumes = salt_volumes(choices, coil, place, natural, limits)
    outside = sum(volumes.values())
    core_salt = core["salt_fraction"] * math.pi * place["core"] ** 2 * 2 * place["core"]
    plenums = 2 * 0.5 * place["plenum"] * math.pi * place["core"] ** 2  # half of each is salt
    vessel = hot_wall(choices, place, salt, limits, drops["core"] + drops["vessel"] + drops["riser"])
    wall = vessel["wall"]
    head_wall = max(wall, choices["vessel"]["head_wall"])

    # masses that hang on the flange
    ring = lambda a, b, h: math.pi * (b**2 - a**2) * h  # noqa: E731
    r, end, outer = place["core"], place["end"], place["inner"] + wall
    core_graphite = (1 - core["salt_fraction"]) * math.pi * r**2 * 2 * r
    reflector = math.pi * place["reflector"] ** 2 * 2 * end - math.pi * r**2 * 2 * (r + place["plenum"])
    shell_steel = ring(place["inner"], outer, place["cover"] + end) + 1.3 * math.pi * outer**2 * head_wall + math.pi * (outer + 0.3) ** 2 * 0.25
    tube_steel = modules * math.pi / 4 * (coil.outer**2 - coil.inner**2) * coil.length * coil.tubes
    masses = {"graphite": GRAPHITE_DENSITY * (core_graphite + reflector),
              "salt": salt.density((cold + hot) / 2) * (core_salt + plenums + outside),
              "steel": STEEL * (shell_steel + 2.0 * tube_steel) + pumps * 5000.0}
    held = None
    if choices["vessel"]["downcomer"]:
        # graphite fills the lower head too, so no salt is there; it is left out of the heat that the core can take up
        masses["head_graphite"] = GRAPHITE_DENSITY * 2 / 3 * math.pi * place["inner"] ** 2 * place["head"]
        held = held_down(choices, place, masses["graphite"] + masses["head_graphite"], salt.density(cold), drops["core"] + drops["riser"])
        masses["steel"] += held["steel"]
    weight = sum(masses.values()) * GRAVITY
    bore = 2 * place["inner"]
    stresses = {"weight": weight / (math.pi * (bore + wall) * wall),
                "pressure_axial": vessel["foot"] * bore / 4 / wall}

    # shield: half of the core density at its edge; the upper deck sees the salt over the core
    density = limits["thermal_power"] / (math.pi * r**2 * 2 * r) / 1e6 / 2  # W/cm^3
    steel = 100 * (wall + choices["guard"]["wall"])
    limit, heavy = choices["concrete"]["dose_limit"], choices["concrete"]["density"] / 2300
    side = shield(density, 1.05, 100 * limits["reflector_thickness"], steel, limit, heavy)
    top = shield(density, 1.05, 100 * limits["reflector_thickness"], 25.0, limit, heavy)
    # fission products in the salt of coils and pumps, 6 % of the power, spread over the space there
    above = {k: v for k, v in shield(
        0.06 * limits["thermal_power"] * outside / (outside + core_salt + plenums)
        / (math.pi * place["inner"] ** 2 * (place["cover"] - end)) / 1e6, 0.3, 0.0, 25.0, limit, heavy).items() if k == "gamma_3"}

    ground = place["cover"] + choices["concrete"]["pipe_space"] + choices["concrete"]["deck"]
    air = GasCooling(choices, place, wall, ground)
    cooling = air.remove(cold)
    cooling["flux"] = cooling["heat"] / air.vessel_area  # W/m^2 out of the bare wall
    loss = without_power(air, place, masses, limits)
    circulation = []
    for minutes in (10, 60, 1440):
        heat = afterheat(60 * minutes, limits["thermal_power"])
        flow, outlet = natural.flow(heat, cold)
        circulation.append({"minutes": minutes, "heat": heat, "share": flow / whole, "outlet": outlet})

    guard = air.guard
    pit = guard + choices["air"]["gap"] + choices["air"]["downcomer"]
    concrete, tank = choices["concrete"], choices["tank"]
    fuel_volume = core_salt + plenums + outside
    bottom = -(end + place["head"] + head_wall)
    tank_top = bottom - tank["under_vessel"]
    floor = tank_top - tank["depth"] / (1 - tank["spare"]) - 0.40
    tubes = drain_tubes(choices, ground + choices["cooler"]["height"] - (tank_top - tank["depth"] / 2))
    tank_radius = math.sqrt((fuel_volume + tubes.volume) / tank["depth"] / math.pi)
    drained = cool_down(tubes, salt, masses["salt"], hot, lambda t: afterheat(t, limits["thermal_power"]), tank["start"])
    drained["filled"] = drain_time(fuel_volume, place["surface"] - bottom + tank["under_vessel"],
                                   tank["under_vessel"], tank["line"], tank["under_vessel"] + 1.0, tank["line_loss"], salt, cold)
    drained["cooling"] = tubes.remove(salt, 1000.0)
    drained["area"] = tubes.area
    size = place | {
        "wall": wall, "head_wall": head_wall, "flange_height": choices["vessel"]["flange_height"], "lagging_below": choices["vessel"]["lagging_below"], "outer": outer, "guard": guard, "guard_wall": choices["guard"]["wall"], "pit": pit,
        "air_gap": choices["air"]["gap"], "silo": pit + concrete["wall"], "deck": concrete["deck"], "ground": ground,
        "pipe_space": concrete["pipe_space"], "stack": choices["air"]["stack"], "stacks": int(choices["air"]["stacks"]),
        "stack_inside": choices["air"]["stack_inside"],
        "cooler_height": choices["cooler"]["height"], "cooler_length": choices["cooler"]["length"], "cooler_width": choices["cooler"]["width"],
        "cooler_depth": 2 * choices["cooler"]["channels"] * (choices["cooler"]["gap"] + choices["cooler"]["plate"]),
        "hall": choices["containment"]["radius"], "hall_wall": choices["containment"]["wall"], "hall_height": choices["containment"]["height"],
        "hall_dome": choices["containment"]["dome"],
        "shaft_depth": choices["air"]["shaft_depth"],
        "shaft_width": choices["air"]["shaft_width"], "fins": choices["guard"]["fins"], "bottom": bottom, "tank_top": tank_top, "tank_depth": tank["depth"],
        "tank_outer": tank_radius, "tank_bottom": tank_top - tank["depth"] / (1 - tank["spare"]),
        "tank_tubes": tubes.count, "tank_tube": tubes.outer, "tank_tube_inner": tubes.inner, "drain_lines": int(tank["lines"]),
        "drain_line": tank["line"], "tank_pit": tank_radius + 0.45, "floor": floor, "base": floor - concrete["mat"],
        "modules": modules, "module": coil.shell, "module_circle": 1.75, "columns": coil.columns, "coil_first": coil.first,
        "coil_across": coil.across, "coil_along": coil.along, "tube": coil.outer, "tube_length": coil.length, "tubes": coil.tubes,
        "pumps": pumps, "riser": choices["ducts"]["riser"], "return_pipe": choices["ducts"]["return_pipe"],
        "salt_fraction": core["salt_fraction"], "pitch": core["pitch"] / 100, "downcomer": int(choices["vessel"]["downcomer"]),
        "layer": choices["internals"]["layer"], "groove_depth": choices["internals"]["groove_depth"], "groove_height": choices["internals"]["groove_height"],
        "plate": choices["internals"]["plate"],
        "skirt": choices["internals"]["skirt_radius"], "skirt_wall": choices["internals"]["skirt_wall"],
        "web_height": choices["internals"]["web_height"], "web_wall": choices["internals"]["web_wall"], "rib_circle": choices["internals"]["rib_circle"],
        "rib_height": choices["internals"]["rib_height"], "rib_width": choices["internals"]["rib_width"],
    }
    checks = {
        "tube_drop": (duty["tube_drop"], limits["tube_drop_limit"]),
        "coolant_drop": (duty["shell_drop"] * limits["coolant_drop_factor"], limits["coolant_drop_limit"]),
        "pump_head": (total / rho / GRAVITY, limits["pump_head_limit"]),
        "riser_speed": (whole / rho / natural.riser.area, limits["pipe_speed_limit"]),
        "return_speed": (whole / modules / rho / natural.back.area, limits["pipe_speed_limit"]),
        "wall_needed": (vessel["needed"], wall),
        "wall_stress": (stresses["weight"] + stresses["pressure_axial"], choices["vessel"]["allowable_stress"]),
        "graphite_without_power": (loss["peak"], limits["graphite_temperature_limit"]),
        "wall_without_power": (loss["wall_peak"], choices["vessel"]["rare_hot"]),
        # the cold gas of normal operation runs along the concrete
        "concrete_warm": (cooling["inlet"], concrete["temperature_limit"]),
        "concrete_wall": (max(side.values()), concrete["wall"]),
        "concrete_deck": (max(*top.values(), *above.values()), concrete["deck"]),
        "tank_fits": (tank_radius + 0.45, pit),
        "tank_temperature": (drained["peak"], tank["temperature_limit"]),
        # the passages of the air are at least as wide as the gap that its losses are counted on
        "air_passage": (max(air.flow_area, tubes.flow_area), choices["air"]["stacks"] * min(
            math.pi / 4 * choices["air"]["stack_inside"] ** 2, choices["air"]["shaft_depth"] * choices["air"]["shaft_width"])),
        "drain_time": (drained["filled"], tank["start"]),
    }
    if held:
        checks |= {"gap_speed": (whole / rho_cold / natural.ring.area, limits["salt_velocity_limit"]),
                   "plate_needed": (held["plate_needed"], choices["internals"]["plate"]),
                   "support_stress": (max(held["skirt_stress"], held["web_stress"], held["rib_stress"]), min(choices["vessel"]["allowable_stress"], held["skirt_buckling"] / 2))}
    return {"held": held, "cooler_area": air.cooler.area, "size": size, "coil": coil, "duty": duty, "drops": drops, "volumes": volumes, "outside": outside,
            "fuel_volume": fuel_volume, "pressure": vessel["pressure"], "foot_pressure": vessel["foot"], "wall_needed": vessel["needed"], "masses": masses,
            "stresses": stresses, "side": side, "top": top, "above": above, "air": cooling, "loss": loss, "drained": drained,
            "circulation": circulation, "checks": checks, "pump_head": total / rho / GRAVITY, "flow": whole,
            "pump_power": whole / rho * total / limits["pump_efficiency"] / pumps}
