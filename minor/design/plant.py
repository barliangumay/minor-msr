"""MINOR-SMR as a plant in 1D: fuel loops, coolant loops and kinetics from the design file.

Sizes and pressure drops are those of `circuit`; nothing is sized here. The layout (heights) and
the coolant loop outside the exchanger are assumptions of the design file.
"""

import math
from dataclasses import replace

import numpy as np

from minor.components.network import Network, Pipe
from minor.components.pump import load_pump
from minor.coupling.plant import Plant, first_guess
from minor.data.loop import Loss
from minor.data.salt import load_salt
from minor.design.circuit import balance, pipe_drop, streams
from minor.design.exchanger import TUBE_ENDS, required_area
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits
from minor.neutronics.point_kinetics_plant import PlantKinetics
from minor.species.decay_heat import DecayHeat
from minor.thermal.plant_1d import Core, Joint, PlantLoops, Sink

GRAPHITE_DENSITY, GRAPHITE_HEAT_CAPACITY = 1860.0, 1758.46  # kg/m^3, J/(kg K): MSRE, TM-728
LETTERS = "abcdefgh"


def fouling_at_design(circuit, limits) -> float:
    """Resistance (m^2 K/W, outer area) with which the built exchanger just does its duty."""
    fuel, coolant = streams(circuit, limits)
    hx = circuit.exchanger

    def spare(resistance):
        return hx.area - required_area(hx, fuel, coolant, resistance)["area"]

    # halved until the two ends meet: the browser runs this with NumPy only
    low, high = 0.0, 1e-2
    if not spare(low) > 0 > spare(high):
        raise ValueError("no fouling from 0 to 0.01 m^2 K/W leaves the exchanger just at its duty")
    while low < (middle := (low + high) / 2) < high:
        low, high = (middle, high) if spare(middle) > 0 else (low, middle)
    return middle


def _constant(name):
    return Loss(name, 1.0, "constant", "circuit")


def _wall(name, reynolds):
    return Loss(name, 1.0, "pipe", "circuit", reynolds=reynolds)


def _core(design, limits, network_pipe: str) -> tuple[Core, float]:
    """The core of the plant and the Reynolds number of its mean channel."""
    core, salt = design["core"], load_salt("msre_fuel")
    size, fraction = core["diameter"] / 100, core["salt_fraction"]
    middle = (limits["inlet_temperature"] + limits["outlet_temperature"]) / 2
    channel = 2 * core["pitch"] / 100 * math.sqrt(fraction / math.pi)
    volume = math.pi / 4 * size**3
    flow = limits["thermal_power"] / salt.heat_capacity(middle) / (
        limits["outlet_temperature"] - limits["inlet_temperature"])
    reynolds = flow / (math.pi / 4 * size**2 * fraction) * channel / salt.viscosity(middle)
    # film of laminar flow, and the mean of the graphite above its wall for heat made evenly
    a, b = channel / 2, core["pitch"] / 100 / math.sqrt(math.pi)
    r = np.linspace(a, b, 2001)
    rise = 2 * b**2 * np.log(r / a) - r**2 + a**2
    mean = np.trapezoid(rise * r, r) / np.trapezoid(r, r) / (4 * limits["graphite_conductivity"])
    per_flux = mean / ((b**2 - a**2) / (2 * a))
    film = channel / (4.36 * salt.conductivity(middle))
    surface = 4 * fraction * volume / channel
    graphite = (1 - fraction) * volume * GRAPHITE_DENSITY * GRAPHITE_HEAT_CAPACITY
    return Core(network_pipe, limits["graphite_heat_fraction"], surface / (film + per_flux), graphite,
                {network_pipe: 1.0}, design["layout"]["flux_extrapolation"]), reynolds


def smr_thermal(fouling: float | None = None, lift: float | None = None, refine: float = 1.0,
                coast_time: float | None = None, check_valves: bool = False,
                circuit=None, **options) -> PlantLoops:
    """`fouling` None: as much as lets the exchanger do its duty at the design temperatures; 0:
    clean. `lift` is the height of the middle of the exchangers above that of the core, m.
    `refine` multiplies the number of cells."""
    design, limits = load_design(), load_limits()
    circuit = circuit or load_circuit()
    layout, loop = design["layout"], design["coolant_loop"]
    found = balance(circuit, design["core"], limits)
    drops, volumes, hx = found["drops"], found["salt_volume"], circuit.exchanger
    fuel, coolant = streams(circuit, limits)
    hot, cold = fuel.inlet, fuel.outlet
    lift = layout["exchanger_lift"] if lift is None else lift
    if fouling is None:
        fouling = fouling_at_design(circuit, limits)
    pump = load_pump("msre_fuel", friction=design["pump"]["coast_friction"],
                     coast_time=design["pump"]["coast_time"] if coast_time is None else coast_time)[0]
    # the curve is a fit: scaled to pass through the design point exactly
    pump = replace(pump, shape=tuple(c / pump.head(1.0, 1.0) for c in pump.shape))

    def cells(n):
        return max(round(n * refine), 2)

    core, reynolds = _core(design, limits, "core")
    height = design["core"]["diameter"] / 100
    core_salt = design["core"]["salt_fraction"] * math.pi / 4 * height**3
    plenum = limits["plenum_salt_depth"] * math.pi / 4 * height**2 / 2
    whole, half = fuel.mass_flow * circuit.loops, circuit.pipe.length / 2
    up = lift + hx.length / 2 - height / 2
    down = -(lift - hx.length / 2 + height / 2)
    pipes = [
        Pipe("core", "bottom", "top", height, core_salt, whole, rise=height, cells=cells(20),
             losses=((drops["core"], _wall("channels", reynolds)),)),
        Pipe("upper_plenum", "top", "outlet", 0.2, plenum, whole, cells=2),
        Pipe("lower_plenum", "inlet", "bottom", 0.2, plenum, whole, cells=2,
             losses=((drops["vessel"], _constant("vessel")),)),
    ]
    coolant_pipes, joints, sinks = [], [], []
    one = {name: volume / circuit.loops for name, volume in volumes.items()}
    speed_mass = fuel.mass_flow / (hx.tubes * math.pi / 4 * hx.inner**2)
    middle = (hot + cold) / 2
    ends = TUBE_ENDS * speed_mass**2 / 2 / fuel.salt.density(middle)

    def pipe_losses(salt, flow, temperature, pipe, share):
        bare = pipe_drop(pipe, salt, flow, temperature, 0.0) * share
        full = pipe_drop(pipe, salt, flow, temperature, limits["bend_loss"]) * share
        re = flow / pipe.area * pipe.diameter / salt.viscosity(temperature)
        return ((bare, _wall("pipe", re)), (full - bare, _constant("bends")))

    second = coolant.salt
    t_hot, t_cold = coolant.outlet, coolant.inlet
    line = replace(circuit.pipe, diameter=loop["pipe_diameter"], length=loop["pipe_length"])
    shell = hx.length * math.pi / 4 * hx.shell**2 - hx.tubes * math.pi / 4 * hx.outer**2 * hx.length
    lines = [pipe_losses(second, coolant.mass_flow, t, line, 0.5) for t in (t_hot, t_cold)]
    pressure = found["coolant_drop"] + loop["steam_generator_drop"] + sum(d for x in lines for d, _ in x)
    capacity = coolant.mass_flow * second.heat_capacity((t_hot + t_cold) / 2)
    boundary = loop["boundary_temperature"]
    for n in LETTERS[: circuit.loops]:
        flow = fuel.mass_flow
        pipes += [
            Pipe(f"hot_{n}", "outlet", f"suction_{n}", half, one["pipes"] / 2 + one["exchanger_heads"] / 2,
                 flow, rise=up, cells=cells(8), check_valve=check_valves,
                 losses=pipe_losses(fuel.salt, flow, hot, circuit.pipe, 0.5)),
            Pipe(f"pump_{n}", f"suction_{n}", f"head_{n}", 0.5, one["pump_bowls"], flow, cells=cells(3),
                 pump=(sum(drops.values()), pump)),
            Pipe(f"tubes_{n}", f"head_{n}", f"foot_{n}", hx.length, hx.tube_volume, flow,
                 rise=-hx.length, cells=cells(20),
                 losses=((ends, _constant("ends")),
                         (drops["exchanger"] - ends,
                          _wall("tubes", speed_mass * hx.inner / fuel.salt.viscosity(middle))))),
            Pipe(f"cold_{n}", f"foot_{n}", "inlet", half, one["pipes"] / 2 + one["exchanger_heads"] / 2,
                 flow, rise=down, cells=cells(8),
                 losses=pipe_losses(fuel.salt, flow, cold, circuit.pipe, 0.5)),
        ]
        rise = loop["steam_generator_lift"]
        flow = coolant.mass_flow
        coolant_pipes += [
            Pipe(f"shell_{n}", f"in_{n}", f"out_{n}", hx.length, shell, flow, rise=hx.length,
                 cells=cells(20), losses=((found["coolant_drop"], _constant("shell")),)),
            Pipe(f"coolant_hot_{n}", f"out_{n}", f"steam_{n}", line.length / 2,
                 line.area * line.length / 2, flow, rise=rise, cells=cells(8), losses=lines[0]),
            Pipe(f"steam_generator_{n}", f"steam_{n}", f"back_{n}", hx.length, loop["steam_generator_volume"],
                 flow, rise=-hx.length, cells=cells(20),
                 losses=((loop["steam_generator_drop"], _constant("steam generator")),)),
            Pipe(f"coolant_cold_{n}", f"back_{n}", f"in_{n}", line.length / 2,
                 line.area * line.length / 2, flow, rise=-rise, cells=cells(8), losses=lines[1],
                 pump=(pressure, pump)),
        ]
        joints.append(Joint(f"tubes_{n}", f"shell_{n}", hx, fouling))
        sinks.append(Sink(f"steam_generator_{n}",
                          capacity * math.log((t_hot - boundary) / (t_cold - boundary)), boundary))
    return PlantLoops(Network(pipes, fuel.salt, middle), core, Network(coolant_pipes, second, (t_hot + t_cold) / 2),
                      joints, coolant_sinks=sinks, guess=middle, **options)


def smr_kinetics(thermal: PlantLoops, power: float | None = None, **changes) -> PlantKinetics:
    """`changes` replace values of the [kinetics] part of the design file."""
    data = load_design()["kinetics"] | changes
    return PlantKinetics(
        thermal.fuel, thermal.core, load_limits()["thermal_power"] if power is None else power,
        data["delayed_fractions"], data["decay_constants"], data["generation_time"],
        data["salt_coefficient"], data["graphite_coefficient"])


def smr_plant(thermal: PlantLoops | None = None, kinetics: dict | None = None, **disturbances) -> Plant:
    """MINOR-SMR in steady state at full power, ready to be disturbed."""
    thermal = thermal or smr_thermal()
    power = load_limits()["thermal_power"]
    modules = {"neutronics": smr_kinetics(thermal, **(kinetics or {})),
               "decay_heat": DecayHeat(mesh=thermal.core_mesh), "thermal": thermal}
    return Plant(modules, first_guess(thermal, power), **disturbances)
