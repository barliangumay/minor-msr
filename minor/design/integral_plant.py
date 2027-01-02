"""MINOR-SMR in one vessel as a plant in 1D: the salt of layout A, one coolant loop and kinetics.

Sizes and pressure drops are those of `integral`; nothing is sized here. The three pumps stand side
by side between the riser and a ring that feeds all modules. The modules are alike and share
that ring, so they are one pipe; so is the coolant, whose side outside the vessel is still that of
the design file (`coolant_loop`), taken once for each loop of that file. Pipes from the modules and the gap
at the vessel wall are one way back to the lower plenum; half of the salt in the headers is counted with each
end of the tubes. The laws in the coils are those of straight tubes, except for the drop at full flow.
"""

import math
from dataclasses import dataclass, replace

from minor.components.network import Network, Pipe
from minor.components.pump import load_pump
from minor.coupling.plant import Plant, first_guess
from minor.design.circuit import Pipe as Duct
from minor.design.circuit import _core_drop, pipe_drop, streams
from minor.design.exchanger import TUBE_ENDS
from minor.design.integral import (
    Natural,
    heights,
    load_choices,
    load_operation,
    salt_volumes,
    size_coil,
)
from minor.design.plant import _constant, _core, _wall, smr_kinetics
from minor.design.reference import load_circuit, load_design
from minor.design.smr import load_limits
from minor.species.decay_heat import DecayHeat
from minor.thermal.plant_1d import Joint, PlantLoops, Sink

PUMPS = "abc"


@dataclass(frozen=True)
class Bundle:
    """All coils together, with the names that the plant model reads from an exchanger."""

    tubes: int
    outer: float
    inner: float
    length: float
    pitch: float
    cross_area: float
    wall_conductivity: float
    correction: float = 1.0

    @property
    def area(self) -> float:
        return math.pi * self.outer * self.length * self.tubes


def _divided(pipes: list[Pipe], name: str, share: float) -> list[Pipe]:
    """`name` as two pipes side by side with the same losses, the second with `share` of the flow and the ending `_b`."""
    out = []
    for pipe in pipes:
        parts = ((pipe.name, 1 - share), (f"{name}_b", share)) if pipe.name == name else ((pipe.name, 1.0),)
        out += [replace(pipe, name=n, volume=pipe.volume * part, design_flow=pipe.design_flow * part) for n, part in parts]
    return out


def block(network: Network, name: str, factor: float = 1e6):
    """From now on `name` loses `factor` times the pressure at the same flow."""
    network.loss_drop[network.loss_pipe == [p.name for p in network.pipes].index(name)] *= factor


def integral_thermal(coast_time: float | None = None, check_valves: bool | None = None,
                     refine: float = 1.0, apart: int = 0, **options) -> PlantLoops:
    """`apart`: modules shown as pipes of their own (`tubes_b`, `shell_b`), so that they can be blocked. `check_valves`: one behind each fuel pump, as in the data file if not given. `refine` multiplies the number of cells."""
    choices, limits, design = load_choices(), load_operation(), load_design()
    if check_valves is None:
        check_valves = bool(choices["pump"]["check_valves"])
    core, loop = design["core"], design["coolant_loop"]
    circuit = load_circuit()
    coil, duty = size_coil(choices, limits)
    modules, pumps = int(choices["exchanger"]["modules"]), int(choices["pump"]["count"])
    place = heights(choices, coil, core, limits)
    natural = Natural(choices, place, coil, core, limits)
    fuel, coolant = streams(replace(circuit, loops=1), limits)
    hot, cold, whole = fuel.inlet, fuel.outlet, fuel.mass_flow
    middle = (hot + cold) / 2
    drops = natural.drops(whole, cold, hot) | {"core": _core_drop(core, limits), "coils": duty["tube_drop"], "mouths": choices["internals"]["mouth_loss"]}
    volumes = salt_volumes(choices, coil, place, natural, limits)

    def cells(n):
        return max(round(n * refine), 2)

    def along(duct: Duct, flow: float, temperature: float):
        """Losses of a straight duct and its bends, by the laws they follow."""
        bare, full = (pipe_drop(duct, fuel.salt, flow, temperature, k) for k in (0.0, limits["bend_loss"]))
        reynolds = flow / duct.area * duct.diameter / fuel.salt.viscosity(temperature)
        return ((bare, _wall("duct", reynolds)), (full - bare, _constant("bends")))

    pump = load_pump("msre_fuel", friction=design["pump"]["coast_friction"],
                     coast_time=design["pump"]["coast_time"] if coast_time is None else coast_time)[0]
    pump = replace(pump, shape=tuple(c / pump.head(1.0, 1.0) for c in pump.shape))
    radius, height = place["core"], 2 * place["core"]
    graphite_core, reynolds = _core(design, limits, "core")
    plenum = 0.5 * place["plenum"] * math.pi * radius**2
    inside = whole / modules / (coil.tubes * math.pi / 4 * coil.inner**2)
    ends = TUBE_ENDS * inside**2 / 2 / fuel.salt.density(middle)
    tall = place["coil_high"] - place["coil_low"]
    gap = ()
    if natural.ring:
        ring, viscosity = natural.ring, fuel.salt.viscosity(cold)
        turns = ring.drop(fuel.salt, whole, cold, natural.heads) - ring.drop(fuel.salt, whole, cold, 0.0)
        gap = ((ring.drop(fuel.salt, whole, cold, 0.0), _wall("gap", whole / ring.area * 2 * ring.gap / viscosity)), (turns, _constant("turns")))
    pipes = [
        Pipe("core", "bottom", "top", height, core["salt_fraction"] * math.pi * radius**2 * height, whole,
             rise=height, cells=cells(20), losses=((drops["core"], _wall("channels", reynolds)),)),
        Pipe("upper_plenum", "top", "outlet", 0.2, plenum, whole, cells=2),
        Pipe("riser", "outlet", "well", natural.riser.length, volumes["riser"], whole,
             rise=place["surface"] - radius, cells=cells(6), losses=along(natural.riser, whole, hot)),
        *(Pipe(f"pump_{n}", "well", "ring", 0.5, volumes["pump_bowls"] / pumps, whole / pumps,
               rise=place["coil_high"] - place["surface"], cells=cells(3), check_valve=check_valves,
               pump=(sum(drops.values()), pump), losses=((1e-3 * sum(drops.values()), _constant("pump")),))
          for n in PUMPS[:pumps]),
        Pipe("header", "ring", "head", 1.0, volumes["heads"] / 2, whole, cells=2),
        Pipe("tubes", "head", "foot", coil.length, volumes["tubes"], whole, rise=-tall, cells=cells(20),
             losses=((ends, _constant("ends")), (drops["coils"] - ends,
                     _wall("tubes", inside * coil.inner / fuel.salt.viscosity(middle))))),
        Pipe("returns", "foot", "inlet", natural.back.length + (natural.ring.height if natural.ring else 0.0),
             volumes["returns"] + volumes["heads"] / 2 + volumes["standoff"] + volumes["groove"], whole,
             rise=-(place["coil_low"] + radius), cells=cells(8),
             losses=along(natural.back, whole / modules, cold) + gap + ((drops["mouths"], _constant("mouths")),)),
        Pipe("lower_plenum", "inlet", "bottom", 0.2, plenum, whole, cells=2,
             losses=((drops["vessel"], _constant("vessel")),)),
    ]

    second, lines = coolant.salt, circuit.loops
    t_hot, t_cold, flow = coolant.outlet, coolant.inlet, coolant.mass_flow
    line = replace(circuit.pipe, diameter=loop["pipe_diameter"], length=loop["pipe_length"])

    def half(temperature):
        bare, full = (pipe_drop(line, second, flow / lines, temperature, k) / 2 for k in (0.0, limits["bend_loss"]))
        reynolds = flow / lines / line.area * line.diameter / second.viscosity(temperature)
        return ((bare, _wall("pipe", reynolds)), (full - bare, _constant("bends")))

    between = math.pi / 4 * (coil.shell**2 - (coil.first - coil.across) ** 2) * tall
    shell = modules * (between - math.pi / 4 * coil.outer**2 * coil.length * coil.tubes)
    shell_drop = duty["shell_drop"] * limits["coolant_drop_factor"]
    warm, cool = half(t_hot), half(t_cold)
    pressure = shell_drop + loop["steam_generator_drop"] + sum(d for part in (warm, cool) for d, _ in part)
    rise, held = loop["steam_generator_lift"], lines * line.area * line.length / 2
    coolant_pipes = [
        Pipe("shell", "in", "out", tall, shell, flow, rise=tall, cells=cells(20),
             losses=((shell_drop, _constant("shell")),)),
        Pipe("coolant_hot", "out", "steam", line.length / 2, held, flow, rise=rise, cells=cells(8), losses=warm),
        Pipe("steam_generator", "steam", "back", circuit.exchanger.length, lines * loop["steam_generator_volume"],
             flow, rise=-tall, cells=cells(20), losses=((loop["steam_generator_drop"], _constant("steam generator")),)),
        Pipe("coolant_cold", "back", "in", line.length / 2, held, flow, rise=-rise, cells=cells(8), losses=cool,
             pump=(pressure, pump)),
    ]
    bundles = {"": 1 - apart / modules, **({"_b": apart / modules} if apart else {})}
    bundles = {end: Bundle(round(share * modules) * coil.tubes, coil.outer, coil.inner, coil.length, coil.across,
                           round(share * modules) * coil.free_area, coil.wall_conductivity) for end, share in bundles.items()}
    if apart:
        pipes, coolant_pipes = (_divided(group, name, apart / modules) for group, name in ((pipes, "tubes"), (coolant_pipes, "shell")))
    # what the coils have more than a clean one needs is taken up by fouling
    fouling = (coil.area / duty["area"] - 1) / duty["overall"]
    boundary = loop["boundary_temperature"]
    conductance = flow * second.heat_capacity((t_hot + t_cold) / 2) * math.log((t_hot - boundary) / (t_cold - boundary))
    return PlantLoops(Network(pipes, fuel.salt, middle), graphite_core, Network(coolant_pipes, second, (t_hot + t_cold) / 2),
                      [Joint(f"tubes{end}", f"shell{end}", bundle, fouling) for end, bundle in bundles.items()],
                      coolant_sinks=[Sink("steam_generator", conductance, boundary)], guess=middle, **options)


def integral_plant(thermal: PlantLoops | None = None, kinetics: dict | None = None, **disturbances) -> Plant:
    """MINOR-SMR in one vessel in steady state at full power, ready to be disturbed. `kinetics` replace values of the design file."""
    thermal = thermal or integral_thermal()
    modules = {"neutronics": smr_kinetics(thermal, **load_choices()["kinetics"] | (kinetics or {})), "decay_heat": DecayHeat(mesh=thermal.core_mesh), "thermal": thermal}
    return Plant(modules, first_guess(thermal, load_limits()["thermal_power"]), **disturbances)
