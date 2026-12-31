"""Plants as networks: the MSRE from its loop file, and a run of a plant in time."""

import math
import tomllib
from importlib.resources import files

import numpy as np

from minor.components.network import GRAVITY, Network, Pipe
from minor.components.pump import FLAT, Pump
from minor.core.fields import Field, Mesh
from minor.coupling.picard import picard
from minor.data.loop import Loss, load_loop
from minor.data.reactor import check_source, load_reactor
from minor.data.salt import load_salt
from minor.design.exchanger import load_exchanger
from minor.neutronics.point_kinetics_plant import PlantKinetics
from minor.thermal.friction import pipe as pipe_friction
from minor.thermal.loop_1d import Loop1D
from minor.thermal.plant_1d import Core, Joint, PlantLoops, Sink
from minor.transient import L1_ATTEMPTS, _Step


def msre_network(reactor: str = "msre", cells: int = 200, pump: Pump | None = None):
    """The fuel loop of the MSRE file as a network of pipes in a row, and its core."""
    data, salt = load_reactor(reactor), load_salt("msre_fuel")
    loop = load_loop(data.loop or reactor)
    inlet, flow = data["core_inlet_temperature"].value, data["fuel_mass_flow_rate"].value
    head = salt.density(inlet) * GRAVITY
    total = sum(part.volume for part in loop.parts)
    names = [part.name for part in loop.parts]
    # what the listed losses leave of the pump head has a constant coefficient
    rest = loop.pump_head - sum(loss.head for loss in loop.losses)
    losses = [*loop.losses, Loss("rest", rest, "constant", "pump head less the listed losses")]
    where = {"reactor_vessel": "core", "heat_exchanger_bundle": "heat_exchanger",
             "heat_exchanger_ends": "heat_exchanger", "pipes": "line_102", "rest": "line_101"}
    pipes = []
    for i, part in enumerate(loop.parts):
        pipes.append(Pipe(
            part.name, part.name, names[(i + 1) % len(names)], part.length, part.volume, flow,
            rise=part.rise, cells=max(round(part.volume / total * cells), 2),
            losses=tuple((head * loss.head, loss) for loss in losses if where[loss.name] == part.name),
            pump=(head * loop.pump_head, pump or Pump(FLAT)) if part.name == "pump" else None))
    core = Core(
        "core", data["graphite_heat_fraction"].value, data["graphite_fuel_conductance"].value,
        data["graphite_mass"].value * data["graphite_heat_capacity"].value,
        {p.name: p.fission_fraction for p in loop.parts if p.fission_fraction}, 0.0889)
    return Network(pipes, salt, inlet), core


def msre_thermal(reactor: str = "msre", cells: int = 200, pump: Pump | None = None) -> PlantLoops:
    """With the coolant at a fixed temperature, sized like `thermal.loop_1d`."""
    network, core = msre_network(reactor, cells, pump)
    size = float(Loop1D(reactor, cells=cells).sink_conductance.sum())
    coolant = load_reactor(reactor)["coolant_salt_temperature"].value
    return PlantLoops(network, core, fuel_sinks=[Sink("heat_exchanger", size, coolant)], guess=908.15)


def msre_coolant(cells: int) -> tuple[Network, Joint, Sink]:
    """The coolant loop of the MSRE with `cells` in the exchanger, its exchanger, its radiator.

    The radiator gives off the design power at the design mean temperature of the coolant. The exchanger
    is as built, without fouling: the temperature of the fuel is what the correlations make of it.
    Heights are left out, so this loop cannot run on natural circulation.
    """
    text = (files("minor.data") / "coolant_loops" / "msre.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    for part in ("system", "pump", "pipe", "radiator", "exchanger"):
        check_source(data[part], data["sources"], part)
    whole, radiator = data["system"], data["radiator"]
    hx, salt = load_exchanger("msre")[0], load_salt("lif_bef2_coolant")
    cold, middle = whole["cold"], (whole["hot"] + whole["cold"]) / 2
    flow = whole["flow"] * salt.density(cold)  # the pump sits in the cold line
    head = salt.density(cold) * GRAVITY * whole["head"]
    bore = radiator["outer"] - 2 * radiator["wall"]
    inside = math.pi / 4 * bore**2 * radiator["length"] * radiator["tubes"]
    lines = whole["volume"] - data["pump"]["volume"] - inside - hx.tube_volume
    rest = head - data["exchanger"]["drop"] - radiator["drop"]

    def friction(length, volume, inner, temperature):
        """Drop on the wall, Pa, and the Reynolds number."""
        area, density = volume / length, salt.density(temperature)
        reynolds = flow / area * inner / salt.viscosity(temperature)
        return pipe_friction(reynolds) * length / inner * (flow / area) ** 2 / 2 / density, reynolds

    def split(name, drop, *sizes):
        """The listed drop as friction, which follows the Reynolds number, and bends and ends, which do not."""
        wall, reynolds = friction(*sizes)
        return ((wall, Loss(name, 1.0, "pipe", "TM-728", reynolds=reynolds)),
                (drop - wall, Loss(f"{name}_ends", 1.0, "constant", "TM-728")))

    # The volume holds headers too, so it does not give the length of the pipes. This length does: with
    # it the friction makes up what is left of the pump head.
    from scipy.optimize import brentq  # not in the browser, which runs MINOR-SMR and not this

    def missing(length):
        size = math.sqrt(4 * lines / length / math.pi)
        return friction(length, lines, size, middle)[0] - rest

    whole_length = brentq(missing, 1.0, 500.0)

    def line(name, start, end, share, count):
        volume, length = share * lines, share * whole_length
        size = math.sqrt(4 * volume / length / math.pi)
        wall, reynolds = friction(length, volume, size, middle)
        return Pipe(name, start, end, length, volume, flow, cells=count,
                    losses=((wall, Loss(name, 1.0, "pipe", "TM-728", reynolds=reynolds)),))

    few = max(cells // 2, 2)
    pump = data["pump"]["volume"]
    pipes = [
        Pipe("coolant_pump", "suction", "discharge", 0.5, pump, flow, cells=2, pump=(head, Pump(FLAT))),
        line("line_200", "discharge", "foot", data["pipe"]["share_to_exchanger"], few),
        Pipe("tubes", "foot", "top", hx.length, hx.tube_volume, flow, cells=cells,
             losses=split("tubes", data["exchanger"]["drop"], hx.length, hx.tube_volume, hx.inner, middle)),
        line("line_201", "top", "header", data["pipe"]["share_to_radiator"], few),
        Pipe("radiator", "header", "back", radiator["length"], inside, flow, cells=cells,
             losses=split("radiator", radiator["drop"], radiator["length"], inside, bore, middle)),
        line("line_202", "back", "suction", data["pipe"]["share_to_pump"], few),
    ]
    air, rate = radiator["air"], flow * salt.heat_capacity(middle)
    half = load_reactor("msre")["thermal_power"].value / rate / 2  # K; the heat capacity of 1965 gave 21 K
    conductance = rate * math.log((middle + half - air) / (middle - half - air))
    return (Network(pipes, salt, middle), Joint("heat_exchanger", "tubes", hx, fuel_in_tubes=False),
            Sink("radiator", conductance, air))


def msre_with_coolant(reactor: str = "msre", cells: int = 200, pump: Pump | None = None) -> PlantLoops:
    """The MSRE with both loops and the radiator."""
    network, core = msre_network(reactor, cells, pump)
    exchanger = network.cells["heat_exchanger"]
    coolant, joint, radiator = msre_coolant(exchanger.stop - exchanger.start)
    return PlantLoops(network, core, coolant, [joint], coolant_sinks=[radiator], guess=908.15)


class Plant:
    """Modules that share fields, from their steady state on, one time step at a time."""

    def __init__(self, modules: dict, guess: dict, tolerance: float = 1e-7, **disturbances):
        self.modules, self.tolerance, self.time = modules, tolerance, 0.0
        self.mesh = guess["power"].mesh
        start = picard(self.modules, guess | self._given(disturbances), tolerance)
        self.states, self.fields = start.states, dict(start.fields)

    def _given(self, disturbances):
        out = {}
        for name, value in disturbances.items():
            values = np.atleast_1d(np.asarray(value, dtype=float))
            out[name] = Field(name, values, Mesh(name, np.ones(values.size)))
        return out

    def step(self, dt: float, **disturbances):
        """A failed step changes nothing. Disturbances are named like fields."""
        extra = self._given(disturbances)
        steps = {slot: _Step(m, self.states[slot], extra, dt) for slot, m in self.modules.items()}
        for attempt in L1_ATTEMPTS:
            try:
                result = picard(steps, self.fields, self.tolerance, *attempt)
                break
            except RuntimeError as error:
                if attempt == L1_ATTEMPTS[-1]:
                    raise RuntimeError(f"at t = {self.time + dt:g} s: {error}") from error
        self.states, self.fields = result.states, dict(result.fields)
        self.time += dt


def msre_kinetics(network, core, reactor: str = "msre", power: float | None = None) -> PlantKinetics:
    data = load_reactor(reactor)
    return PlantKinetics(
        network, core, data["thermal_power"].value if power is None else power,
        *(data[name].value for name in (
            "delayed_fractions", "decay_constants", "generation_time", "fuel_temperature_coefficient",
            "graphite_temperature_coefficient")))


def first_guess(thermal: PlantLoops, power: float) -> dict:
    """Fields to start the iteration of a plant from."""
    given = {"power": Field("power", [power], thermal.core_mesh)}
    return given | thermal.solve_steady(given)[1]
