"""The L0 twin of the MSRE, many members at once.

Point kinetics with precursors in two well-mixed volumes (core and loop) and the three heat
balances of `lumped_plant`: core salt, graphite, loop. Design data of the MSRE. Unknowns that
the filter estimates besides the state: inserted reactivity, heat sink fraction and flow fraction;
each does a random walk, sink and flow in their logarithm, so they stay positive. A factor on both
temperature coefficients is uncertain too, but the sensors do not correct it (a consider
parameter): with a free inserted reactivity they cannot tell the two apart, and correcting it made
it worse than its first guess. `feedback.py` finds it from a whole record with known rods;
`learn_feedback` lets the filter correct it, for fixed rods only. With `natural_circulation` the
pump is off and the flow grows as the core temperature rise to the power NATURAL_EXPONENT
(turbulent buoyancy); the flow unknown is then the constant of that law.
"""

import numpy as np

from minor.data.reactor import load_reactor
from minor.data.salt import load_salt
from minor.twin.enkf import update

# first guess, its standard deviation and that of the random walk per sqrt(second); for sink and
# flow the deviations are relative
PARAMETERS = {
    "reactivity": (0.0, 1e-4, 1.5e-5),
    "sink": (1.0, 0.05, 0.01),
    # the effective flow: it also absorbs how the loop splits the heat, which L0 does not know
    "flow": (1.0, 0.1, 0.002),
    "feedback": (1.0, 0.2, 0.0),
}
LEAST_RISE = 0.5  # K, keeps a natural loop from stopping
# flow grows as the temperature rise to this power: the turbulent friction laws of L1 (power as
# rise^1.57), not the fit to the test data (0.58 +- 0.05), which stays a comparison
NATURAL_EXPONENT = 0.57
LONGEST_STEP = 1.0  # s; a longer one is split: implicit Euler turns a growing power negative
NOISE = {"fuel": 0.05, "graphite": 0.05, "inlet": 0.05, "power": 0.002}  # per sqrt(s)
RELATIVE = ("sink", "flow", "feedback")  # positive by their meaning


class Twin:
    def __init__(
        self, members: int, power: float, inlet: float, seed: int = 0, spread: bool = True,
        noise: dict | None = None, walks: dict | None = None, reactor: str = "msre",
        flow: float = 1.0, flow_deviation: float | None = None, outlet_bias: float = 0.0,
        first_sigma: tuple | None = None, natural_circulation: bool = False,
        learn_feedback: bool = False,
    ):
        self.learn_feedback = learn_feedback  # only where the inserted reactivity is known
        self.outlet_bias = outlet_bias  # K, what the outlet sensor reads above 2 fuel - inlet
        if members < 1 or not (power > 0 and inlet > 0):
            raise ValueError("need members >= 1, power > 0 and inlet > 0")
        data, salt = load_reactor(reactor), load_salt("msre_fuel")
        self.generator = np.random.default_rng(seed)
        _, deviation, walk = PARAMETERS["flow"]
        if flow_deviation is not None:
            deviation = flow_deviation
        self.parameters = PARAMETERS | {"flow": (flow, deviation, walk)}
        self.noise = dict(NOISE | (noise or {})) if spread else dict.fromkeys(NOISE, 0.0)
        self.walk = {
            n: ((walks or {}).get(n, w) if spread else 0.0)
            for n, (_, _, w) in self.parameters.items()
        }
        heat = salt.heat_capacity(data["core_inlet_temperature"].value)
        self.beta = np.array(data["delayed_fractions"].value)
        self.decay = np.array(data["decay_constants"].value)
        self.generation = data["generation_time"].value
        self.core_time = data["core_residence_time"].value
        self.loop_time = data["loop_residence_time"].value
        self.fuel_coefficient = data["fuel_temperature_coefficient"].value
        self.graphite_coefficient = data["graphite_temperature_coefficient"].value
        self.weights = (  # what a temperature field counts beyond its mean, as in L0
            data.weight("fuel_temperature_weight"), data.weight("graphite_temperature_weight")
        )
        self.rate = data["fuel_mass_flow_rate"].value * heat  # W/K
        self.graphite_share = data["graphite_heat_fraction"].value
        self.conductance = data["graphite_fuel_conductance"].value
        self.capacity = np.array([
            data["fuel_mass_core"].value * heat,
            data["graphite_mass"].value * data["graphite_heat_capacity"].value,
            data["fuel_mass_loop"].value * heat,
        ])
        self.sink_temperature = data["coolant_salt_temperature"].value
        design = data["core_inlet_temperature"].value
        self.sink_conductance = data["thermal_power"].value / (design - self.sink_temperature)

        self.state = {}
        for name, (value, deviation, _) in self.parameters.items():
            drawn = self.generator.standard_normal(members) if spread else np.zeros(members)
            if name in RELATIVE:
                self.state[name] = value * np.exp(deviation * drawn)
            else:
                self.state[name] = value + deviation * drawn
        # steady at the measured power and inlet temperature, which carry their sensor noise
        if first_sigma is not None:
            drawn = self.generator.standard_normal((2, members))
            power = power + first_sigma[0] * drawn[0]
            inlet = inlet + first_sigma[1] * drawn[1]
        sink = self.sink_temperature
        fuel = inlet + power / (2 * self.rate * self.state["flow"])
        graphite = fuel + self.graphite_share * power / self.conductance
        # the sink fraction that holds this state, around which the drawn values scatter
        self.state["sink"] = self.state["sink"] * power / (inlet - sink) / self.sink_conductance
        one = np.ones(members)
        self.state |= {"power": power * one, "fuel": fuel * one, "graphite": graphite * one,
                       "inlet": inlet * one}
        # salt and graphite as they would be without any heat
        self.state |= {"unheated_fuel": inlet * one, "unheated_graphite": inlet * one}
        self.first_heat = (fuel - inlet) * one, (graphite - inlet) * one
        core, loop = self._precursors(self.state["flow"])
        self.state |= {"core": core, "loop": loop}
        # the temperature rise at which the flow unknown is the flow fraction itself
        rise = 2 * (fuel - inlet)
        rise = np.where(rise > 0, rise, LEAST_RISE)  # a drawn power can be negative
        self.first_rise = rise * one if natural_circulation else None
        held = self.generation * (self.decay * core).sum(axis=1) / self.state["power"]
        self.critical = self.beta.sum() - held  # reactivity that holds the start steady
        self.reference = fuel * one, graphite * one

    def _flow(self):
        """Flow fraction now."""
        if self.first_rise is None:
            return self.state["flow"]
        rise = 2 * (self.state["fuel"] - self.state["inlet"])
        # ponytail: forward circulation only; a reversed loop would need the sign of the head
        return self.state["flow"] * (np.maximum(rise, LEAST_RISE) / self.first_rise) ** NATURAL_EXPONENT

    def _precursors(self, flow):
        """Steady precursors of the current power."""
        out, back = flow / self.core_time, flow / self.loop_time
        loop_over_core = out[:, None] / (back[:, None] + self.decay)
        removal = self.decay + out[:, None] - back[:, None] * loop_over_core
        core = self.beta / self.generation * self.state["power"][:, None] / removal
        return core, loop_over_core * core

    def step(self, dt: float):
        """Implicit Euler, the reactivity taken at the old temperatures."""
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        parts = int(np.ceil(dt / LONGEST_STEP - 1e-9))
        for _ in range(parts):
            self._step(dt / parts)

    def _step(self, dt: float):
        s, n = self.state, len(self.state["power"])
        for name, walk in self.walk.items():
            if walk:
                drawn = walk * np.sqrt(dt) * self.generator.standard_normal(n)
                s[name] = s[name] * np.exp(drawn) if name in RELATIVE else s[name] + drawn
        temperatures = 0.0
        for name, coefficient, weight, reference, heat in zip(
            ("fuel", "graphite"), (self.fuel_coefficient, self.graphite_coefficient),
            self.weights, self.reference, self.first_heat, strict=True,
        ):
            # only the rise made by heat is weighted, not a front of colder salt
            rise = s[name] - s[f"unheated_{name}"] - heat
            temperatures = temperatures + coefficient * (s[name] - reference + (weight - 1) * rise)
        rho = self.critical + s["reactivity"] + s["feedback"] * temperatures
        # no member may approach prompt critical: a step of 1 s would turn its power negative
        rho = np.minimum(rho, 0.5 * self.beta.sum())
        families = len(self.decay)
        matrix = np.zeros((n, 1 + 2 * families, 1 + 2 * families))
        flow = self._flow()
        out, back = flow / self.core_time, flow / self.loop_time
        matrix[:, 0, 0] = (rho - self.beta.sum()) / self.generation
        for i, (share, decay) in enumerate(zip(self.beta, self.decay, strict=True)):
            c, loop = 1 + i, 1 + families + i
            matrix[:, 0, c] = decay
            matrix[:, c, 0] = share / self.generation
            matrix[:, c, c] = -(decay + out)
            matrix[:, c, loop] = back
            matrix[:, loop, c] = out
            matrix[:, loop, loop] = -(decay + back)
        old = np.concatenate([s["power"][:, None], s["core"], s["loop"]], axis=1)
        new = np.linalg.solve(np.eye(matrix.shape[1]) - dt * matrix, old[..., None])[..., 0]
        s["power"], s["core"], s["loop"] = (
            new[:, 0], new[:, 1 : 1 + families], new[:, 1 + families :]
        )

        transport, h = flow * self.rate, self.conductance
        sink = s["sink"] * self.sink_conductance
        stores = self.capacity / dt
        a = np.zeros((n, 3, 3))  # fuel, graphite, inlet
        a[:, 0] = np.stack([stores[0] + h + 2 * transport, -h * np.ones(n), -2 * transport], 1)
        a[:, 1] = [-h, stores[1] + h, 0]
        a[:, 2] = np.stack(
            [-2 * transport, np.zeros(n), stores[2] + 2 * transport + sink], 1
        )
        graphite_heat = self.graphite_share * s["power"]
        right = np.stack([
            stores[0] * s["fuel"] + s["power"] - graphite_heat,
            stores[1] * s["graphite"] + graphite_heat,
            stores[2] * s["inlet"] + sink * self.sink_temperature,
        ], 1)
        s["fuel"], s["graphite"], s["inlet"] = np.linalg.solve(a, right[..., None])[..., 0].T
        # the same two balances without heat, fed by the same inlet
        salt = stores[0] * s["unheated_fuel"] + 2 * transport * s["inlet"]
        solid = stores[1] * s["unheated_graphite"]
        first, second = stores[0] + h + 2 * transport, stores[1] + h
        s["unheated_fuel"] = (salt * second + h * solid) / (first * second - h * h)
        s["unheated_graphite"] = (solid + h * s["unheated_fuel"]) / second

        root = np.sqrt(dt)
        for name in ("fuel", "graphite", "inlet"):
            s[name] = s[name] + self.noise[name] * root * self.generator.standard_normal(n)
        s["power"] = s["power"] * (
            1 + self.noise["power"] * root * self.generator.standard_normal(n)
        )

    def outputs(self) -> dict:
        s = self.state
        return {
            "power": s["power"], "inlet": s["inlet"],
            "outlet": 2 * s["fuel"] - s["inlet"] + self.outlet_bias,
            "fuel": s["fuel"], "graphite": s["graphite"], "flow": self._flow(),
        }

    def assimilate(self, measurement, sigma, inflation: float = 1.0):
        """`measurement` = power (W), inlet and outlet temperature (K); nan for a failed one."""
        s = self.state
        out = self.outputs()
        observed = np.stack([out["power"], out["inlet"], out["outlet"]], axis=1)
        names = ["fuel", "graphite", "inlet", "reactivity", "sink", "flow"]
        if self.weights != (1.0, 1.0):  # they move with the temperatures they belong to
            names += ["unheated_fuel", "unheated_graphite"]
        if self.learn_feedback:
            names.append("feedback")
        families = len(self.decay)
        # power and precursors in logarithms, so the update cannot make them negative
        logs = np.log(np.column_stack([s["power"], s["core"], s["loop"]]))
        others = (np.log(s[n]) if n in RELATIVE else s[n] for n in names)
        states = np.column_stack([logs, *others])
        states = update(states, observed, np.asarray(measurement, dtype=float),
                        np.asarray(sigma, dtype=float), self.generator, inflation)
        amounts = np.exp(states[:, : 1 + 2 * families])
        s["power"], s["core"], s["loop"] = (
            amounts[:, 0], amounts[:, 1 : 1 + families], amounts[:, 1 + families :]
        )
        for i, name in enumerate(names):
            column = states[:, 1 + 2 * families + i]
            s[name] = np.exp(column) if name in RELATIVE else column
