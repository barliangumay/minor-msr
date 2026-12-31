"""L0 xenon: iodine and xenon in the salt, and xenon that has moved into the graphite."""

import math

import numpy as np

from minor.core.fields import Field
from minor.core.mesh0d import core_mesh
from minor.core.registry import register
from minor.data.fission import ELECTRONVOLT, load_fission_products
from minor.data.reactor import load_reactor
from minor.data.salt import load_salt

REST_STEP = 60.0  # s


class TwoRegionXenon:
    """Amounts are numbers of atoms in the whole loop.

    Iodine stays in the salt. Xenon leaves the salt by stripping in the pump bowl and by
    migration into graphite, which is one way (ORNL-TM-730, sec. 7.1).
    """

    inputs = frozenset({"power"})
    optional_inputs = frozenset({"flow_fraction", "mass_flow_rate"})
    outputs = frozenset({"xenon_reactivity"})

    def __init__(
        self, reactor: str, stripping_efficiency: float | None = None,
        history_power: float | None = None, history_rest: float = 0.0,
    ):
        """`history_power` (W) starts the run with the iodine and xenon of a long operation at
        that power with the pump on, in place of the equilibrium of the start power. `history_rest`
        (s) is the time at zero power with the pump on between that operation and the start."""
        if history_power is not None and not 0 <= history_power < math.inf:
            raise ValueError(f"history power must be finite and >= 0 W, got {history_power}")
        if not 0 <= history_rest < math.inf or (history_rest and history_power is None):
            raise ValueError(f"history rest needs a history power and a time >= 0, got {history_rest}")
        self.history_power, self.history_rest = history_power, history_rest
        data = load_reactor(reactor)
        chain = load_fission_products()
        efficiency = (
            data["stripping_efficiency"].value
            if stripping_efficiency is None
            else stripping_efficiency
        )
        if not 0 <= efficiency <= 1:
            raise ValueError(f"stripping efficiency must be in [0, 1], got {efficiency}")
        self.mesh = core_mesh(data, load_salt("msre_fuel"))
        self.chain = chain["xenon"]
        volume = data["fuel_salt_volume"].value
        self.stripper_rate = data["stripper_flow"].value / volume  # passes per second
        self.stripping = efficiency * self.stripper_rate
        self.migration = (
            data["xenon_mass_transfer_coefficient"].value
            * data["graphite_wetted_area"].value
            / volume
        )
        self.design_power = data["thermal_power"].value
        self.design_flow = data["fuel_mass_flow_rate"].value
        self.graphite_burnout = data["xenon_burnout_rate"].value  # at design power
        self.salt_burnout = self.graphite_burnout * data["salt_to_graphite_flux_ratio"].value
        self.fissions_per_joule = 1 / (chain["energy_per_fission_eV"] * ELECTRONVOLT)
        # reactivity per xenon absorption rate; does not depend on the flux level
        self.worth = data["xenon_reactivity_coefficient"].value / (
            data["u235_absorptions_per_fission"].value
            * self.fissions_per_joule
            * self.design_power
        )

    def _flow(self, inputs):
        if "mass_flow_rate" in inputs:  # a computed flow wins over the pump setting
            return inputs["mass_flow_rate"].values / self.design_flow
        return inputs["flow_fraction"].values if "flow_fraction" in inputs else 1.0

    def _rates(self, inputs):
        power = inputs["power"].values
        flow = self._flow(inputs)
        level = power / self.design_power
        chain = self.chain
        xenon = chain["xenon_decay_constant"]
        salt = xenon + self.stripping * flow + self.migration + self.salt_burnout * level
        graphite = xenon + self.graphite_burnout * level
        return power * self.fissions_per_joule, salt, graphite

    def _result(self, iodine, salt, graphite):
        absorption = self.salt_burnout * salt + self.graphite_burnout * graphite
        state = {"iodine": iodine, "salt": salt, "graphite": graphite}
        return state, {
            "xenon_reactivity": Field("xenon_reactivity", self.worth * absorption, self.mesh)
        }

    def solve_steady(self, inputs):
        if self.history_power is not None:  # full flow: the pump ran in that history
            power = Field("power", [self.history_power], self.mesh)
            inputs = {"power": power}
        fissions, salt_loss, graphite_loss = self._rates(inputs)
        chain = self.chain
        iodine = chain["iodine_yield"] * fissions / chain["iodine_decay_constant"]
        source = chain["xenon_yield"] * fissions + chain["iodine_decay_constant"] * iodine
        salt = source / salt_loss
        state, fields = self._result(iodine, salt, self.migration * salt / graphite_loss)
        if self.history_rest:
            off = {"power": Field("power", [0.0], self.mesh)}
            steps = math.ceil(self.history_rest / REST_STEP)
            for _ in range(steps):
                state, fields = self.advance(state, off, self.history_rest / steps)
        return state, fields

    def advance(self, state, inputs, dt):
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        fissions, salt_loss, graphite_loss = self._rates(inputs)
        chain = self.chain
        decay = chain["iodine_decay_constant"]
        iodine = (state["iodine"] + dt * chain["iodine_yield"] * fissions) / (1 + dt * decay)
        source = chain["xenon_yield"] * fissions + decay * iodine
        salt = (state["salt"] + dt * source) / (1 + dt * salt_loss)
        graphite = (state["graphite"] + dt * self.migration * salt) / (1 + dt * graphite_loss)
        return self._result(np.asarray(iodine), salt, graphite)


register("xenon", "two_region", TwoRegionXenon)
