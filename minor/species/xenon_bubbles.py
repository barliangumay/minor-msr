"""L0 xenon in three regions: salt, circulating helium bubbles and graphite. Experimental.

The two-region model plus bubbles, after Kedl and Houtzeel, ORNL-4069 (1967). Xenon passes
between salt and bubbles at the rate h a (c_salt - K c_gas), with a = 6 V / d the bubble area
per volume of salt and K the ratio of the concentrations in equilibrium. A part of the bubbles
that reach the pump bowl is replaced by clean helium. Void fraction, diameter and bubble
stripping are poorly known for the MSRE (ORNL-4069, p. 54); they are not fitted to anything.

Xenon in the salt and in bubbles burns only while it passes the core, and an absorption there
counts more than one in graphite: xenon in graphite is used up where the flux is high. Both numbers
follow from the balance that ORNL-4069 (p. 51) prints for its case without bubbles at 7.5 MW: of all
xenon 0.9 % burns in salt, 3.4 % decays there and 52 % of the 64.7 % in graphite burns, while
salt makes 3.6 % of the poisoning and graphite 96.4 %.

Defaults: V = 0.2 %, d = 0.010 in, h = 2 ft/h, bubble stripping 10 %, K = 2.08e-4 at 1200 F.
"""

import numpy as np

from minor.core.fields import Field
from minor.core.registry import register
from minor.species.xenon import TwoRegionXenon

BURNUP_PER_DECAY = 0.9 / 3.4  # in salt, at REPORT_POWER
REPORT_POWER = 7.5e6  # W
SALT_WORTH = (3.6 / 0.9) / (96.4 / (0.52 * 64.7))  # per absorption, graphite = 1


class BubbleXenon(TwoRegionXenon):
    def __init__(
        self, reactor: str, stripping_efficiency: float | None = None,
        void_fraction: float = 0.002, bubble_diameter: float = 2.54e-4,
        bubble_transfer: float = 1.693e-4, bubble_stripping: float = 0.10,
        solubility: float = 2.08e-4,
    ):
        super().__init__(reactor, stripping_efficiency)
        for name, value, ok in (
            ("void fraction", void_fraction, 0 <= void_fraction <= 0.1),
            ("bubble diameter (m)", bubble_diameter, bubble_diameter > 0),
            ("bubble mass transfer (m/s)", bubble_transfer, bubble_transfer >= 0),
            ("bubble stripping", bubble_stripping, 0 <= bubble_stripping <= 1),
            ("solubility ratio", solubility, solubility > 0),
        ):
            if not (np.isfinite(value) and ok):
                raise ValueError(f"{name} out of range: {value}")
        self.salt_burnout = (
            BURNUP_PER_DECAY * self.chain["xenon_decay_constant"] * self.design_power / REPORT_POWER
        )
        transfer = bubble_transfer * 6 / bubble_diameter
        self.into_bubbles = transfer * void_fraction  # per atom in the salt, 1/s
        self.out_of_bubbles = transfer * solubility  # per atom in the bubbles, 1/s
        self.bubble_removal = bubble_stripping * self.stripper_rate

    def _bubble_loss(self, inputs):
        flow = self._flow(inputs)
        level = inputs["power"].values / self.design_power
        # bubbles move with the salt and see the same neutrons
        return (self.chain["xenon_decay_constant"] + self.salt_burnout * level
                + self.bubble_removal * flow)

    def _result(self, iodine, salt, graphite, bubbles):
        absorption = (
            SALT_WORTH * self.salt_burnout * (salt + bubbles) + self.graphite_burnout * graphite
        )
        worth = Field("xenon_reactivity", self.worth * absorption, self.mesh)
        fields = {"xenon_reactivity": worth}
        return {"iodine": iodine, "salt": salt, "bubbles": bubbles, "graphite": graphite}, fields

    def solve_steady(self, inputs):
        fissions, salt_loss, graphite_loss = self._rates(inputs)
        chain = self.chain
        iodine = chain["iodine_yield"] * fissions / chain["iodine_decay_constant"]
        source = chain["xenon_yield"] * fissions + chain["iodine_decay_constant"] * iodine
        held = self.into_bubbles / (self.out_of_bubbles + self._bubble_loss(inputs))
        salt = source / (salt_loss + self.into_bubbles - self.out_of_bubbles * held)
        return self._result(iodine, salt, self.migration * salt / graphite_loss, held * salt)

    def advance(self, state, inputs, dt):
        if not dt > 0:
            raise ValueError(f"time step must be > 0 s, got {dt}")
        fissions, salt_loss, graphite_loss = self._rates(inputs)
        chain = self.chain
        decay = chain["iodine_decay_constant"]
        iodine = (state["iodine"] + dt * chain["iodine_yield"] * fissions) / (1 + dt * decay)
        source = chain["xenon_yield"] * fissions + decay * iodine
        # implicit step for salt and bubbles together
        bubble = 1 + dt * (self.out_of_bubbles + self._bubble_loss(inputs))
        salt = (
            state["salt"] + dt * source + dt * self.out_of_bubbles * state["bubbles"] / bubble
        ) / (
            1 + dt * (salt_loss + self.into_bubbles)
            - dt * self.out_of_bubbles * dt * self.into_bubbles / bubble
        )
        bubbles = (state["bubbles"] + dt * self.into_bubbles * salt) / bubble
        graphite = (state["graphite"] + dt * self.migration * salt) / (1 + dt * graphite_loss)
        return self._result(np.asarray(iodine), salt, graphite, bubbles)


register("xenon", "three_region", BubbleXenon)
