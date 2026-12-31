"""Shell and tube heat exchanger: the area a duty needs, and the tube length that gives it.

Counterflow in pieces of equal heat, each with the salt properties at its own temperature. The
shell side is an ideal tube bank with the leakage factors that ORNL used for the MSBR exchanger
(ORNL-4541, sec. 3.7.3), and turns in the openings of the baffles after Bell (turbulent form).
"""

import math
import tomllib
from dataclasses import dataclass, replace
from importlib.resources import files
from typing import Any

from minor.data.reactor import check_source
from minor.data.salt import salt_from
from minor.thermal.friction import pipe, tube_bank
from minor.thermal.heat_transfer import bank_colburn, tube_nusselt, wall_resistance

PIECES = 40
LEAKAGE_HEAT, LEAKAGE_DROP = 0.8, 0.5
TUBE_ENDS = 1.5  # velocity heads for inlet and outlet of the tubes, assumed
GAP = math.sqrt(3) / 2  # row distance over pitch in a triangular layout
LAYOUTS = ("segmental", "disk_doughnut")


@dataclass(frozen=True)
class Exchanger:
    """Straight length of `tubes` tubes in one triangular bundle; m and W/(m K)."""

    tubes: int
    outer: float
    wall: float
    pitch: float
    length: float
    shell: float  # inside diameter
    baffle_spacing: float
    wall_conductivity: float
    layout: str
    disk: float = 0.0
    doughnut: float = 0.0
    cut: float = 0.25  # of segmental baffles, over the shell diameter
    passes: int = 1  # of the tubes; 2 for a U-tube bundle inside one shell pass
    correction: float = 1.0  # of the mean temperature difference, where the flow is not counter

    def __post_init__(self):
        for name in ("tubes", "outer", "wall", "pitch", "length", "shell", "baffle_spacing",
                     "wall_conductivity", "passes", "correction"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and > 0, got {getattr(self, name)}")
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {list(LAYOUTS)}, got {self.layout!r}")
        if self.layout == "disk_doughnut" and not (self.disk > 0 and self.doughnut > 0):
            raise ValueError("disk_doughnut needs the diameters disk and doughnut")
        for name in ("disk", "doughnut"):
            if self.layout == "disk_doughnut" and not getattr(self, name) < self.shell:
                raise ValueError(f"{name} {getattr(self, name)} must be below the shell {self.shell}")
        if self.layout == "segmental" and not 0 < self.cut < 0.5:
            raise ValueError(f"cut of the baffles must lie between 0 and 0.5, got {self.cut}")
        if not 2 * self.wall < self.outer:
            raise ValueError(f"wall {self.wall} leaves no bore in a tube of {self.outer}")
        if not self.pitch > self.outer:
            raise ValueError(f"pitch {self.pitch} must be above the tube diameter {self.outer}")
        if self.tubes * self.passes * GAP * self.pitch**2 > math.pi / 4 * self.shell**2:
            raise ValueError(f"{self.tubes} tubes do not fit into a shell of {self.shell} m")

    @property
    def inner(self) -> float:
        return self.outer - 2 * self.wall

    @property
    def area(self) -> float:
        """Outside of the tubes, m^2."""
        return math.pi * self.outer * self.length * self.tubes

    @property
    def tube_volume(self) -> float:
        return math.pi / 4 * self.inner**2 * self.length * self.tubes

    @property
    def cross_area(self) -> float:
        """Between the tubes at the middle of the bundle, across the flow, m^2."""
        width = self.shell if self.layout == "segmental" else (
            math.pi * (self.disk + self.doughnut) / 2)
        return width * self.baffle_spacing * (self.pitch - self.outer) / self.pitch

    @property
    def rows_per_baffle(self) -> float:
        """Tube rows that the shell flow crosses between two baffles."""
        across = self.shell * (1 - 2 * self.cut) if self.layout == "segmental" else (
            self.shell - (self.disk + self.doughnut) / 2) / 2
        return across / (GAP * self.pitch)

    @property
    def windows(self) -> list[tuple[float, float]]:
        """Openings where the shell flow turns: free area, m^2, and tube rows crossed in it.

        Ring around the disk and hole of the doughnut take turns; segments are all alike."""
        if self.layout == "segmental":
            half = math.acos(1 - 2 * self.cut)
            segment = self.shell**2 / 4 * (half - math.sin(half) * math.cos(half))
            openings = [(segment, self.cut * self.shell)]
        else:
            openings = [(math.pi / 4 * (self.shell**2 - self.disk**2), (self.shell - self.disk) / 2),
                        (math.pi / 4 * self.doughnut**2, self.doughnut / 2)]
        free = 1 - math.pi / 4 * self.outer**2 / (GAP * self.pitch**2)
        return [(free * area, 0.8 * depth / (GAP * self.pitch)) for area, depth in openings]


@dataclass(frozen=True)
class Stream:
    salt: Any
    mass_flow: float  # kg/s
    inlet: float  # K
    outlet: float

    @property
    def heat(self) -> float:
        """Taken up (positive) or given off, W."""
        middle = (self.inlet + self.outlet) / 2
        return self.mass_flow * self.salt.heat_capacity(middle) * (self.outlet - self.inlet)


def _log_mean(a: float, b: float) -> float:
    return a if math.isclose(a, b, rel_tol=1e-9) else (a - b) / math.log(a / b)


def required_area(
    exchanger: Exchanger, tube_side: Stream, shell_side: Stream, fouling: float = 0.0
) -> dict[str, float]:
    """Area for the duty at these temperatures, coefficients and pressure drops.

    The tube length enters only the pressure drops. `fouling` in m^2 K/W on the outer area.
    """
    given, taken = tube_side.heat, shell_side.heat
    if not (given * taken < 0 and math.isclose(given, -taken, rel_tol=1e-6)):
        raise ValueError(f"the streams must exchange the same heat, got {given} and {taken} W")
    hot, cold = (tube_side, shell_side) if given < 0 else (shell_side, tube_side)
    if not (hot.inlet > cold.outlet and hot.outlet > cold.inlet):
        raise ValueError("the temperatures of the streams cross inside the exchanger")

    tube_speed_mass = tube_side.mass_flow / (exchanger.tubes * math.pi / 4 * exchanger.inner**2)
    shell_speed_mass = shell_side.mass_flow / exchanger.cross_area
    ratio = exchanger.pitch / exchanger.outer
    # Bell: (2 + 0.6 N) rho v^2 / 2 for a turn, v^2 being the product of the speeds across the
    # tubes and through the opening
    turn = sum((2 + 0.6 * rows) / area for area, rows in exchanger.windows) / len(
        exchanger.windows) * shell_side.mass_flow * shell_speed_mass / 2
    solid = wall_resistance(exchanger.outer, exchanger.inner, exchanger.wall_conductivity)
    heat = abs(given)

    area = tube_resistance = shell_resistance = tube_friction = shell_friction = 0.0
    for i in range(PIECES):
        low, high = i / PIECES, (i + 1) / PIECES  # along the exchanger from the hot end
        ends = [(hot.inlet + x * (hot.outlet - hot.inlet), cold.outlet + x * (cold.inlet - cold.outlet))
                for x in (low, high)]
        difference = exchanger.correction * _log_mean(*(h - c for h, c in ends))
        warm, cool = ((a + b) / 2 for a, b in zip(*ends, strict=True))
        t_tube, t_shell = (warm, cool) if tube_side is hot else (cool, warm)

        salt = tube_side.salt
        mu, cp, k = salt.viscosity(t_tube), salt.heat_capacity(t_tube), salt.conductivity(t_tube)
        reynolds = tube_speed_mass * exchanger.inner / mu
        inside = tube_nusselt(reynolds, mu * cp / k) * k / exchanger.inner
        tube_drop = pipe(reynolds) / exchanger.inner * tube_speed_mass**2 / 2 / salt.density(t_tube)

        salt = shell_side.salt
        mu, cp, k = salt.viscosity(t_shell), salt.heat_capacity(t_shell), salt.conductivity(t_shell)
        reynolds = shell_speed_mass * exchanger.outer / mu
        outside = LEAKAGE_HEAT * bank_colburn(reynolds, ratio) * cp * shell_speed_mass / (
            mu * cp / k) ** (2 / 3)
        shell_drop = (exchanger.rows_per_baffle * 2 * tube_bank(reynolds, ratio)
                      * shell_speed_mass**2 + turn) / salt.density(t_shell)

        resistance = exchanger.outer / exchanger.inner / inside + solid + 1 / outside + fouling
        piece = heat / PIECES * resistance / difference
        area += piece
        tube_resistance += piece / inside
        shell_resistance += piece / outside
        tube_friction += piece * tube_drop
        shell_friction += piece * shell_drop

    lmtd = exchanger.correction * _log_mean(hot.inlet - cold.outlet, hot.outlet - cold.inlet)
    middle = (tube_side.inlet + tube_side.outlet) / 2
    ends = TUBE_ENDS * tube_speed_mass**2 / 2 / tube_side.salt.density(middle)
    shell_length = exchanger.length / exchanger.passes
    crossings = shell_length / exchanger.baffle_spacing
    return {
        "heat": heat, "area": area, "overall": heat / area / lmtd, "lmtd": lmtd,
        "tube_coefficient": area / tube_resistance, "shell_coefficient": area / shell_resistance,
        "tube_drop": tube_friction / area * exchanger.length + ends,
        "shell_drop": LEAKAGE_DROP * shell_friction / area * crossings,
    }


def size(
    template: Exchanger, tube_side: Stream, shell_side: Stream, fouling: float = 0.0
) -> Exchanger:
    """The template with the tube length that gives the area this duty needs."""
    needed = required_area(template, tube_side, shell_side, fouling)["area"]
    return replace(template, length=template.length * needed / template.area)


def load_exchanger(name: str) -> tuple[Exchanger, Stream, Stream, dict[str, float]]:
    """Exchanger, tube side, shell side and reported values of a file in data/exchangers.

    Heat and temperatures are as reported; the flows follow from them. The reported flows, which
    are rounded, come back as `tube_side_flow` and `shell_side_flow`.
    """
    text = (files("minor.data") / "exchangers" / f"{name}.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    check_source(data, data["sources"], name)
    reported = dict(data["reported"])
    streams = []
    for side in ("tube_side", "shell_side"):
        entry = data[side]
        salt = salt_from(data["salts"][entry["salt"]], data["sources"])
        whole = Stream(salt, 1.0, entry["inlet"], entry["outlet"])
        streams.append(replace(whole, mass_flow=reported["heat"] / abs(whole.heat)))
        reported[f"{side}_flow"] = entry["reported_flow"]
    return Exchanger(**data["geometry"]), *streams, reported
