"""The fuel loop of a reactor as a line of parts."""

import math
import tomllib
from dataclasses import dataclass
from importlib.resources import files

from minor.data.reactor import check_source, number


@dataclass(frozen=True)
class Part:
    name: str
    length: float  # m
    volume: float  # m^3 of salt
    source: str
    fission_fraction: float = 0.0  # of all fissions
    rise: float = 0.0  # m gained along the flow


LAWS = ("constant", "pipe", "tube_bank")


@dataclass(frozen=True)
class Loss:
    """Part of the pump head lost at design flow, and how its coefficient follows Re."""

    name: str
    head: float  # m of salt at design flow
    law: str  # one of LAWS
    source: str
    reynolds: float = 0.0  # at design flow and core inlet temperature
    pitch_ratio: float = 0.0  # tube bank only


@dataclass(frozen=True)
class Loop:
    name: str
    parts: tuple[Part, ...]  # in flow order, starting at the core inlet
    sources: dict[str, str]
    pump_head: float = 0.0  # m of salt at design speed
    losses: tuple[Loss, ...] = ()  # what they leave of the pump head has a constant coefficient


def parse_loop(text: str) -> Loop:
    data = tomllib.loads(text)
    parts = []
    for entry in data["parts"]:
        name = entry["name"]
        _, source = check_source(entry, data["sources"], name)
        sizes = []
        for key in ("length_m", "volume_m3"):
            value = number(entry[key], f"{name} {key}")
            if not value > 0:
                raise ValueError(f"{name} {key}: must be > 0, got {value}")
            sizes.append(value)
        fraction = number(entry.get("fission_fraction", 0.0), f"{name} fission_fraction")
        if not 0 <= fraction <= 1:
            raise ValueError(f"{name} fission_fraction: must be in [0, 1], got {fraction}")
        rise = float(entry.get("rise_m", 0.0))
        if not math.isfinite(rise):
            raise ValueError(f"{name} rise_m: must be finite, got {rise}")
        parts.append(Part(name, *sizes, source, fraction, rise))
    names = [part.name for part in parts]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"parts named twice: {repeated}")
    if names[:1] != ["core"] or "heat_exchanger" not in names:
        raise ValueError("the parts must start with the core and include a heat_exchanger")
    if abs(sum(part.rise for part in parts)) > 1e-6:
        raise ValueError("rise_m of all parts must add to 0: the loop is closed")
    total = sum(part.fission_fraction for part in parts)
    if abs(total - 1) > 1e-6:
        raise ValueError(f"fission_fraction of all parts must add to 1, got {total}")
    head = 0.0
    if "pump" in data:
        check_source(data["pump"], data["sources"], "pump")
        head = number(data["pump"]["head_m"], "pump head_m")
        if not head > 0:
            raise ValueError(f"pump head_m: must be > 0, got {head}")
    losses = tuple(_loss(entry, data["sources"]) for entry in data.get("losses", ()))
    if losses and sum(loss.head for loss in losses) > head:
        raise ValueError("the losses add to more than the pump head")
    return Loop(data["name"], tuple(parts), data["sources"], head, losses)


def _loss(entry: dict, sources: dict) -> Loss:
    name, law = entry["name"], entry["law"]
    _, source = check_source(entry, sources, name)
    if law not in LAWS:
        raise ValueError(f"{name} law: must be one of {list(LAWS)}, got {law!r}")
    needed = {"constant": (), "pipe": ("reynolds",), "tube_bank": ("reynolds", "pitch_ratio")}[law]
    values = {key: number(entry[key], f"{name} {key}") for key in ("head_m", *needed)}
    for key, value in values.items():
        if not value > 0:
            raise ValueError(f"{name} {key}: must be > 0, got {value}")
    return Loss(name, values.pop("head_m"), law, source, **values)


def load_loop(name: str) -> Loop:
    return parse_loop((files("minor.data") / "loops" / f"{name}.toml").read_text("utf-8"))
