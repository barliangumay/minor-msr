"""The design file of MINOR-SMR. Core and burnup models read it; later phases add to it."""

import tomllib
from importlib.resources import files

from minor.data.reactor import check_source, number
from minor.design.circuit import Circuit, Pipe
from minor.design.exchanger import Exchanger


def load_design(text: str | None = None) -> dict[str, dict]:
    """The values of each part of the design, by part and name."""
    if text is None:
        text = (files("minor.data") / "minor_smr_design.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    sources = data.pop("sources")
    design = {}
    for part, entries in data.items():
        design[part] = {}
        for name, entry in entries.items():
            what = f"{part}.{name}"
            check_source(entry, sources, what)
            if entry.get("status") not in ("decided", "proposed"):
                raise ValueError(f"{what}: status must be 'decided' or 'proposed'")
            value = entry["value"]
            design[part][name] = value if isinstance(value, str) else number(value, what)
    return design


HASTELLOY = 20.2  # W/(m K) at 880 K, ORNL-4541 table S.1


def load_circuit() -> Circuit:
    """The primary circuit as the design file has it."""
    design = load_design()
    hx, pipes, coolant = (design[part] for part in ("exchanger", "pipes", "coolant"))
    exchanger = Exchanger(
        tubes=int(hx["tubes"]), outer=hx["tube_outer"], wall=hx["tube_wall"], pitch=hx["tube_pitch"],
        length=hx["tube_length"], shell=hx["shell_diameter"], baffle_spacing=hx["baffle_spacing"],
        wall_conductivity=HASTELLOY, layout="disk_doughnut", disk=hx["disk_diameter"],
        doughnut=hx["doughnut_diameter"],
    )
    return Circuit(
        loops=int(hx["count"]), exchanger=exchanger,
        pipe=Pipe(pipes["pipe_diameter"], pipes["pipe_length"], int(pipes["bends"])),
        coolant=coolant["salt"], coolant_cold=coolant["cold_temperature"],
        coolant_hot=coolant["hot_temperature"],
    )
