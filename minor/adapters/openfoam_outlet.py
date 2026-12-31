"""Steady flow in the space over the core of MINOR-SMR with OpenFOAM (v2412, in Docker, without network).

Axisymmetric (a wedge). Salt enters through a thin porous layer that has the whole pressure drop of the channels, with
even pressure under it, runs inwards and leaves through a riser in the middle. z is 0 at the upper face of the core.
Solver, turbulence and settings are those of `openfoam_plenum`.
"""

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minor.adapters.openfoam_flow import BASHRC, IMAGE, _header
from minor.adapters.openfoam_plenum import (
    HALF_ANGLE,
    ITERATIONS,
    SETTLED,
    Plenum,
    _field,
    _patch_flux,
    relative,
    write_case,
)


@dataclass(frozen=True)
class OutletPlenum:
    core_radius: float  # m
    height: float  # m, free over the core
    riser: float  # m, its radius
    length: float  # m of the riser that the mesh holds
    channels: float  # m, thickness of the porous layer that stands for the channels

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if not value > 0:
                raise ValueError(f"{name} must be > 0 m, got {value}")
        if self.riser >= self.core_radius:
            raise ValueError("the riser must be narrower than the core")


def mesh(shape: OutletPlenum, cell: float) -> str:
    vertices, index = [], {}

    def vertex(r, z, side):
        key = (r, z, side if r > 0 else 0)
        if key not in index:
            index[key] = len(vertices)
            vertices.append(f"({r * math.cos(HALF_ANGLE):.10g} {side * r * math.sin(HALF_ANGLE):.10g} {z:.10g})")
        return index[key]

    rim, wide, high = shape.riser, shape.core_radius, shape.height
    boxes = [(0.0, rim, -shape.channels, 0.0, "core"), (rim, wide, -shape.channels, 0.0, "core"),
             (0.0, rim, 0.0, high, ""), (rim, wide, 0.0, high, ""), (0.0, rim, high, high + shape.length, "")]
    blocks, patches = [], {name: [] for name in ("inlet", "outlet", "walls", "front", "back", "axis")}
    for r0, r1, z0, z1, zone in boxes:
        v = [vertex(r, z, side) for z in (z0, z1) for r, side in ((r0, -1), (r1, -1), (r1, 1), (r0, 1))]
        across, up = max(4, round((r1 - r0) / cell)), 4 if zone else max(4, round((z1 - z0) / cell))
        blocks.append(f"    hex ({' '.join(map(str, v))}) {zone} ({across} 1 {up}) simpleGrading (1 1 1)")
        face = lambda *i, v=v: f"({' '.join(str(v[k]) for k in i)})"  # noqa: E731
        patches["front"].append(face(0, 1, 5, 4))
        patches["back"].append(face(3, 7, 6, 2))
        below, above, inner, outer = face(0, 3, 2, 1), face(4, 5, 6, 7), face(0, 4, 7, 3), face(1, 2, 6, 5)
        if r0 == 0:
            patches["axis"].append(inner)
        if zone:
            patches["inlet"].append(below)
        if r1 == wide or z0 == high:
            patches["walls"].append(outer)
        if z0 == high:
            patches["outlet"].append(above)
        elif r0 == rim and not zone:
            patches["walls"].append(above)
    kinds = {"front": "wedge", "back": "wedge", "walls": "wall", "axis": "empty"}
    boundary = "\n".join(f"    {n} {{ type {kinds.get(n, 'patch')}; faces ({' '.join(f)}); }}" for n, f in patches.items())
    return (_header("dictionary", "blockMeshDict") + "scale 1;\nvertices\n(\n    " + "\n    ".join(vertices) + "\n);\nblocks\n(\n" + "\n".join(blocks)
            + f"\n);\nboundary\n(\n{boundary}\n);\n")


def write_outlet_case(case: Path, shape: OutletPlenum, flow: float, density: float, viscosity: float, drop: float, cell: float, iterations: int = ITERATIONS):
    """`write_case` of the plenum under the core, with this mesh and with the flow set at the outlet."""
    same_channels = Plenum(core_radius=shape.core_radius, height=1.0, barrel=1.0, gap=1.0, downcomer=1.0, channels=shape.channels)
    write_case(case, same_channels, flow, density, viscosity, drop, cell, iterations)
    (case / "system" / "blockMeshDict").write_text(mesh(shape, cell))
    zero, speed = case / "0", flow / math.pi / shape.riser**2
    slow = flow / math.pi / shape.core_radius**2
    k, omega = 1.5 * (0.05 * speed) ** 2, 0.05 * speed * math.sqrt(1.5) / (0.09**0.25 * 0.07 * 2 * shape.riser)
    same = "type zeroGradient;"
    (zero / "U").write_text(_field("volVectorField", "U", "[0 1 -1 0 0 0 0]", f"(0 0 {slow:.8e})", {
        "inlet": "type pressureInletOutletVelocity; value uniform (0 0 0);", "outlet": f"type fixedValue; value uniform (0 0 {speed:.8e});", "walls": "type noSlip;"}))
    (zero / "p").write_text(_field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "0", {"inlet": "type fixedValue; value uniform 0;", "outlet": same, "walls": same}))
    for name, value, wall, units in (("k", k, "kqRWallFunction", "[0 2 -2 0 0 0 0]"), ("omega", omega, "omegaWallFunction", "[0 0 -1 0 0 0 0]"),
                                     ("nut", 0.0, "nutkWallFunction", "[0 2 -1 0 0 0 0]")):
        given = "type calculated; value uniform 0;" if name == "nut" else None
        start = 1.5 * (0.05 * slow) ** 2 if name == "k" else value  # little turbulence comes out of narrow channels
        (zero / name).write_text(_field("volScalarField", name, units, f"{value:.8e}", {
            "inlet": given or f"type fixedValue; value uniform {start:.8e};", "outlet": given or same, "walls": f"type {wall}; value uniform {value:.8e};"}))


def solve(shape: OutletPlenum, flow: float, density: float, viscosity: float, drop: float, cell: float, iterations: int = ITERATIONS, image: str = IMAGE) -> dict:
    """Flow into each ring over the mean, minus 1. `flow`, m^3/s, of the whole core; `drop`, Pa, of the channels at even flow."""
    with tempfile.TemporaryDirectory() as folder:
        case = Path(folder)
        write_outlet_case(case, shape, flow, density, viscosity, drop, cell, iterations)
        command = f"source {BASHRC}; cd /case && blockMesh > log.mesh && simpleFoam > log.solver 2>&1 || {{ tail -30 log.solver log.mesh; exit 1; }}"
        done = subprocess.run(["docker", "run", "--pull", "never", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/case",
                               "-v", f"{folder}:/case", "--entrypoint", "/bin/bash", image, "-c", command], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"OpenFOAM failed: {(done.stdout + done.stderr)[-2000:]}")
        log = (case / "log.solver").read_text()
        residual = max(float(re.findall(rf"Solving for {n}, Initial residual = ([\d.e+-]+)", log)[-1]) for n in ("p", "Ux", "Uz", "k", "omega"))
        phi = (case / str(iterations) / "phi").read_text()
    inlet, outlet = -_patch_flux(phi, "inlet"), _patch_flux(phi, "outlet")
    inside = max(4, round(shape.riser / cell))
    edges = np.concatenate([np.linspace(0, shape.riser, inside + 1), np.linspace(shape.riser, shape.core_radius, inlet.size - inside + 1)[1:]])
    area, radius = np.diff(edges**2), (edges[1:] + edges[:-1]) / 2
    return {"radius": radius, "relative_flow": relative(radius, inlet / area, area), "mass_imbalance": float(abs(inlet.sum() - outlet.sum()) / inlet.sum()),
            "rings": inlet.size, "converged": residual < SETTLED, "largest_residual": residual}
