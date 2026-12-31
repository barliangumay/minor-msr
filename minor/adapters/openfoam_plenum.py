"""Steady flow in the lower plenum of MINOR-SMR with OpenFOAM (v2412, in Docker, without network).

Axisymmetric (a wedge). Salt comes down an annular downcomer outside the core barrel, turns into
the plenum and leaves upwards into the core. The channels are a thin porous layer with their whole
pressure drop. The layer resists alike in all directions: flow across it then reaches about as far
as the layer is thick, as good as none, and the inflow is what leaves through the top of each ring.
A layer that resists 1000 times more across than along gave a checkerboard and did not converge.
The shape is an assumption: the vessel is not designed. z is 0 at the lower face of the core.

simpleFoam with k-omega SST and wall functions.
"""

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minor.adapters.openfoam_flow import BASHRC, IMAGE, _header, _read

HALF_ANGLE = math.radians(2.5)
ITERATIONS = 3000
SETTLED = 1e-6  # initial residual; Uy, the swirl of the wedge, is asked only if there is any


@dataclass(frozen=True)
class Plenum:
    core_radius: float  # m
    height: float  # m, of the plenum
    barrel: float  # m, wall between core and downcomer
    gap: float  # m, width of the downcomer
    downcomer: float  # m of it above the face of the core that the mesh holds
    channels: float  # m, thickness of the porous layer that stands for the channels

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if not value > 0:
                raise ValueError(f"{name} must be > 0 m, got {value}")


def darcy(shape: Plenum, drop: float, flow: float, density: float, viscosity: float) -> float:
    """Darcy coefficient (1/m^2) along the channels for `drop` (Pa) at `flow` (m^3/s)."""
    speed = flow / (math.pi * shape.core_radius**2)
    return drop / (viscosity * speed * shape.channels)


def relative(radius, speed, area) -> np.ndarray:
    """Speed of each ring over the area mean, minus 1."""
    return speed / np.average(speed, weights=area) - 1


def _mesh(shape: Plenum, cell: float) -> str:
    radii = [0.0, shape.core_radius, shape.core_radius + shape.barrel,
             shape.core_radius + shape.barrel + shape.gap]
    heights = [-shape.height, 0.0]
    top = {"channels": shape.channels, "downcomer": shape.downcomer}
    vertices: list[str] = []
    index: dict = {}

    def vertex(r, z, side):
        key = (r, z, side if r > 0 else 0)
        if key not in index:
            index[key] = len(vertices)
            y = side * r * math.sin(HALF_ANGLE)
            vertices.append(f"({r * math.cos(HALF_ANGLE):.10g} {y:.10g} {z:.10g})")
        return index[key]

    def corners(r0, r1, z0, z1):
        return [vertex(r, z, side) for z in (z0, z1)
                for r, side in ((r0, -1), (r1, -1), (r1, 1), (r0, 1))]

    def count(length):
        return max(1, round(length / cell))

    boxes = [  # (r0, r1, z0, z1, zone)
        *((radii[i], radii[i + 1], *heights, "") for i in range(3)),
        (radii[0], radii[1], 0.0, top["channels"], "core"),
        (radii[2], radii[3], 0.0, top["downcomer"], ""),
    ]
    blocks, patches = [], {name: [] for name in ("inlet", "outlet", "walls", "front", "back", "axis")}
    for r0, r1, z0, z1, zone in boxes:
        v = corners(r0, r1, z0, z1)
        nr = max(4, round((r1 - r0) / (2 * cell))) if r0 == 0 else max(2, round((r1 - r0) / cell))
        nz = count(z1 - z0) if zone != "core" else max(4, count(z1 - z0) // 4)
        blocks.append(f"    hex ({' '.join(map(str, v))}) {zone} ({nr} 1 {nz}) simpleGrading (1 1 1)")
        face = lambda *i: f"({' '.join(str(v[k]) for k in i)})"  # noqa: B023, E731
        patches["front"].append(face(0, 1, 5, 4))
        patches["back"].append(face(3, 7, 6, 2))
        below, above, inner, outer = face(0, 3, 2, 1), face(4, 5, 6, 7), face(0, 4, 7, 3), face(1, 2, 6, 5)
        if z0 < 0:  # plenum
            patches["walls"].append(below)
            if r0 == radii[1]:
                patches["walls"].append(above)  # the underside of the barrel
            if r0 == 0:
                patches["axis"].append(inner)
            if r1 == radii[3]:
                patches["walls"].append(outer)
        else:
            patches["outlet" if zone == "core" else "inlet"].append(above)
            patches["axis" if r0 == 0 else "walls"].append(inner)
            patches["walls"].append(outer)
    kinds = {"front": "wedge", "back": "wedge", "walls": "wall", "axis": "empty"}
    boundary = "\n".join(
        f"    {name} {{ type {kinds.get(name, 'patch')}; faces ({' '.join(faces)}); }}"
        for name, faces in patches.items())
    return (_header("dictionary", "blockMeshDict") + "scale 1;\nvertices\n(\n    "
            + "\n    ".join(vertices) + "\n);\nblocks\n(\n" + "\n".join(blocks)
            + f"\n);\nboundary\n(\n{boundary}\n);\n")


def _field(kind: str, name: str, dimensions: str, inside: str, patches: dict) -> str:
    entries = "\n".join(f"    {p} {{ {value} }}" for p, value in patches.items())
    return (_header(kind, name) + f"dimensions {dimensions};\ninternalField uniform {inside};\n"
            f"boundaryField\n{{\n    front {{ type wedge; }}\n    back {{ type wedge; }}\n"
            f"    axis {{ type empty; }}\n{entries}\n}}\n")


def write_case(case: Path, shape: Plenum, flow: float, density: float, viscosity: float,
               drop: float, cell: float, iterations: int = ITERATIONS, swirl: float = 0.0):
    for folder in ("0", "constant", "system"):
        (case / folder).mkdir(exist_ok=True)
    system, constant, zero = case / "system", case / "constant", case / "0"
    area = math.pi * ((shape.core_radius + shape.barrel + shape.gap) ** 2
                      - (shape.core_radius + shape.barrel) ** 2)
    speed = flow / area
    k = 1.5 * (0.05 * speed) ** 2
    omega = math.sqrt(k) / (0.09**0.25 * 0.07 * 2 * shape.gap)
    nu = viscosity / density
    d = darcy(shape, drop, flow, density, viscosity)

    (system / "blockMeshDict").write_text(_mesh(shape, cell))
    (system / "controlDict").write_text(_header("dictionary", "controlDict") + f"""
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {iterations};
deltaT 1; writeControl timeStep; writeInterval {iterations}; purgeWrite 1; writeFormat ascii;
writePrecision 10; timeFormat general; runTimeModifiable false;
""")
    (system / "fvSchemes").write_text(_header("dictionary", "fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
    (system / "fvSolution").write_text(_header("dictionary", "fvSolution") + """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.01; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; }
}
SIMPLE
{
    consistent yes; nNonOrthogonalCorrectors 0;
}
relaxationFactors { fields { p 0.3; } equations { U 0.7; "(k|omega)" 0.5; } }
""")
    (constant / "transportProperties").write_text(_header("dictionary", "transportProperties")
        + f"transportModel Newtonian;\nnu {nu:.8e};\n")
    (constant / "turbulenceProperties").write_text(_header("dictionary", "turbulenceProperties")
        + "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n")
    (constant / "fvOptions").write_text(_header("dictionary", "fvOptions") + f"""
channels
{{
    type explicitPorositySource;
    explicitPorositySourceCoeffs
    {{
        selectionMode cellZone; cellZone core; type DarcyForchheimer;
        d ({d:.8e} {d:.8e} {d:.8e});
        f (0 0 0);
        coordinateSystem {{ origin (0 0 0); e1 (1 0 0); e2 (0 1 0); }}
    }}
}}
""")
    same = "type zeroGradient;"
    (zero / "U").write_text(_field("volVectorField", "U", "[0 1 -1 0 0 0 0]", "(0 0 0)", {
        "inlet": f"type fixedValue; value uniform (0 {swirl:.8e} {-speed:.8e});",
        "outlet": "type pressureInletOutletVelocity; value uniform (0 0 0);",
        "walls": "type noSlip;"}))
    (zero / "p").write_text(_field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "0", {
        "inlet": same, "outlet": "type fixedValue; value uniform 0;", "walls": same}))
    for name, value, wall, units in (
        ("k", k, "kqRWallFunction", "[0 2 -2 0 0 0 0]"),
        ("omega", omega, "omegaWallFunction", "[0 0 -1 0 0 0 0]"),
        ("nut", 0.0, "nutkWallFunction", "[0 2 -1 0 0 0 0]"),
    ):
        given = f"type fixedValue; value uniform {value:.8e};"
        open_ = "type calculated; value uniform 0;" if name == "nut" else None
        (zero / name).write_text(_field("volScalarField", name, units, f"{value:.8e}", {
            "inlet": open_ or given,
            "outlet": open_ or same,
            "walls": f"type {wall}; value uniform {value:.8e};"}))


def solve(shape: Plenum, flow: float, density: float, viscosity: float, drop: float,
          cell: float, iterations: int = ITERATIONS, image: str = IMAGE, swirl: float = 0.0) -> dict:
    """Profile of the flow into the core, pressure drop of the plenum (Pa) and mass balance.

    `flow` (m^3/s) is of the whole plenum, `drop` (Pa) of the channels, `swirl` (m/s) round the axis at the inlet.
    """
    with tempfile.TemporaryDirectory() as folder:
        case = Path(folder)
        write_case(case, shape, flow, density, viscosity, drop, cell, iterations, swirl)
        command = (
            f"source {BASHRC}; cd /case && blockMesh > log.mesh && "
            "simpleFoam > log.solver 2>&1 && postProcess -func writeCellCentres -latestTime "
            "> log.centres && postProcess -func writeCellVolumes -latestTime > log.volumes "
            "&& simpleFoam -postProcess -func yPlus -latestTime > log.yplus "
            "|| { tail -30 log.solver log.mesh; exit 1; }")
        done = subprocess.run(
            ["docker", "run", "--pull", "never", "--rm", "--network", "none",
             "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/case",
             "-v", f"{folder}:/case", "--entrypoint", "/bin/bash", image, "-c", command],
            capture_output=True, text=True,
        )
        if done.returncode:
            raise RuntimeError(f"OpenFOAM failed: {(done.stdout + done.stderr)[-2000:]}")
        log = (case / "log.solver").read_text()
        residual = max(float(re.findall(rf"Solving for {n}, Initial residual = ([\d.e+-]+)", log)[-1])
                       for n in ("p", "Ux", "Uz", "k", "omega", *(["Uy"] if swirl else [])))
        last = case / str(iterations)
        centre, velocity = _read(last / "C"), _read(last / "U")
        volume, pressure = _read(last / "V"), _read(last / "p")
        phi = (last / "phi").read_text()
        wall = re.search(r"patch walls y\+ : min = (\S+), max = (\S+), average = (\S+)",
                         (case / "log.yplus").read_text())
    return _reduce(shape, flow, density, cell, centre, velocity, volume, pressure, phi, drop) | {
        "converged": residual < SETTLED,
        "largest_residual": residual,
        "y_plus_average": float(wall[3]),
        "y_plus_largest": float(wall[2]),
    }


def _patch_flux(phi: str, patch: str) -> np.ndarray:
    found = re.search(rf"\b{patch}\s*\{{[^}}]*?List<scalar>\s*\d+\s*\(([^)]*)\)", phi)
    if not found:
        raise ValueError(f"no list of face fluxes on {patch}")
    return np.array(found[1].split(), dtype=float)


def _reduce(shape, flow, density, cell, centre, velocity, volume, pressure, phi, drop) -> dict:
    inlet, outlet = _patch_flux(phi, "inlet"), _patch_flux(phi, "outlet")
    edges = np.linspace(0, shape.core_radius, outlet.size + 1)  # equal rings, from the axis
    area = np.diff(edges**2)
    speed = outlet / area
    radius = (edges[:-1] + edges[1:]) / 2
    share = relative(radius, speed, area)
    r, z = np.hypot(centre[:, 0], centre[:, 1]), centre[:, 2]

    def total_pressure(where):  # over the density
        return np.average(pressure[where] + 0.5 * (velocity[where] ** 2).sum(axis=1),
                          weights=volume[where])

    # Total pressure in the downcomer just below its inlet, less the drop of the channels down to
    # the outlet at zero. The pressure in the cells of the layer is no measure of the face of the
    # core: it jumps where the resistance begins.
    top = (r > shape.core_radius + shape.barrel) & (z > shape.downcomer - cell)
    return {
        "radius": radius,
        "relative_inflow": share,
        "largest_deviation": float(np.abs(share).max()),
        "plenum_pressure_drop": float(density * total_pressure(top) - drop),
        "mass_imbalance": float(abs(inlet.sum() + outlet.sum()) / abs(inlet.sum())),
        "flow_over_given": float(-inlet.sum() / (flow * HALF_ANGLE / math.pi)),
        "cells": len(r),
    }
