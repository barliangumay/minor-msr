"""Steady flow where a pipe ends in the narrow gap at the vessel wall, with OpenFOAM (v2412, in Docker, without network).

The gap is unrolled into a flat sheet: x along the wall, with the next pipe as neighbour on both sides, y from the reflector
(0) to the vessel wall, z up with 0 at the top. A groove in the reflector may widen the gap at the top. The mouth of the pipe
is a rectangle on the reflector, or on the bottom of the groove. simpleFoam with k-omega SST and wall functions.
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


@dataclass(frozen=True)
class Mouth:
    pitch: float  # m along the wall from pipe to pipe
    depth: float  # m of the gap from its top
    gap: float  # m
    pipe: float  # m, inside diameter
    groove: float = 0.0  # m that the gap is wider at the top
    groove_height: float = 0.3  # m
    slant: float = 0.0  # degrees between pipe and the straight way to the wall, along x

    def __post_init__(self):
        if min(self.pitch, self.depth, self.gap, self.pipe) <= 0 or self.groove < 0 or not 0 <= self.slant < 80:
            raise ValueError("lengths must be > 0 m and the slant from 0 to below 80 degrees")

    @property
    def mouth(self) -> tuple[float, float]:
        """m along x and z; a slanted pipe cuts the wall in a longer rectangle."""
        side = self.pipe * math.sqrt(math.pi) / 2
        return side / math.cos(math.radians(self.slant)), side


def mesh(shape: Mouth, cell: float, across: int) -> str:
    wide, tall = shape.mouth
    above = 0.03  # m from the top to the mouth
    xs = [0.0, (shape.pitch - wide) / 2, (shape.pitch + wide) / 2, shape.pitch]
    zs = sorted({-shape.depth, -max(shape.groove_height, above + tall + 0.02), -(above + tall), -above, 0.0})
    ys = [-shape.groove, 0.0, shape.gap] if shape.groove else [0.0, shape.gap]
    count = lambda a, b, size: max(2, round((b - a) / size))  # noqa: E731
    vertices, index, blocks = [], {}, []
    faces = {n: [] for n in ("inlet", "outlet", "reflector", "vessel", "left", "right")}

    def vertex(*p):
        if p not in index:
            index[p] = len(vertices)
            vertices.append("({:.10g} {:.10g} {:.10g})".format(*p))
        return index[p]

    low = zs[1]
    for j in range(len(ys) - 1):
        in_groove = shape.groove > 0 and j == 0
        for k in range(len(zs) - 1):
            if in_groove and zs[k] < low:
                continue
            for i in range(3):
                x0, x1, y0, y1, z0, z1 = xs[i], xs[i + 1], ys[j], ys[j + 1], zs[k], zs[k + 1]
                v = [vertex(*p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))]
                ny = max(4, round(shape.groove / cell)) if in_groove else across
                blocks.append(f"    hex ({' '.join(map(str, v))}) ({count(x0, x1, cell)} {ny} {count(z0, z1, cell)}) simpleGrading (1 1 1)")
                face = lambda *n, v=v: f"({' '.join(str(v[m]) for m in n)})"  # noqa: E731
                front, back, bottom, top = face(0, 1, 5, 4), face(3, 7, 6, 2), face(0, 3, 2, 1), face(4, 5, 6, 7)
                if i == 0:
                    faces["left"].append(face(0, 4, 7, 3))
                if i == 2:
                    faces["right"].append(face(1, 2, 6, 5))
                if z1 == 0.0:
                    faces["reflector"].append(top)
                if z0 == zs[0]:
                    faces["outlet"].append(bottom)
                elif in_groove and z0 == low:
                    faces["reflector"].append(bottom)
                if y1 == shape.gap:
                    faces["vessel"].append(back)
                if j == 0 or (shape.groove > 0 and z1 <= low):
                    is_mouth = i == 1 and abs(z1 + above) < 1e-9 and j == 0
                    faces["inlet" if is_mouth else "reflector"].append(front)
    kinds = {"reflector": "type wall;", "vessel": "type wall;", "left": "type cyclic; neighbourPatch right;", "right": "type cyclic; neighbourPatch left;"}
    boundary = "\n".join(f"    {n} {{ {kinds.get(n, 'type patch;')} faces ({' '.join(f)}); }}" for n, f in faces.items())
    return (_header("dictionary", "blockMeshDict") + "scale 1;\nvertices\n(\n    " + "\n    ".join(vertices) + "\n);\nblocks\n(\n" + "\n".join(blocks) + f"\n);\nboundary\n(\n{boundary}\n);\n")


def _field(kind: str, name: str, units: str, inside: str, inlet: str, outlet: str, wall: str) -> str:
    return (_header(kind, name) + f"dimensions {units};\ninternalField uniform {inside};\nboundaryField\n{{\n    left {{ type cyclic; }}\n    right {{ type cyclic; }}\n"
            f"    inlet {{ {inlet} }}\n    outlet {{ {outlet} }}\n    \"(reflector|vessel)\" {{ {wall} }}\n}}\n")


def write_case(case: Path, shape: Mouth, flow: float, density: float, viscosity: float, cell: float, across: int, iterations: int):
    for folder in ("0", "constant", "system"):
        (case / folder).mkdir(exist_ok=True)
    system, constant, zero = case / "system", case / "constant", case / "0"
    wide, tall = shape.mouth
    straight = flow / wide / tall
    along = straight * math.tan(math.radians(shape.slant))
    fast = math.hypot(straight, along)
    k, down = 1.5 * (0.05 * fast) ** 2, flow / shape.pitch / shape.gap
    omega = math.sqrt(k) / (0.09**0.25 * 0.07 * shape.pipe)
    (system / "blockMeshDict").write_text(mesh(shape, cell, across))
    (system / "controlDict").write_text(_header("dictionary", "controlDict") + f"""
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {iterations};
deltaT 1; writeControl timeStep; writeInterval {iterations}; purgeWrite 1; writeFormat ascii;
writePrecision 8; timeFormat general; runTimeModifiable false;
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
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1; }
}
SIMPLE { consistent yes; nNonOrthogonalCorrectors 0; }
relaxationFactors { fields { p 0.3; } equations { U 0.7; "(k|omega)" 0.5; } }
""")
    (constant / "transportProperties").write_text(_header("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {viscosity / density:.8e};\n")
    (constant / "turbulenceProperties").write_text(_header("dictionary", "turbulenceProperties") + "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n")
    same = "type zeroGradient;"
    (zero / "U").write_text(_field("volVectorField", "U", "[0 1 -1 0 0 0 0]", f"(0 0 {-down:.8e})", f"type fixedValue; value uniform ({along:.8e} {straight:.8e} 0);",
                                   "type pressureInletOutletVelocity; value uniform (0 0 0);", "type noSlip;"))
    (zero / "p").write_text(_field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "0", same, "type fixedValue; value uniform 0;", same))
    for name, value, wall, units in (("k", k, "kqRWallFunction", "[0 2 -2 0 0 0 0]"), ("omega", omega, "omegaWallFunction", "[0 0 -1 0 0 0 0]"), ("nut", 0.0, "nutkWallFunction", "[0 2 -1 0 0 0 0]")):
        free = "type calculated; value uniform 0;" if name == "nut" else None
        (zero / name).write_text(_field("volScalarField", name, units, f"{value:.8e}", free or f"type fixedValue; value uniform {value:.8e};", free or same, f"type {wall}; value uniform {value:.8e};"))


def solve(shape: Mouth, flow: float, density: float, viscosity: float, cell: float, across: int = 4, iterations: int = 2000, image: str = IMAGE) -> dict:
    """`flow`, m^3/s, of one pipe. Speeds in m/s averaged over the gap in columns `cell` wide, and Pa from the pipe to the foot, velocity heads counted."""
    with tempfile.TemporaryDirectory() as folder:
        case = Path(folder)
        write_case(case, shape, flow, density, viscosity, cell, across, iterations)
        command = (f"source {BASHRC}; cd /case && blockMesh > log.mesh && simpleFoam > log.solver 2>&1 && postProcess -func writeCellCentres -latestTime > log.c "
                   "&& postProcess -func writeCellVolumes -latestTime > log.v || { tail -30 log.solver log.mesh; exit 1; }")
        done = subprocess.run(["docker", "run", "--pull", "never", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/case",
                               "-v", f"{folder}:/case", "--entrypoint", "/bin/bash", image, "-c", command], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"OpenFOAM failed: {(done.stdout + done.stderr)[-2000:]}")
        log = (case / "log.solver").read_text()
        residual = max(float(re.findall(rf"Solving for {n}, Initial residual = ([\d.e+-]+)", log)[-1]) for n in ("p", "Ux", "Uy", "Uz", "k", "omega"))
        last = case / str(iterations)
        centre, velocity, volume, pressure = (_read(last / n) for n in ("C", "U", "V", "p"))
    return reduce(shape, flow, density, cell, centre, velocity, volume, pressure) | {"cells": len(volume), "largest_residual": residual}


def reduce(shape: Mouth, flow: float, density: float, cell: float, centre, velocity, volume, pressure) -> dict:
    wide, tall = shape.mouth
    size = np.hypot(np.hypot(velocity[:, 0], velocity[:, 1]), velocity[:, 2])
    x, z = np.minimum((centre[:, 0] / cell).astype(int), round(shape.pitch / cell) - 1), np.minimum((-centre[:, 2] / cell).astype(int), round(shape.depth / cell) - 1)
    place, columns = x * round(shape.depth / cell) + z, round(shape.pitch / cell) * round(shape.depth / cell)
    whole = np.bincount(place, volume, columns)
    mean = np.divide(np.bincount(place, volume * size, columns), whole, out=np.full(columns, np.nan), where=whole > 0).reshape(-1, round(shape.depth / cell))
    in_groove = np.arange(mean.shape[1]) * cell < (shape.groove_height if shape.groove else 0.0)
    near = (centre[:, 1] < centre[:, 1].min() + 1e-6) & (np.abs(centre[:, 0] - shape.pitch / 2) < wide / 2) & (centre[:, 2] < -0.03) & (centre[:, 2] > -0.03 - tall)
    foot = centre[:, 2] < -shape.depth + cell
    speed_in = flow / wide / tall / math.cos(math.radians(shape.slant))
    total = np.average(pressure[near], weights=volume[near]) + speed_in**2 / 2 - np.average(pressure[foot] + size[foot] ** 2 / 2, weights=volume[foot])
    moved = volume[foot] * -velocity[foot, 2]  # share of the flow that each cell at the foot carries down
    at_wall = centre[:, 1] > centre[:, 1].max() - 1e-6
    return {"speed": mean, "in_groove": in_groove, "loss": float(density * total), "highest_at_the_wall": float(size[at_wall].max()), "highest": float(size.max()),
            "round_the_vessel": float((moved * velocity[foot, 0]).sum() / moved.sum())}
