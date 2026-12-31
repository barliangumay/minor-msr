"""OpenFOAM (v2412) behind the interface of `minor.thermal.cavity_flow.solve_flow`.

Runs in the official OpenCFD container through Docker, without network, on a temporary case
folder. `openfoam()` starts one container and gives the solver:

    with openfoam() as flow_solver:
        solve_coupled(grid, data, power, lid_velocity, flow_solver=flow_solver)

Steady flow is simpleFoam, a time step pimpleFoam with implicit Euler. The body force is a coded
fvOptions source, which OpenFOAM compiles on the first run. The face velocities returned are
OpenFOAM's face fluxes, so they are conservative.
"""

import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minor.core.grid import Grid
from minor.thermal.cavity_flow import Flow

IMAGE = "opencfd/openfoam-default:2412"
BASHRC = "/usr/lib/openfoam/openfoam2412/etc/bashrc"


@dataclass(frozen=True)
class FoamFlow(Flow):
    cells: np.ndarray  # (ny, nx, 2), cell-centred velocity, the start of a later step


def _header(kind: str, name: str) -> str:
    return f"FoamFile {{ version 2.0; format ascii; class {kind}; object {name}; }}\n"


def _vectors(values: np.ndarray) -> str:
    rows = "\n".join(f"({u:.12g} {v:.12g} 0)" for u, v in values.reshape(-1, 2))
    return f"nonuniform List<vector> {values.size // 2}\n(\n{rows}\n)"


def _scalars(values: np.ndarray) -> str:
    rows = "\n".join(f"{v:.12g}" for v in values.ravel())
    return f"nonuniform List<scalar> {values.size}\n(\n{rows}\n)"


def _read(path: Path) -> np.ndarray:
    """The internal field of an ascii OpenFOAM file, as a flat array or (n, 3)."""
    text = path.read_text()
    uniform = re.search(r"internalField\s+uniform\s+(\([^)]*\)|\S+);", text)
    if uniform:  # one value for all cells: (1,) for a scalar, (1, 3) for a vector
        values = np.array(uniform[1].strip("()").split(), dtype=float)
        return values[None] if uniform[1].startswith("(") else values
    start = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*\n?(\d+)\s*\n?\(", text)
    count = int(start[2])
    body = text[start.end() :]
    if start[1] == "scalar":
        return np.array(body[: body.index(")")].split(), dtype=float)[:count]
    rows = re.findall(r"\(([^()]*)\)", body)[:count]
    return np.array([row.split() for row in rows], dtype=float)


def _control(application: str, end, step) -> str:
    return _header("dictionary", "controlDict") + f"""
application {application}; startFrom startTime; startTime 0; stopAt endTime; endTime {end};
deltaT {step}; writeControl timeStep; writeInterval 1; purgeWrite 1; writeFormat ascii;
writePrecision 12; timeFormat general; runTimeModifiable false;
functions {{}}
"""


FORCE = _header("dictionary", "fvOptions") + """
bodyForce
{
    type            vectorCodedSource;
    selectionMode   all;
    fields          (U);
    name            bodyForce;
    codeInclude #{ #};
    codeCorrect #{ #};
    codeConstrain #{ #};
    codeAddSup
    #{
        const volVectorField force
        (
            IOobject("bodyForce", mesh().time().constant(), mesh(), IOobject::MUST_READ,
                     IOobject::NO_WRITE, false),
            mesh()
        );
        eqn.source() -= force.primitiveField() * mesh().V();
    #};
}
"""


def _write_case(case: Path, grid: Grid, viscosity, lid, force, initial, dt):
    for folder in ("0", "constant", "system"):
        (case / folder).mkdir(exist_ok=True)
    w, h, nx, ny = grid.width, grid.height, grid.nx, grid.ny
    system, constant, zero = case / "system", case / "constant", case / "0"
    (system / "blockMeshDict").write_text(_header("dictionary", "blockMeshDict") + f"""
scale 1;
vertices ((0 0 0) ({w} 0 0) ({w} {h} 0) (0 {h} 0) (0 0 1) ({w} 0 1) ({w} {h} 1) (0 {h} 1));
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1));
boundary
(
    lid {{ type wall; faces ((3 7 6 2)); }}
    walls {{ type wall; faces ((0 4 7 3) (2 6 5 1) (1 5 4 0)); }}
    sides {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
""")
    transient = dt is not None
    application = "pimpleFoam" if transient else "simpleFoam"
    (system / "controlDict").write_text(
        _control(application, dt if transient else 5000, dt if transient else 1)
    )
    (system / "fvSchemes").write_text(_header("dictionary", "fvSchemes") + f"""
ddtSchemes {{ default {"Euler" if transient else "steadyState"}; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear orthogonal; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default orthogonal; }}
""")
    solvers = """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0.01; }
    pFinal { $p; relTol 0; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.01; }
    UFinal { $U; relTol 0; }
}
"""
    algorithm = """
PIMPLE
{
    nOuterCorrectors 100; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0;
    residualControl { U { tolerance 1e-9; relTol 0; } }
}
relaxationFactors { equations { U 0.9; UFinal 1; } }
""" if transient else """
SIMPLE
{
    consistent yes; pRefCell 0; pRefValue 0; residualControl { U 1e-10; p 1e-10; }
}
relaxationFactors { equations { U 0.9; } }
"""
    (system / "fvSolution").write_text(_header("dictionary", "fvSolution") + solvers + algorithm)
    (constant / "transportProperties").write_text(
        _header("dictionary", "transportProperties")
        + f"transportModel Newtonian; nu {viscosity};\n"
    )
    (constant / "turbulenceProperties").write_text(
        _header("dictionary", "turbulenceProperties") + "simulationType laminar;\n"
    )
    start = "uniform (0 0 0)" if initial is None else _vectors(initial)
    (zero / "U").write_text(_header("volVectorField", "U") + f"""
dimensions [0 1 -1 0 0 0 0];
internalField {start};
boundaryField
{{
    lid {{ type fixedValue; value uniform ({lid} 0 0); }}
    walls {{ type noSlip; }}
    sides {{ type empty; }}
}}
""")
    (zero / "p").write_text(_header("volScalarField", "p") + """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField { lid { type zeroGradient; } walls { type zeroGradient; } sides { type empty; } }
""")
    fx, fy = (np.zeros(grid.shape),) * 2 if force is None else force
    both = np.stack([fx, fy], axis=-1)
    (constant / "bodyForce").write_text(_header("volVectorField", "bodyForce") + f"""
dimensions [0 1 -2 0 0 0 0];
internalField {_vectors(both)};
boundaryField
{{
    lid {{ type zeroGradient; }}
    walls {{ type zeroGradient; }}
    sides {{ type empty; }}
}}
""")
    (system / "fvOptions").write_text(FORCE)
    return application


def _fields(grid: Grid, folder: Path, iterations: int) -> FoamFlow:
    nx, ny = grid.nx, grid.ny
    cells = np.broadcast_to(_read(folder / "U"), (nx * ny, 3))[:, :2].reshape(ny, nx, 2)
    pressure = np.broadcast_to(_read(folder / "p"), (nx * ny,)).reshape(ny, nx)
    phi = _read(folder / "phi")
    # internal faces are listed by their owner cell: the face to the right, then the one above
    u, v = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    faces = iter(np.broadcast_to(phi, (ny * (nx - 1) + (ny - 1) * nx,)))
    for j in range(ny):
        for i in range(nx):
            if i < nx - 1:
                u[j, i + 1] = next(faces) / grid.dy  # depth 1 m
            if j < ny - 1:
                v[j + 1, i] = next(faces) / grid.dx
    return FoamFlow(u, v, pressure - pressure.mean(), iterations, cells.copy())


@contextmanager
def openfoam(image: str = IMAGE):
    """A flow solver backed by one container, removed on exit."""
    with tempfile.TemporaryDirectory() as folder:
        case = Path(folder)
        started = subprocess.run(
            ["docker", "run", "--pull", "never", "-d", "--rm", "--network", "none",
             "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/case",
             "-v", f"{folder}:/case", "--entrypoint", "/bin/sleep", image, "86400"],
            capture_output=True, text=True,
        )
        if started.returncode:
            raise RuntimeError(
                f"cannot start {image} (fetch it first with `docker pull`): {started.stderr}"
            )
        container = started.stdout.strip()

        def run(command: str) -> str:
            done = subprocess.run(
                ["docker", "exec", container, "bash", "-c",
                 f"source {BASHRC}; cd /case && {command}"],
                capture_output=True, text=True,
            )
            if done.returncode:
                raise RuntimeError(f"OpenFOAM failed: {(done.stdout + done.stderr)[-1500:]}")
            return done.stdout

        def flow_solver(
            grid: Grid, viscosity: float, lid_velocity: float, force=None,
            initial: Flow | None = None, dt: float | None = None,
        ) -> FoamFlow:
            if not viscosity > 0:
                raise ValueError(f"viscosity must be > 0 m^2/s, got {viscosity}")
            if not (np.isfinite(lid_velocity) and (force is None or np.isfinite(force).all())):
                raise ValueError("lid velocity and force must be finite")
            if dt is not None and (initial is None or not dt > 0):
                raise ValueError(f"a time step needs dt > 0 and an initial flow, got dt = {dt}")
            start = None
            if initial is not None:
                start = getattr(initial, "cells", None)
                if start is None:  # a flow of the internal solver: face values to the centres
                    start = np.stack([
                        (initial.u[:, 1:] + initial.u[:, :-1]) / 2,
                        (initial.v[1:] + initial.v[:-1]) / 2,
                    ], axis=-1)
            run("rm -rf 0 constant system [1-9]* 0.*")
            application = _write_case(case, grid, viscosity, lid_velocity, force, start, dt)
            run("blockMesh > log.mesh")
            # no `;` here: a failing solver must give a failing exit code
            run(f"{application} > log.solver 2>&1 || {{ tail -30 log.solver; exit 1; }}")
            log = (case / "log.solver").read_text()
            if dt is None:
                done = re.search(r"SIMPLE solution converged in (\d+) iterations", log)
                if not done:
                    raise RuntimeError("OpenFOAM did not converge in 5000 iterations")
                iterations = int(done[1])
            else:
                iterations = len(re.findall(r"PIMPLE: iteration", log)) or 1
                if "PIMPLE: converged" not in log:
                    raise RuntimeError("OpenFOAM did not converge in the time step")
            times = [p for p in case.iterdir() if re.fullmatch(r"[0-9.e+-]+", p.name)]
            return _fields(grid, max(times, key=lambda p: float(p.name)), iterations)

        try:
            yield flow_solver
        finally:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
