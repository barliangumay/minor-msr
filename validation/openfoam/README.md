# OpenFOAM in place of the internal flow solver

`minor/adapters/openfoam_flow.py` runs OpenFOAM v2412 (official OpenCFD image, through Docker,
without network) behind the interface of `solve_flow`; `solve_coupled(..., flow_solver=...)`
takes it without any other change. `compare_flow.py` writes `results.toml`; it takes about
20 minutes.

| Check | Result |
|---|---|
| CNRS step 0.1 with OpenFOAM: ux along BB' (distance, farthest code) | 6.5e-4, 1.2e-3: passes |
| CNRS step 0.1 with OpenFOAM: uy along AA' | 1.7e-3, 6.1e-3: passes |
| Largest difference from the internal solver away from the walls, 32, 64, 128 cells, m/s | 3.5e-3, 1.0e-3, 2.8e-4 |
| Coupled step 1.3 on 32 x 32 cells: reactivity difference | 0.11 pcm |
| Coupled step 1.3: hottest salt, internal and OpenFOAM | 1322.5 K, 1322.7 K |

The difference falls with the square of the cell size. At the two corners of the lid, where the
velocity jumps, the solvers differ by about 0.013 m/s at every mesh.

Limits: laminar cavity only; one body force field; each call rewrites the case, so it is far
slower than the internal solver. The MSRE channel model has no adapter.
