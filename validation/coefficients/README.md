# Coefficients for L0 and L1 from the L2 solution

`uv run python -m minor.coupling.coefficients` computes them on 78 x 118 cells and writes
`minor/data/reactors/msre_l2.toml`, the MSRE reactor file with the two temperature coefficients
replaced, and the generation time, delayed fractions and decay constants. L0 and L1 run with it unchanged (`reactor = "msre_l2"`).

| Quantity | From L2 | Design report (ORNL-TM-730) |
|---|---|---|
| Fuel temperature coefficient, 1e-5/K | -7.76 | -5.90 |
| Graphite temperature coefficient, 1e-5/K | -5.44 | -6.62 |
| Fission share: core | 0.861 | 0.891 |
| upper plenum | 0.073 | 0.056 |
| downcomer | 0.033 | 0.029 |
| lower plenum | 0.033 | 0.024 |

The OpenMC model behind the cross sections gives -7.10 and -5.14 (five seeds, detailed model); the report's split
between fuel and graphite differs from both. The plenum shares follow the modelled head geometry.

| Quantity | From L2 | OpenMC (five seeds) | ORNL-TM-730 |
|---|---|---|---|
| Generation time, microseconds | 267 | 272 | 240 |
| Effective delayed fraction, pcm | 676 | 681 | 666 |

Generation time and effective fractions are weighted with the adjoint flux of the R-Z model
(static fuel). Not written: the fission shares into the L1 loop file.
