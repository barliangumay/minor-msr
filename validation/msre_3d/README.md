# MSRE diffusion in three dimensions

`run.py` solves the MSRE on X-Y-Z with the same 8-group cross sections as
`../msre_diffusion` and compares with R-Z (`results.toml`). It takes a few minutes.

| Cells | keff | Difference from fine R-Z (1.0270) | Power, rms difference (mean 1) |
|---|---|---|---|
| 32 x 32 x 40 | 1.0256 | -0.13 % | 0.036 |
| 48 x 48 x 60 | 1.0233 | -0.36 % | 0.044 |
| 64 x 64 x 80 | 1.0257 | -0.12 % | 0.031 |

Against R-Z with the same spacing (the one the power is compared with) keff differs by +0.43 %,
-0.79 % and -0.12 %.

The staircase has a side surface 4/pi times that of the cylinder on any mesh, so its vacuum
leakage does not converge to the round one. For a bare one-group cylinder of 0.3 m radius this is
about -500 pcm. The MSRE has a thick salt annulus and little leakage; the effect on it was not
isolated.

The averaged 3D results are consistent with L2 to a few tenths of a percent. keff does not fall
monotonically with the mesh: the vessel wall, core can and annulus are thinner than the cells,
and how the staircase cuts them changes from mesh to mesh. No convergence order is claimed.

The 3D model adds no physics over R-Z: the rod thimbles are still smeared into a central ring,
because the cross sections are tallied that way. Placing them needs tallies per thimble.
