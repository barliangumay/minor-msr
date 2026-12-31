# Uncertainty, sensitivity and a reduced model of the coupled MSRE

## Uncertainty and sensitivity

`run.py` (`results.toml`, about ten minutes): 200 Latin hypercube samples of eight uniform
factors on the data of the R-Z coupled model at 10 MW. Only the salt density has an uncertainty
from a source; the rest are assumed (see `run.py`), so the intervals show what those assumptions
imply, not what is known about the MSRE.

| Output | Mean | 95 % interval | Dominated by (standardised coefficient) |
|---|---|---|---|
| keff | 1.023 | 1.015 to 1.031 | production 0.73, absorption -0.72 |
| Circulation loss, pcm | 236 | 223 to 248 | delayed fraction 0.95, flow 0.23 |
| Outlet temperature, K | 938.1 | 936.4 to 940.1 | heat capacity -0.86, flow -0.51 |
| Hottest graphite, K | 978 | 972 to 985 | graphite conductance -0.93 |

The linear fits explain 98.8 % or more of the variance. The density factor acts on the flow only,
not on the cross sections, so the one sourced uncertainty has no direct effect on keff here. A first version scaled the whole removal
cross section, down-scattering included, and gave keff 0.97 to 1.13.

## Reduced model

`reduced_model.py` (`results_reduced.toml`): proper orthogonal decomposition with cubic radial
basis interpolation over power (1 to 10 MW) and pump flow (0.5 to 1): 40 points inside and the 4
corners for training; 15 other points and the middles of the edges for the error. Largest error in
any cell: 6.0e-4 of the field maximum, with 3 to 13 modes, in about 0.1 ms against 1.5 s. It
covers these two parameters only and refuses points outside their range; it does not check that
the training points fill that range. pyforce was not used (it needs dolfinx).
