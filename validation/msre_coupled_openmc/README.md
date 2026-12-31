# MSRE at 10 MW: OpenMC coupled with channel heating

`run.py` (needs OpenMC, about 20 minutes; `results.toml`). The graphite region of the OpenMC
model is split into 4 axial layers and an inner and outer ring, each with its own salt and
graphite temperature. OpenMC gives the power of each zone, a heat balance along each ring gives
the temperatures, and OpenMC runs again, 4 times. keff at 10 MW is the mean of the last 3.

| Quantity | OpenMC coupled | R-Z diffusion coupled |
|---|---|---|
| Reactivity lost from zero power to 10 MW | 323 ± 54 pcm | 409 pcm |

The outlet temperature, 938.1 K in both, follows from power and flow alone and compares nothing.

The two differ by 1.6 standard errors of the Monte Carlo value. Diffusion also gives stronger
temperature coefficients than OpenMC (`../msre_diffusion`), in the same direction.

Limits: 8 zones; the heat balance has no bypass and no flow redistribution; salt outside the
graphite region is at the inlet temperature, the upper head included; no precursor drift in
OpenMC (static fuel).
