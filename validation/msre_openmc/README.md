# MSRE first criticality, OpenMC

Simplified model (`minor/adapters/openmc_msre.py`) against the benchmark evaluation by Fratoni, Shen, Ilas and Powers, <https://www.osti.gov/servlets/purl/1617123>. Numbers from the run are in `results.toml`.

## How to run

OpenMC is not on PyPI. It was installed with micromamba from conda-forge:

```sh
micromamba create -n openmc -c conda-forge 'openmc=0.16.0=*nompi*' python=3.13
```

Download the ENDF/B-VII.1 HDF5 library from <https://openmc.org/data/> (1.6 GB download, 5.9 GB unpacked), then:

```sh
micromamba activate openmc
export OPENMC_CROSS_SECTIONS=/path/to/endfb-vii.1-hdf5/cross_sections.xml
PYTHONPATH=. python validation/msre_openmc/run.py
```

`detailed.py` runs the detailed model in the same way. The run of `run.py` repeats every case over five seeds and takes about 45 minutes on a 10-core Apple Silicon laptop.

## Results

Mean of five seeds, with the standard error between seeds.

| Quantity | MINOR | Reference | Status |
|---|---|---|---|
| keff, simplified model | 1.0451 ± 0.0003 | 1.02132 (Serpent, detailed model); experiment 1.000 | **not reproduced** |
| keff, detailed model | 1.0274 ± 0.0004 | 1.02132 (Serpent) | 0.6 % above Serpent, 2.7 % above experiment |
| Fuel temperature coefficient, 1e-5/K | -6.8 ± 0.3 | -8.5 ± 1.3 measured; -7.7 ± 0.3 Serpent | within 1.3 sigma of the measurement |
| Graphite temperature coefficient, 1e-5/K | -4.5 ± 0.5 | not reported separately | |
| Isothermal coefficient, 1e-5/K | -11.3 ± 0.7 | -13.4 ± 1.5 measured; -12.5 ± 0.2 Serpent | within 1.3 sigma of the measurement, 16 % weaker |
| Effective delayed neutron fraction, pcm | 681 ± 6 | 666 (ORNL-TM-730) | 2 % higher |
| Generation time, s | 2.72e-4 | 2.4e-4 (ORNL-TM-730), 2.6e-4 (ORNL, initial critical) | |

Reference coefficients are converted from the report values per degree Fahrenheit (tables 4.15 and 4.16). The fuel reference uses a ±50 K step, MINOR a +100 K step.

`coefficients_detailed.py` (`results_coefficients_detailed.toml`, about 25 to 40 minutes) repeats the
coefficients on the detailed model, five seeds per state:

| Quantity, 1e-5/K | Detailed model | Measured |
|---|---|---|
| Fuel temperature coefficient | -7.10 ± 0.19 | -8.5 ± 1.3 |
| Graphite temperature coefficient | -5.14 ± 0.12 | |
| Isothermal coefficient | -12.24 ± 0.31 | -13.4 ± 1.5 |

keff is 1.0276 ± 0.0001.

## Monte Carlo uncertainty

OpenMC's standard deviation for a single run ignores the correlation between batches. Between seeds, keff and the graphite coefficient scatter about 1.6 times more than one run reports. A single run gave -8.4e-5/K for the fuel coefficient where the five-seed mean is -6.8e-5/K. Quote results from repeated seeds only.

## The keff gap

The simplified model is 2.4 % above the detailed Serpent model of the benchmark. The Serpent model
is itself 2.1 % above the experiment, and the evaluation notes that calculations of graphite
reactors are often 1 to 2 % high, so experiment is not the fair target for a model built from the
same data.

`detailed.py` (`results_detailed.toml`, about 8 minutes) adds what the simplified one leaves out.
Single runs of 10,000 particles, standard deviation about 0.001:

| Model | keff |
|---|---|
| Simplified | 1.044 |
| with the sample basket in place of solid graphite | 1.031 |
| with the thermal shield | 1.049 |
| with both | 1.038 |
| with both and the minor elements of INOR-8 | 1.029 |
| the last, five seeds of 20,000 particles | **1.0274 ± 0.0004** |

- **Basket:** the fourth position holds INOR-8 rods and graphite bars, not solid graphite. The
  report gives +1.62 % for leaving it out; here it is 1.3 %.
- **Shield:** steel and water return neutrons. The report gives -0.89 % for leaving it out; here
  0.5 to 0.7 %.
- **Minor elements:** the simplified model has Ni, Mo, Cr and Fe only. INOR-8 also has up to 0.01 %
  boron and 1 % manganese, which absorb. The clue was in the report: its keff is 3.8 times as
  sensitive to capture in B-10 as this model's rate of capture there, against about 1.5 for other
  absorbers. So its model had boron that this one lacked.

The report's effects for flat heads (+0.24 %) and no distributor (-0.10 %) still apply, so this
model is expected near 1.0227. The remaining **0.5 % is unexplained**, down from 1.5 %.

What is assumed:

- The minor elements are at the **largest amounts the specification allows** (report, table 2.3); the
  amounts in the reference model are not printed. With less boron keff would be higher. Leaving
  them out gives 1.038, so this assumption carries 0.9 %.
- The plate area in the basket, the distance of the shield above and below the vessel and the
  vermiculite in it are estimates.

None of these was adjusted to improve the agreement. The coefficients, delayed neutrons and cross
sections used elsewhere in MINOR come from the simplified model.

What else was checked, on the simplified model:

| Check | Outcome |
|---|---|
| Three INOR-8 rod thimbles added | 1.077 to 1.046 |
| Lattice, thimble positions, channel orientation against the report figures | match |
| Atom densities of U-235, Li-6 and boron; graphite volume (2.00 m³) | match |
| Graphite thermal scattering temperature | -6 pcm/K here, -5.4 pcm/K in the report |
| Lower head with 15 % INOR-8 instead of 9.2 % | -0.32 % |

The lower head value of 15 % comes from a CAD model of the plant (Frontiers in Nuclear Engineering
2024, <https://www.frontiersin.org/articles/10.3389/fnuen.2024.1385478/full>), whose keff is 1.00872.
The same study reports that the benchmark specification does not contain enough detail to rebuild
the Serpent reference. The model here keeps the benchmark's 9.2 %. Still unmodelled: the horizontal
graphite lattice and stringer dowels, pointed stringer tops and the centring bridge.
