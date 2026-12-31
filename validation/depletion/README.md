# Depletion of the MSRE fuel salt

`generate_data.py` (needs OpenMC) writes the chain (`minor/data/chain.npz`, 3819 nuclides from
`chain_endfb71_thermal.xml`, ENDF/B-VII.1) and one-group cross sections of the MSRE model
averaged over the salt (`minor/data/msre_microxs.npz`). `run.py` (needs OpenMC) depletes the
uranium of the fuel salt at 8 MW for 200 days with `minor.species.depletion` and with OpenMC's
independent operator, with and without removal of Xe and Kr at 1e-4 1/s (`results.toml`).

The 13 nuclides compared agree to about 1e-13. This checks the solver, the chain tables, the
power normalisation and the removal. It does not check the data: both use the same cross
sections, and nothing is compared with MSRE measurements.

The first comparison differed by a factor 3.7 in Sr-90: the table loader kept only one of two
decay modes of Kr-90 that lead to Rb-90.

Limits: the helium and hydrogen made by alpha decay, (n,a) and (n,p) are not tracked; with one
step of five years the delivered energy is 6 % short (use steps of weeks); feed was not compared
with OpenMC, only its balance is tested; cross sections are fixed at the fresh-fuel spectrum; the carrier salt is not depleted
(no tritium from lithium); fission yields are thermal; the removal rate above is an example, not
a measured MSRE value.
