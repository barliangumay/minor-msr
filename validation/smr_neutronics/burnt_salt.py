"""Write minor/data/minor_smr_burnt_salt.toml (step 10e) from the state of the burnup study.

The state is in studies/minor_smr_burnup/work/, which git ignores: without it, run the study
first (studies/minor_smr_burnup/run.py --purge 0.1 --circuit --tag 3 long_life). Needs OpenMC and
OPENMC_CROSS_SECTIONS:

    PYTHONPATH=.:validation/smr_neutronics python validation/smr_neutronics/burnt_salt.py
"""
import pickle
from pathlib import Path

from common import design

from minor.adapters.openmc_burnup import model_of, with_salt
from minor.adapters.openmc_msre import load_spec
from minor.design.smr import assess, load_limits

rows, runs = pickle.loads(Path("studies/minor_smr_burnup/work/long_life_purge10_circuit3.pickle").read_bytes())
core = design()
limits = load_limits() | {"loop_volume": 4.8784}
volume = float(assess(core, {"power_peak": 2, "power_radial": 1.5, "fast_flux": 1e13}, limits)["salt_volume"])
model, _ = model_of(load_spec(), core)
material = with_salt(model, runs[-1]["salt"], volume, rates=runs[-1]["rates"])
densities = material.get_nuclide_atom_densities()
assert runs[-1]["year"] == 30 and rows[-1]["year"] == 30
lines = [
    "# Fuel salt of MINOR-SMR after 30 years: long-life core, 10 % of the salt replaced a year,",
    "# 4.88 m3 outside the core. From the last step of studies/minor_smr_burnup/",
    "# long_life_purge10_circuit3.toml; only nuclides that take a share of the neutrons. atom/(b cm).",
    "year = 30",
    f"study_keff = {rows[-1]['keff']:.5f}",
    f"study_keff_sigma = {rows[-1]['keff_sigma']:.5f}",
    f"salt_volume_m3 = {volume:.4f}",
    "\n[density]",
    *(f"{n} = {float(d):.8e}" for n, d in sorted(densities.items())),
]
Path("minor/data/minor_smr_burnt_salt.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:8]), len(densities))
