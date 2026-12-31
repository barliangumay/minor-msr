"""The three cores of cores.toml fresh in OpenMC, five seeds each. Writes verified.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/verify.py

Needs OpenMC and OPENMC_CROSS_SECTIONS, see validation/msre_openmc/README.md.
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "minor_smr_optimisation"))
import verify  # noqa: E402

if __name__ == "__main__":
    # the same runs and summary, on the cores of this folder
    verify.HERE, verify.results = HERE, "cores.toml"
    verify.main()
