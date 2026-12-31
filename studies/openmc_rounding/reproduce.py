"""The rounding fault of OpenMC 0.16.0 with an external source, without transport. Writes results.toml.

    python studies/openmc_rounding/reproduce.py

Needs OpenMC and OPENMC_CHAIN_FILE, nothing of MINOR. A fluoride salt is irradiated at constant flux
while uranium is fed. The cross sections are round numbers. The system is put together the way
`openmc.deplete.pool._add_external_source` does it: the feed in one more column, a zero row, and 1 at
the end of the vector. That last element has to stay 1, which shows the fault without any reference.
U-238 has an exact answer too, because almost nothing but the feed produces it:
N(t) = N0 exp(-k t) + S (1 - exp(-k t)) / k.
"""

import os
from pathlib import Path

import numpy as np
import openmc
from openmc.deplete import Chain, ReactionRates
from openmc.deplete.cram import CRAM16, CRAM48, Cram48Solver
from scipy.sparse import csc_array, diags_array, eye_array, hstack, vstack
from scipy.sparse.linalg import splu

YEAR = 365.25 * 86400
FLUX = 3e14  # 1/cm2/s
AMOUNT = {"U235": 1e27, "U238": 4e27, "Li7": 3e29, "F19": 8e29}  # atoms
FEED = {"U235": 2e19, "U238": 8e19, "Li7": 3e20, "F19": 7e20}  # atoms/s
BARNS = {("U235", "fission"): 40.0, ("U235", "(n,gamma)"): 8.0, ("U238", "(n,gamma)"): 5.0,
         ("Pu239", "fission"): 90.0, ("Pu239", "(n,gamma)"): 45.0, ("Pu241", "fission"): 90.0,
         ("Xe135", "(n,gamma)"): 1e5, ("Sm149", "(n,gamma)"): 4e3, ("Li7", "(n,gamma)"): 0.003,
         ("F19", "(n,gamma)"): 0.001}
OTHERS = 1.0  # barn, (n,gamma) of all other nuclides
BURNT = 2.0  # years of irradiation, solved with the scaled system, before the steps compared here
STEPS = (0.02, 0.05, 0.1, 0.3, 0.5, 0.8, 2.0)  # years


def system():
    """The matrix with the feed, the vector with its last element, and the row of U-238."""
    chain = Chain.from_xml(os.environ["OPENMC_CHAIN_FILE"])
    names = [n.name for n in chain.nuclides]
    rates = ReactionRates(["1"], names, chain.reactions)
    rates[:] = 0.0
    captures = {(n.name, "(n,gamma)"): OTHERS for n in chain.nuclides
                if any(r.type == "(n,gamma)" for r in n.reactions)}
    for (nuclide, reaction), barns in (captures | BARNS).items():
        rates[0, rates.index_nuc[nuclide], rates.index_rx[reaction]] = barns * 1e-24 * FLUX
    matrix = csc_array(chain.form_matrix(rates[0], chain.fission_yields[0]))
    n0, source = np.zeros(len(names)), np.zeros((len(names), 1))
    for name, value in AMOUNT.items():
        n0[names.index(name)] = value
    for name, value in FEED.items():
        source[names.index(name), 0] = value
    whole = vstack([hstack([matrix, csc_array(source)]), csc_array((1, len(names) + 1))])
    return csc_array(whole), np.append(n0, 1.0), names.index("U238")


def scaled(A, n0, t, substeps=1):
    """CRAM48 for the same system with the last element as large as the largest amount."""
    size = n0.max()
    units, back = np.ones(len(n0)), np.ones(len(n0))
    units[-1], back[-1] = size, 1 / size
    even = csc_array(diags_array(units) @ A @ diags_array(back))
    return CRAM48(even, units * n0, t, substeps) * back


def diagonal(A, n0, t):
    """CRAM48 with the unscaled system, but the LU factorisation keeps to the diagonal pivots."""
    y, ident = n0.copy(), eye_array(len(n0), format="csc")
    for alpha, theta in zip(Cram48Solver.alpha, Cram48Solver.theta, strict=True):
        y += 2 * np.real(alpha * splu(csc_array(A * t - theta * ident), diag_pivot_thresh=0.0)
                         .solve(y.astype(complex)))
    return y * Cram48Solver.alpha0


def main():
    A, n0, at = system()
    n0 = scaled(A, n0, BURNT * YEAR)
    n0[-1] = 1.0
    loss, feed = -A[at, at], FEED["U238"]
    lines = [f'openmc_version = "{openmc.__version__}"',
             "# [U-238 over the exact amount, last element of the vector]; both have to be 1"]
    for years in STEPS:
        t = years * YEAR
        exact = n0[at] * np.exp(-loss * t) - feed * np.expm1(-loss * t) / loss
        found = {"cram48": CRAM48(A, n0, t), "cram48_10_substeps": CRAM48(A, n0, t, 10),
                 "cram16": CRAM16(A, n0, t), "cram48_diagonal_pivots": diagonal(A, n0, t),
                 "cram48_scaled": scaled(A, n0, t)}
        lines += ["", "[[step]]", f"years = {years}"]
        lines += [f"{k} = [{v[at] / exact:.6g}, {v[-1]:.6g}]" for k, v in found.items()]
    text = "\n".join(lines) + "\n"
    Path(__file__).with_name("results.toml").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
