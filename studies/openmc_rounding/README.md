# Rounding fault of OpenMC 0.16.0 with external source rates

Recorded on 27 December 2026. Not reported to the OpenMC project.

A depletion calculation with `add_external_source_rate` can give wrong amounts for every nuclide,
without any warning. We met it in the burnup study of MINOR-SMR: after 1.5 years OpenMC had 21 times
our U-235, and at 2.2 years its keff was 0.33.

## Cause

`openmc.deplete.pool._add_external_source` appends the feed as one more matrix column (here up to
some 1e20 atoms per second) and sets the matching last element of the vector to 1. The other elements
are amounts of up to 1e29 atoms.

CRAM solves this system with the sparse LU factorisation of SciPy (SuperLU), which picks large
entries of a column as pivots. With the feed in the matrix many pivots leave the diagonal, 119 to 165
in the salt of our study. The last row of the system only says that the last element keeps its value.
After this pivoting it no longer does, and the feed, which is proportional to that element, is wrong
by the same token.

Evidence:

- With the pivots kept on the diagonal (`diag_pivot_thresh=0`) the unscaled system gives the exact
  amount of U-238.
- With the last element scaled to the size of the others, the standard solver gives it too.
- Without cross sections (decay and feed only), or with those of a few nuclides only, the fault did
  not appear.

## When it appears

There is no safe step length. In the systems of the burnup study, each solved for its own step, the
error of U-238 was below 0.1 % up to 0.3 years, 14 % at 0.5 years and a factor of 5.5 at 0.8 years.
From the salt of the last of them, a step of 0.05 years was wrong by a factor of 12 000. Substeps made
it worse in all of them. CRAM16 was right to 0.05 % in the one of these systems we tried. It is not safe
either: in the example below its last element is 0.9986 after a step of 0.02 years. These numbers came from throwaway scripts that need the local work folder of the burnup
study; the example below needs nothing of MINOR.

## Example

    python studies/openmc_rounding/reproduce.py

It needs OpenMC 0.16.0 and `OPENMC_CHAIN_FILE` (we used the ENDF/B-VII.1 thermal chain). Cross sections
are round numbers, and the salt is first burnt for two years. Both numbers have to be 1: U-238 over
its exact amount, and the last element of the vector. From `results.toml`:

| Step | CRAM48 | CRAM48, 10 substeps | CRAM48, scaled or diagonal pivots |
|---|---|---|---|
| 0.02 years | 1.002, 1.50 | -0.72, -6622 | 1, 1 |
| 0.05 years | 0.9999, 0.994 | -11.2, -1723 | 1, 1 |
| 0.1 years | 1.0000, 0.9997 | -2.6, -220 | 1, 1 |
| 0.5 years | 1, 1 | 0.999, 0.98 | 1, 1 |

Here the short steps fail and the long ones do not, the reverse of the burnup study. The example calls
the solver directly, with the system built as in `_add_external_source`.

## What to do

- **In MINOR:** nothing more. `check.py` passes its `scaled` solver to the integrator, and MINOR's own
  depletion solver has scaled the feed from the start. Paper 5, section 3.2, was made with both.
- **In other work with 0.16.0:** pass a scaled solver (the function `scaled` in `reproduce.py`) or check
  after each step that the last element is still 1.
- **Fix in OpenMC:** set the last element to the largest amount instead of 1 and divide the source
  column by it.

## State of OpenMC

Looked up on 27 December 2026. Version 0.16.0 is the latest release. The development branch replaced
the SciPy solver on 18 December 2026 (pull request 3986) by one in C++ that factorises without
pivoting. That should remove the fault, but we have not run it. A search of the issues and pull
requests for "ExternalSourceRates" and for "CRAM" showed no report of it.

Before anything is reported, `reproduce.py` should therefore be adapted to the new solver and repeated.
If the fault is gone there, a report only helps users of 0.16.0.
