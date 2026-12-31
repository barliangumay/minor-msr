"""R-Z diffusion on the tables of the simplified and of the detailed OpenMC model.

    uv run python validation/msre_diffusion/compare_detailed.py

Writes results_detailed.toml.
"""

from functools import partial
from pathlib import Path

import minor.coupling.msre as coupling
from minor.neutronics.msre_rz import load_msre_xs, msre_grid, solve_msre

HERE = Path(__file__).parent


def row(name: str) -> str:
    xs = load_msre_xs(name)
    grid = msre_grid(xs, 78, 118)
    base = solve_msre(grid, xs)
    hot = float(xs["temperature"] + xs["step"])
    fuel, graphite = (
        (1 / base.k - 1 / solve_msre(grid, xs, **kwargs).k) / xs["step"]
        for kwargs in ({"fuel_temperature": hot}, {"graphite_temperature": hot})
    )
    coupling.load_msre_xs = partial(load_msre_xs, name)  # the coupled solver reads its own table
    zero, full = (coupling.solve_msre_coupled(power=p) for p in (0.0, 1e7))
    return (
        f"\n[{name}]\nkeff_diffusion = {base.k:.5f}\nkeff_openmc = {float(xs['base_keff']):.5f}\n"
        f"fuel_temperature_coefficient_per_K = {fuel:.4g}\n"
        f"graphite_temperature_coefficient_per_K = {graphite:.4g}\n"
        f"power_defect_10MW_pcm = {(1 / full.k - 1 / zero.k) * 1e5:.1f}"
    )


def main():
    text = "# Written by compare_detailed.py.\n" + row("msre_xs") + "\n" + row("msre_xs_detailed") + "\n"
    (HERE / "results_detailed.toml").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
