"""Xenon poisoning of the MSRE against ORNL-4069. Writes results.toml next to this file.

    uv run python validation/xenon_bubbles/run.py
"""

from pathlib import Path

from minor.core.fields import Field
from minor.data.reactor import load_reactor
from minor.species.xenon_bubbles import BubbleXenon

POWER = 7.5e6  # W, figures 19 to 22 of ORNL-4069
SPRAY = 0.12  # stripping efficiency of the spray ring, nominal value of ORNL-4069
HERE = Path(__file__).parent


def poison_percent(graphite_transfer: float = 1.0, **options) -> float:
    """Xe-135 absorptions per 100 U-235 absorptions."""
    module = BubbleXenon("msre", stripping_efficiency=SPRAY, **options)
    module.migration *= graphite_transfer  # 1 is the 0.08 ft/h of the reactor file
    fields = module.solve_steady({"power": Field("power", [POWER], module.mesh)})[1]
    coefficient = load_reactor("msre")["xenon_reactivity_coefficient"].value
    return float(100 * fields["xenon_reactivity"].values[0] / coefficient)


def main():
    lines = [
        "# Written by run.py. Xe-135 poison fraction in percent at 7.5 MW.",
        f"no_bubbles = {poison_percent(void_fraction=0.0):.3f}",
    ]
    for stripping in (0.1, 0.5, 1.0):
        values = [
            poison_percent(void_fraction=v, bubble_stripping=stripping)
            for v in (0.001, 0.002, 0.003)
        ]
        lines.append(
            f"stripping_{int(stripping * 100)} = [{', '.join(f'{v:.3f}' for v in values)}]"
            "  # void 0.1, 0.2, 0.3 %"
        )
    # the points of figure 21: nominal parameters, then the graphite coefficient of the report
    voids = (0.0, 0.0025, 0.005, 0.01)
    lines.append(f"figure_21 = [{', '.join(f'{poison_percent(void_fraction=v):.3f}' for v in voids)}]")
    slow = [poison_percent(void_fraction=v, graphite_transfer=0.06 / 0.08) for v in voids]
    lines.append(f"figure_21_report_graphite = [{', '.join(f'{v:.3f}' for v in slow)}]")
    (HERE / "results.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
