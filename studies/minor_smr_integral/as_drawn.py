"""The layout as it was before the decisions of 31 December 2026, for the studies that led to them.

These studies import `build` and `load_choices` from here, so that running them again gives the results of the papers.
"""

from functools import lru_cache

from minor.design import integral

BEFORE = {"air": {"stacks": 3}, "tank": {"spare": 0.10}, "internals": {"rib_width": 0.25, "web_wall": 0.045, "groove_depth": 0.0, "mouth_loss": 0.0}, "vessel": {"head_wall": 0.0, "head_depth_share": 0.25, "lagging_head": 1.0, "lagging_wall": 1.0}, "guard": {"gap": 0.15}}


def load_choices() -> dict:
    choices = integral.load_choices()
    for group, values in BEFORE.items():
        choices[group] |= values
    return choices


@lru_cache
def build() -> dict:
    return integral.work_out(load_choices())
