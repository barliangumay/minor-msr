"""Reactivity when the graphite slides sideways in an earthquake until it nearly touches the vessel. Writes slide.toml. OpenMC.

    PYTHONPATH=. python -W ignore studies/minor_smr_integral/slide.py      about an hour with THREADS=5; runs in slide.toml are kept

Fresh salt, no rods. Target S1: docs/design/design-review.md, twenty-fifth round.
"""

import math
import os
import sys
import tempfile
import tomllib
from pathlib import Path

import openmc

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from surroundings import WARM, model  # noqa: E402

from minor.design.integral import build  # noqa: E402

THREADS, LEFT, SEEDS = int(os.environ.get("THREADS", "6")), 0.01, range(1, 9)  # cm that stay open; independent runs of each case


def keff(aside: float, seed: int) -> tuple[float, float]:
    whole = model(WARM, around=True, layer=build()["size"]["layer"], particles=40000, batches=240, inactive=40, seed=seed, aside=aside)
    whole.tallies, whole.settings.photon_transport = openmc.Tallies(), False
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(whole.run(cwd=folder, output=False, threads=THREADS)) as state:
        return state.keff.n, state.keff.s


def main():
    size = build()["size"]
    gap = 100 * (size["inner"] - size["reflector"])
    out = HERE / "slide.toml"
    kept = tomllib.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    lines, mean = ["# Written by slide.py. pcm, cm."], {}
    for name, aside in (("middle", 0.0), ("aside", gap - LEFT)):
        old, found = kept.get(name, {}), []
        for seed in SEEDS:
            found.append((old[f"keff_{seed}"], old[f"keff_{seed}_error"]) if f"keff_{seed}" in old else keff(aside, seed))
            print(name, seed, found[-1], flush=True)
        weights = [1 / s**2 for _, s in found]
        mean[name] = sum(k * w for (k, _), w in zip(found, weights, strict=True)) / sum(weights), 1 / math.sqrt(sum(weights))
        lines += [f"\n[{name}]", f"moved = {aside:.4g}", *(f"keff_{i} = {k:.5f}\nkeff_{i}_error = {s:.5f}" for i, (k, s) in enumerate(found, 1)), f"keff = {mean[name][0]:.5f}", f"error = {mean[name][1]:.5f}"]
    change = 1e5 * (1 / mean["middle"][0] - 1 / mean["aside"][0])
    error = 1e5 * math.hypot(*(s / k**2 for k, s in mean.values()))
    lines += ["\n[change]", f"reactivity = {change:.3g}", f"error = {error:.2g}", f"two_errors_up = {abs(change) + 2 * error:.3g}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
