"""The pump tests with precursors on the R-Z grid. Writes results_rz.toml.

    uv run python validation/msre_pump/run_rz.py
"""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from minor.coupling.msre_pump import PumpModel, transient

HERE = Path(__file__).parent
DATA = tomllib.loads((HERE.parents[1] / "minor/data/benchmarks/msre_pump.toml").read_text())
VARIANTS = {
    "": ((39, 59), {}),
    "finer_grid": ((52, 78), {}),
    "half_time_step": ((39, 59), {"dt": 0.05}),
    "flow_1_s_later": ((39, 59), {"delay": 1.0}),
    "flow_2_s_later": ((39, 59), {"delay": 2.0}),
}


def case(job):
    label, name = job
    cells, options = VARIANTS[label]
    computed = transient(PumpModel(*cells), DATA[name], **options) * 1e5
    difference = computed - np.array(DATA[name]["reactivity"]) * 1e5
    return float(np.mean(np.abs(difference))), float(np.mean(difference)), computed


def main():
    jobs = [(label, name) for label in VARIANTS for name in ("startup", "coastdown")]
    with ProcessPoolExecutor(6) as pool:
        found = dict(zip(jobs, pool.map(case, jobs), strict=True))
    lines = ["# Written by run_rz.py. Mean absolute difference from the benchmark, pcm."]
    for label in VARIANTS:
        head = f"{label}." if label else ""
        for index, key in enumerate(("mean_error_pcm", "bias_pcm")):
            lines.append(f"\n[{head}{key}]")
            lines += [f"{n} = {found[label, n][index]:.2f}" for n in ("startup", "coastdown")]
    lines.append("\n[computed_pcm]  # every fourth measured time")
    for name in ("startup", "coastdown"):
        values = ", ".join(f"{v:.1f}" for v in found["", name][2][::4])
        lines.append(f"{name} = [{values}]")
    text = "\n".join(lines) + "\n"
    (HERE / "results_rz.toml").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
