"""The teaching notebooks must run, and the statements they assert must hold."""

import json
import re
from pathlib import Path

import matplotlib
import pytest

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
NAMES = [
    "01-circulating-precursors",
    "02-temperature-feedback",
    "03-pump-trip",
    "04-heat-sink",
    "05-xenon",
    "06-decay-heat-and-drain",
    "07-loop-model",
]


def test_there_is_one_test_per_notebook():
    assert sorted(p.stem for p in NOTEBOOKS.glob("*.ipynb")) == NAMES


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("name", NAMES)
def test_notebook_runs_and_is_committed_without_output(name, monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.chdir(NOTEBOOKS)  # where Jupyter starts them
    cells = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    assert code and all(cell["outputs"] == [] for cell in code)
    namespace = {}
    for cell in code:
        exec(compile("".join(cell["source"]), name, "exec"), namespace)
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.mark.parametrize("name", NAMES)
def test_notebook_links_point_to_files(name):
    cells = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]
    text = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    for link in re.findall(r"\]\(([^)#]+)", text):
        assert link.startswith("http") or (NOTEBOOKS / link).is_file(), link
