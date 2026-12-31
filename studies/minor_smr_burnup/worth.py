"""What added fuel does to keff in OpenMC. Writes worth.toml.

    PYTHONPATH=. python studies/minor_smr_burnup/worth.py compact 2.2

Takes the salt that run.py had at that year, adds feed melt at once (in shares of the uranium
there) and removes as much mixed salt, and runs OpenMC for each. No burnup and no two-group
balance is involved, so this tests whether the feed or the method of run.py runs out.
"""

import pickle
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
ADDED = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
SIZE = {"particles": 10000, "batches": 110, "inactive": 30}
NAMES = ("salt_fraction", "diameter", "pitch", "enrichment")


def with_feed(salt: dict, added: float) -> dict:
    """The salt with this share of its uranium added as feed, at the same volume."""
    from minor.design.burnup import AVOGADRO, FEED_ISOTOPE, by_element, fuel_data, salt_volume

    data = fuel_data()
    molar, e = data["molar_volume"](911.0), data["feed_enrichment"]
    light = e / (e + (1 - e) * FEED_ISOTOPE)
    lithium = 1 / data["feed_uranium_fraction"] - 1
    atoms = added * by_element(salt)["U"]
    room = atoms * (molar["UF4"] + lithium * molar["LiF"]) * 1e-6 / AVOGADRO
    left = 1 / (1 + room / salt_volume(salt, 911.0))  # mixed, then thinned to the old volume
    feed = {"U235": light, "U238": 1 - light, "Li7": lithium, "F19": 4 + lithium}
    return {n: left * (salt.get(n, 0.0) + atoms * feed.get(n, 0.0)) for n in salt.keys() | feed}


def one(name: str, year: float, added: float) -> tuple[float, float, float]:
    import openmc

    from minor.adapters.openmc_burnup import model_of, with_salt
    from minor.adapters.openmc_msre import load_spec
    from minor.design.burnup import keff

    design = tomllib.loads((HERE / "cores.toml").read_text(encoding="utf-8"))["design"][name]
    _, runs = pickle.loads((HERE / "work" / f"{name}.pickle").read_bytes())
    run = next(r for r in runs if r["year"] == year)
    salt = with_feed(run["salt"], added)
    model, _ = model_of(load_spec(), {n: design[n] for n in NAMES}, seed=900, **SIZE)
    with_salt(model, salt, design["salt_volume"], rates=run["rates"])
    with tempfile.TemporaryDirectory() as folder, openmc.StatePoint(
        model.run(cwd=folder, output=False, threads=3)
    ) as result:
        k = result.keff
    return k.nominal_value, k.std_dev, float(keff(salt, run["rates"]))


def main():
    name, year = sys.argv[1], float(sys.argv[2])
    path = HERE / "worth.toml"
    text = path.read_text(encoding="utf-8") if path.exists() else (
        "# Written by worth.py. added: uranium of the feed over uranium in the salt; two_group: keff\n"
        "# by the balance that run.py uses.\n")
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 1) as pool:
        for added, (k, sigma, guess) in zip(
            ADDED, pool.map(one, [name] * len(ADDED), [year] * len(ADDED), ADDED), strict=True
        ):
            text += (f'\n[[case]]\ncore = "{name}"\nyear = {year}\nadded = {added}\n'
                     f"keff = [{k:.5f}, {sigma:.2g}]\ntwo_group = {guess:.5f}\n")
            print(name, year, added, f"{k:.5f} {sigma:.5f} two-group {guess:.5f}", flush=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
