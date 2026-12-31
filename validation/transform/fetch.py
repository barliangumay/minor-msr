"""Get TRANSFORM and the Modelica Standard Library and build the Docker image that runs them.

    python validation/transform/fetch.py

Reads single files from raw.githubusercontent.com along the package.order files of each library and
writes them to one archive: TRANSFORM has files whose names differ only in capitals, which a Mac
disk cannot hold. About two minutes; 1.1 GB for the image.
"""

import io
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import quote

from minor.adapters.transform import BASE, IMAGE

RAW = "https://raw.githubusercontent.com"
LIBRARIES = {
    "transform": ("WyrdLab/TRANSFORM-Library", "v1.3.0", ["TRANSFORM"], ["LICENSE.txt"]),
    "msl": ("modelica/ModelicaStandardLibrary", "v4.1.0", ["Modelica", "ModelicaServices"],
            ["Complex.mo", "LICENSE"]),
}


def get(address: str) -> bytes | None:
    """None if there is no such file."""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{RAW}/{quote(address)}", timeout=15) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except OSError:
            time.sleep(1 + attempt)
    raise RuntimeError(f"no answer for {address}")


def library(repository: str, version: str, packages: list[str], single: list[str]) -> dict[str, bytes]:
    base, files = f"{repository}/{version}", {}

    def folder(path):
        """What the folder contains, by name."""
        package = get(f"{base}/{path}/package.mo")
        if package is None:
            return []  # defined inside the package.mo above it
        files[f"{path}/package.mo"] = package
        order = get(f"{base}/{path}/package.order")
        if order is None:
            return []
        files[f"{path}/package.order"] = order
        return [f"{path}/{n.strip()}" for n in order.decode("utf-8-sig").splitlines() if n.strip()]

    def entry(path):
        text = get(f"{base}/{path}.mo")
        if text is None:
            return folder(path)
        files[f"{path}.mo"] = text
        return []

    with ThreadPoolExecutor(32) as pool:
        waiting = {pool.submit(folder, p) for p in packages}
        while waiting:
            done, waiting = wait(waiting, return_when=FIRST_COMPLETED)
            waiting |= {pool.submit(entry, p) for d in done for p in d.result()}
    for name in single:
        files[name] = get(f"{base}/{name}")
    if any(not files.get(f"{p}/package.mo") for p in packages) or None in files.values():
        raise RuntimeError(f"{repository} {version} is incomplete")
    return files


def main():
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(Path(folder) / "libraries.tar", "w") as archive:
            for name, source in LIBRARIES.items():
                files = library(*source)
                print(name, source[1], len(files), "files", flush=True)
                for path, data in sorted(files.items()):
                    info = tarfile.TarInfo(f"{name}/{path}")
                    info.size, info.mode = len(data), 0o644
                    archive.addfile(info, io.BytesIO(data))
        (Path(folder) / "Dockerfile").write_text(f"FROM {BASE}\nADD libraries.tar /modelica/\n")
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, folder], check=True)


if __name__ == "__main__":
    main()
