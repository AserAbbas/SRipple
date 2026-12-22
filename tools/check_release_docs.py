"""Check the offline guide, wheel and source archive from the same checkout."""

import json
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "CITATION.bib", "CITATION.cff",
    "examples/synthetic_simulation.ipynb", "examples/wavefield_decomposition.ipynb",
    "verification/SRipple-waveforms.pdf", "verification/waveform-differences.csv",
    "verification/land-id.png", "verification/land-nd.png",
    "verification/seabed-soft.png", "verification/seabed-stiff.png", "verification/seabed-id.png",
)


def check_version(site, version):
    for name in ("examples/synthetic_simulation.ipynb", "examples/wavefield_decomposition.ipynb"):
        notebook = json.loads((site / name).read_text(encoding="utf-8"))
        cells = "\n".join("".join(c["source"]) for c in notebook["cells"])
        if f"sripple=={version}" not in cells or f'!= "{version}"' not in cells:
            raise ValueError(f"Check {name} against SRipple {version}")
    for name in ("index.html", "docs/Preview.html", "docs/Decomposition-preview.html",
                 "CITATION.cff", "CITATION.bib"):
        if version not in (site / name).read_text(encoding="utf-8"):
            raise ValueError(f"Missing version {version} in {name}")


def main(site, dist):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    check_version(site, version)
    page = "verification/WAVEFORMS.html"
    if page not in (site / "index.html").read_text(encoding="utf-8"):
        raise ValueError("Missing link to the waveform comparisons")
    html = (site / page).read_text(encoding="utf-8")
    for name in FILES:
        if (site / name).read_bytes() != (ROOT / name).read_bytes():
            raise ValueError(f"Guide copy differs from {name}")
        if name.startswith("verification/") and Path(name).name not in html:
            raise ValueError(f"Missing comparison link to {name}")

    wheel, = dist.glob("*.whl")
    archive, = dist.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as whl, tarfile.open(archive) as src:
        for name in (*FILES, "verification/WAVEFORMS.md"):
            expected = (ROOT / name).read_bytes()
            item, = (p for p in whl.namelist() if p.endswith("/share/sripple/" + name))
            if whl.read(item) != expected:
                raise ValueError(f"Wheel copy differs from {name}")
            entry, = (p for p in src.getnames() if p.partition("/")[2] == name)
            if src.extractfile(entry).read() != expected:
                raise ValueError(f"Source archive copy differs from {name}")
    print(f"Verified guide, wheel and source archive for SRipple {version}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
