"""Build the online user guide from the same files shipped with SRipple."""
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from mkdocs.commands.build import build
from mkdocs.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def stage(source):
    for folder in ["docs/brand", "examples", "verification/waveform_examples"]:
        (source / folder).mkdir(parents=True, exist_ok=True)
    for name in [
        "CHANGELOG.md", "DEPTH.md", "docs/DECOMPOSITION.md", "verification/DEPTH_CHECKS.md",
        "examples/wavefield_decomposition.ipynb", "DAMPING_MODELS.md", "RADIAL_SOURCE.md", "METHODS.md", "WAVEFORM_EXPORT.md",
        "LICENSE.txt", "CITATION.cff", "CITATION.bib", "examples/synthetic_simulation.ipynb",
        "verification/WAVEFORMS.md", "verification/SRipple-waveforms.pdf",
        "verification/waveform-differences.csv", "verification/land-nd.png", "verification/land-id.png",
        "verification/seabed-soft.png", "verification/seabed-stiff.png", "verification/seabed-id.png",
        "verification/compare_material_laws.py", "verification/damping_models.csv",
        "verification/damping_models.png", "docs/Preview.html", "docs/Decomposition-preview.html", "docs/LOVE_AND_TRANSVERSE.md",
        "docs/NOTEBOOK_FUNCTIONS.md", "docs/SIMULATION_NOTES.md",
        "verification/waveform_examples/group_00_vertical_displacement.csv",
        "docs/brand/sripple-icon.svg", "docs/brand/sripple.svg",
        "docs/brand/dong-thickness.png", "docs/brand/scholte-check.png", "docs/brand/seabed-components.png", "docs/brand/depth.png", "docs/brand/wavefield.png",
    ]:
        shutil.copyfile(ROOT / name, source / name)

    intro = (ROOT / "docs/PYPI.md").read_text(encoding="utf-8")
    intro = intro.replace("# SRipple\n", "# ![SRipple](docs/brand/sripple.svg){ width=320 }\n", 1)
    intro = intro.replace(
        "## Install and run the notebook",
        "[Simulation preview](docs/Preview.html) · [Decomposition preview](docs/Decomposition-preview.html) · "
        "[Set up a model](docs/index.md) · [Methods and references](METHODS.md)\n\n"
        "## Install and run the notebook",
    )
    intro = intro.replace("`DEPTH.md`", "[DEPTH.md](DEPTH.md)").replace(
        "`docs/DECOMPOSITION.md`", "[decomposition guide](docs/DECOMPOSITION.md)"
    ).replace("`METHODS.md`", "[METHODS.md](METHODS.md)")
    intro = intro.replace(
        "https://github.com/AserAbbas/SRipple/blob/main/verification/WAVEFORMS.md",
        "verification/WAVEFORMS.md",
    )
    intro += "\n\n[Simulation notebook](examples/synthetic_simulation.ipynb) · [Decomposition notebook](examples/wavefield_decomposition.ipynb)\n"
    (source / "index.md").write_text(intro, encoding="utf-8")

    guide = (ROOT / "docs/README.md").read_text(encoding="utf-8")
    guide = "# Synthetic Simulation\n" + guide.split("\n", 1)[1]
    guide = guide.replace("../README.md#run-the-example",
                          "../index.md#install-and-run-the-notebook")
    (source / "docs/index.md").write_text(guide, encoding="utf-8")
    for filename in ("Preview.html", "Decomposition-preview.html"):
        preview = source / "docs" / filename
        html = preview.read_text(encoding="utf-8")
        html = html.replace("../README.md#run-the-example", "../index.html#install-and-run-the-notebook")
        html = html.replace("../METHODS.md", "../METHODS.html")
        preview.write_text(html, encoding="utf-8")

    export = source / "WAVEFORM_EXPORT.md"
    export.write_text(export.read_text(encoding="utf-8").replace(
        "](verification/waveform_examples)",
        "](https://github.com/AserAbbas/SRipple/tree/main/verification/waveform_examples)",
    ), encoding="utf-8")


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "site"
    # MkDocs cleans its output directory. Never point it at an existing project.
    if target.exists() and any(target.iterdir()):
        raise SystemExit("Choose a new or empty folder for the documentation.")
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        stage(tmp / "guide")
        shutil.copyfile(ROOT / "mkdocs.yml", tmp / "mkdocs.yml")
        (tmp / "tools").mkdir()
        shutil.copyfile(ROOT / "tools/guide_math.py", tmp / "tools/guide_math.py")
        config = load_config(config_file=str(tmp / "mkdocs.yml"), strict=True, site_dir=str(target))
        build(config)
