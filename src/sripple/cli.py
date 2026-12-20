# SPDX-License-Identifier: GPL-3.0-or-later
"""Launch a writable copy of SRipple's installed example."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from itertools import count
from pathlib import Path
import subprocess
import sys

from .version import __version__

_EXAMPLE = Path("examples", "synthetic_simulation.ipynb")
_BUNDLED = Path("share", "sripple") / _EXAMPLE


def _source():
    # Source checkouts (including editable installs) keep examples beside src.
    module = Path(__file__).resolve()
    if module.parents[1].name == "src":
        checkout = module.parents[2] / _EXAMPLE
        if checkout.is_file():
            return checkout
    # Use the wheel manifest so that user installs and virtual environments
    # need not share the same data directory.
    try:
        package = distribution("sripple")
    except PackageNotFoundError:
        return None
    for item in package.files or ():
        if item.match(_BUNDLED.as_posix()):
            path = Path(item.locate())
            if path.is_file():
                return path
    return None


def _copy_example(source, folder):
    data = source.read_bytes()
    for number in count(1):
        suffix = "" if number == 1 else f"_{number}"
        target = folder / f"{_EXAMPLE.stem}{suffix}.ipynb"
        try:
            with target.open("xb") as stream:
                stream.write(data)
        except FileExistsError:
            continue
        return target


def main(argv=None):
    """Console entry point for both sripple and python -m sripple."""
    parser = argparse.ArgumentParser(prog="sripple", description="SRipple seismic simulation")
    parser.add_argument("--version", action="version", version=f"SRipple {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    notebook = commands.add_parser("notebook", help="Copy and open Synthetic Simulation in JupyterLab.")
    notebook.add_argument("--copy-only", action="store_true", help="Save the notebook without starting JupyterLab.")
    notebook.add_argument("--directory", type=Path, default=Path("."),
                          help="Existing folder for the new copy (default is the current folder).")
    args = parser.parse_args(argv)
    source = _source()
    if source is None:
        parser.error(f"Bundled notebook missing. Reinstall with python -m pip install --force-reinstall sripple=={__version__}.")
    if not args.copy_only and find_spec("jupyterlab") is None:
        parser.error("JupyterLab is missing. Run python -m pip install jupyterlab or use notebook --copy-only.")
    try:
        folder = args.directory.expanduser().resolve()
        if not folder.is_dir():
            parser.error(f"Folder does not exist or is not a directory: {folder}. Choose an existing folder.")
        target = _copy_example(source, folder)
    except (OSError, RuntimeError) as exc:
        parser.error(f"Could not copy the notebook. Choose a writable folder with --directory. {exc}")
    print(f"SRipple {__version__} saved {target}", flush=True)
    if args.copy_only:
        return 0
    try:
        return subprocess.call([sys.executable, "-m", "jupyterlab", target.name], cwd=folder)
    except OSError as exc:
        parser.error(f"Could not start JupyterLab. Open the saved notebook at {target}. {exc}")

