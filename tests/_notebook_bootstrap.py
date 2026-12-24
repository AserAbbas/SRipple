"""Trusted reference for the portable loader embedded in the standalone notebook."""

import importlib.util
import sys
from pathlib import Path


def _load_sripple():
    # Only use a sibling source tree when this kernel has no installed SRipple.
    if "sripple" in sys.modules or importlib.util.find_spec("sripple") is not None:
        import sripple
        return sripple

    cwd = Path.cwd()
    root = cwd.parent if cwd.name == "examples" else cwd
    package = root / "src" / "sripple"
    required = (root / "pyproject.toml", root / "examples" / "synthetic_simulation.ipynb",
                package / "__init__.py", package / "notebook" / "steps.py")
    if not all(path.is_file() for path in required):
        raise ModuleNotFoundError(
            "This kernel cannot find SRipple. Extract the complete ZIP and open "
            "examples/synthetic_simulation.ipynb, or select a kernel with SRipple "
            "0.6.2 installed. Restart the kernel and run all cells.", name="sripple")

    # Load just this package. Keep unrelated modules in src off the import path.
    spec = importlib.util.spec_from_file_location("sripple", package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    loaded = set(sys.modules)
    sys.modules["sripple"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for key in set(sys.modules) - loaded:
            if key == "sripple" or key.startswith("sripple."):
                sys.modules.pop(key, None)
        raise
    return module
