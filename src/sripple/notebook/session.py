"""Run order, input checks and output settings shared by SRipple examples."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import helpers as ui


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return f"{value.__name__}@{id(value)}"
    return repr(value)


def _key(value):
    return hashlib.sha256(json.dumps(value, default=_plain, sort_keys=True).encode()).digest()


def grid(values, field):
    try:
        from .._waveform_checks import real_coordinates

        a = np.atleast_1d(real_coordinates(values, field))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field} must contain numbers. Remove True, False and unit labels and use a list or NumPy array."
        ) from exc
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a) & (a > 0)) or np.any(np.diff(a) <= 0):
        raise ValueError(
            f"{field} needs positive, finite values in increasing order with no duplicates. Received {str(a)[:100]}."
        )
    return a


class Session:
    """Record the executed controls at each step. Invalidate downstream work on rerun."""

    def __init__(self, order):
        self.order = order.split()
        self.keys = {}

    def start(self, step, ns):
        index = self.order.index(step)
        for later in self.order[index:]:
            self.keys.pop(later, None)
        for prev in self.order[:index]:
            if prev not in self.keys:
                raise RuntimeError(
                    f"Run the {prev} step successfully before {step}, or restart and Run All."
                )
            changed = [
                key for key, sig in self.keys[prev].items() if key not in ns or _key(ns[key]) != sig
            ]
            if changed:
                raise RuntimeError(
                    f"{', '.join(changed)} changed after {prev}. Rerun from {prev} before {step}."
                )

    def finish(self, step, ns, fields):
        self.keys[step] = {key: _key(ns[key]) for key in fields.split()}

    def record(self, folder, ns):
        import sripple

        settings = {name: ns[name] for keys in self.keys.values() for name in keys}
        custom = settings.pop("custom_source", None)
        if custom and settings.get("SOURCE_KIND") == "custom":
            settings["custom_source"] = (
                "See exported force samples. Keep the notebook to reproduce the custom function."
            )
        data = {"sripple": sripple.__version__, "settings": settings}
        (Path(folder) / "notebook_settings.json").write_text(
            json.dumps(data, default=_plain, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def configure(ns, switches):
    for name in switches.split():
        if not isinstance(ns[name], bool):
            raise ValueError(f"{name} = {ns[name]!r}. Use True or False without quotes.")
    ui._figure_settings(ns["FIGURE_DPI"], ns["SAVE_PDF"])
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 105,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#18374a",
            "axes.titlecolor": "#16344a",
            "axes.edgecolor": "#657988",
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "legend.framealpha": 0.93,
        }
    )
    print(f"SRipple 0.6.1   |   PNG {ns['FIGURE_DPI']} dpi" + (" + PDF" if ns["SAVE_PDF"] else ""))
    # A launcher copy can be anywhere, so ../ links to the source tree break.
    # Report the location of the version-matched guide instead.
    import sys

    for folder in (Path(__file__).resolve().parents[3], Path(sys.prefix) / "share" / "sripple"):
        if (folder / "METHODS.md").is_file():
            print(f"Methods and export guides   |   {folder}")
            break
    return ui.resolve_output_folder(ns["OUTPUT_FOLDER"])


def summary(profile, mode):
    water = f"{profile.water.depth:g} m water" if profile.water else "dry surface"
    label = ui._law_label(profile)
    if mode != "elastic":
        label += f"   |   {mode}"
    print(f"{len(profile.layers)} finite layer(s) over a half-space   |   {water}   |   {label}")
    if mode == "uniform":
        print(
            f"Every solid layer and the half-space use Dp = Ds = {profile.halfspace.ds:.4g} ({profile.halfspace.ds:.2%}). "
            "Individual dp and ds entries are ignored. Water remains lossless."
        )
    elif mode == "elastic":
        print(
            "Every solid layer and the half-space use Dp = Ds = 0. Individual entries are ignored."
        )
    elif any(m.ds is None for m in (*profile.layers, profile.halfspace)):
        ui.notice(
            "Some rows have no dp and ds. Supply both ratios explicitly to control the loss in every solid.",
            "warning",
        )
    else:
        print(
            "Each solid layer and the half-space use their own dp and ds. UNIFORM_DAMPING is ignored."
        )
    ui.show_profile(profile)
