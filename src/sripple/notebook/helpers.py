"""Presentation helpers for Synthetic Simulation."""

import csv
import hashlib
import html
import importlib
import json
import os
import sys
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from .._waveform_checks import real_coordinates
from ..profile import _positive_scalar, _real_scalar

PACKAGE_DIR = Path(__file__).resolve().parents[1]
_IMPORTED_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_SHOW_OUTPUT_TABLES = True  # Internal display state; set via setup_notebook/show_tables.
SENSOR_LABELS = {
    "uz": "Vertical displacement",
    "ux": "Radial displacement",
    "p": "Seabed pressure",
    "exx": "Inline strain (DAS)",
}


def _json_scalar(value):
    """Keep valid NumPy scalars numeric. Never stringify unknown objects."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} as a number.")


def set_output_tables(show):
    """Choose whether summary tables are displayed.
    
    Parameters
    ----------
    show : bool
        True displays tables; False hides them in this kernel.
    
    Returns
    -------
    None
        Calculations and exports are unaffected.
    
    Notes
    -----
    Set table visibility for this kernel without changing calculations or exports.
    """
    global _SHOW_OUTPUT_TABLES
    if not isinstance(show, (bool, np.bool_)):
        raise ValueError("show_tables must be True or False")
    _SHOW_OUTPUT_TABLES = bool(show)


def table(title, columns, rows):
    """Display an HTML table when table output is enabled.
    
    Parameters
    ----------
    title : str
        Table heading.
    columns : sequence of str
        Column headings.
    rows : iterable of sequences
        Rows ordered like columns.
    
    Returns
    -------
    None
        Displays HTML.
    """
    if not _SHOW_OUTPUT_TABLES:
        return
    from IPython.display import HTML, display

    head = "".join(
        '<th style="padding:7px;text-align:left;border-bottom:2px solid #b9cbd8">'
        + html.escape(str(x))
        + "</th>"
        for x in columns
    )
    body = "".join(
        "<tr>"
        + "".join(
            '<td style="padding:6px;border-bottom:1px solid #e3eaf0">'
            + html.escape(str(x))
            + "</td>"
            for x in row
        )
        + "</tr>"
        for row in rows
    )
    display(
        HTML(
            '<div style="margin:12px 0;overflow-x:auto"><strong>'
            + html.escape(title)
            + '</strong><table style="font-size:13px;border-collapse:collapse;margin-top:6px"><thead><tr>'
            + head
            + "</tr></thead><tbody>"
            + body
            + "</tbody></table></div>"
        )
    )


def notice(text, kind="info"):
    """Display a workflow message.
    
    Parameters
    ----------
    text : str
        Message shown to the user.
    kind : {'info', 'success', 'warning', 'error'}, optional
        Default: 'info'.
        Message colour and severity.
    
    Returns
    -------
    None
        Displays an HTML message.
    """
    from IPython.display import HTML, display

    color = {"info": "#eaf3fa", "success": "#e4f4ea", "warning": "#fff2d9", "error": "#ffe7e4"}[
        kind
    ]
    display(
        HTML(
            '<div style="color:#16344a;padding:11px 14px;margin:10px 0;border-radius:5px;background:'
            + color
            + '">'
            + html.escape(text)
            + "</div>"
        )
    )


def setup_notebook(expected_version="0.6.2", *, show_tables=True):
    """Load the source supplied with this notebook and check its version.
    
    Parameters
    ----------
    expected_version : str, optional
        Default: '0.6.2'.
        Required package version; retain the supplied value.
    show_tables : bool, optional
        Default: True.
        True shows summary tables; False hides them.
    
    Returns
    -------
    pathlib.Path
        Directory containing the installed SRipple package.
    """
    set_output_tables(show_tables)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _IMPORTED_SHA:
        raise RuntimeError("Notebook helpers changed. Restart the kernel, then Run All.")
    package = importlib.import_module("sripple")
    if package.__version__ != expected_version:
        raise RuntimeError(
            "This notebook expects "
            + expected_version
            + "; loaded "
            + package.__version__
            + ". Open the notebook supplied with your release."
        )
    import scipy

    expected_scipy = os.environ.get("SRIPPLE_NOTEBOOK_EXPECT_SCIPY")
    if expected_scipy and scipy.__version__ != expected_scipy:
        raise RuntimeError("Validation kernel loaded an unexpected SciPy version")
    table(
        "Environment actually used",
        ["Item", "Value"],
        [
            ["Code version", package.__version__],
            ["Code loaded from", str(Path(package.__file__).resolve())],
            ["Python", sys.version.split()[0]],
            ["NumPy / SciPy", np.__version__ + " / " + scipy.__version__],
        ],
    )
    return PACKAGE_DIR


def _law_label(profile):
    if profile.max_damping(1.0) == 0:
        return "Elastic (zero material damping)"
    return {
        "hysteretic": "Hysteretic damping",
        "kjartansson": "Kjartansson constant Q",
        "kelvin_voigt": "Kelvin–Voigt viscous damping",
    }[profile.damping_model]


def make_profile(
    layers,
    halfspace,
    *,
    water_depth_m,
    water_sound_speed_m_s=1500.0,
    water_density_kg_m3=1000.0,
    damping_mode="per_material",
    uniform_damping=0.02,
    damping_model="hysteretic",
    reference_frequency_hz=None,
):
    """Build a soil/rock profile from editable material dictionaries.
    
    Parameters
    ----------
    layers : sequence of dict
        Finite layers from top downward. Each needs thickness (m), vs (m/s), vp
        (m/s), density (kg/m^3), and optional paired dp/ds damping ratios.
        Example: dict(thickness=5., vs=150., vp=500., density=1800., dp=.02,
        ds=.03). Add dictionaries for more layers; [] gives a homogeneous half-
        space.
    halfspace : dict
        Infinite underlying solid: vs, vp, density, optional paired dp/ds, in
        the same units. Do not give thickness. Vp must exceed sqrt(4/3)*Vs; all
        material values must be positive.
    water_depth_m : float or None
        Positive water depth in metres. None gives a free surface without water.
    water_sound_speed_m_s : float, optional
        Default: 1500.0.
        Positive water sound speed in m/s, used only with water.
    water_density_kg_m3 : float, optional
        Default: 1000.0.
        Positive water density in kg/m^3, used only with water.
    damping_mode : {'per_material', 'uniform', 'elastic'}, optional
        Default: 'per_material'.
        per_material retains dp/ds; uniform assigns dp=ds=uniform_damping
        everywhere; elastic sets both to zero. Dp/Ds are P/S damping ratios, not
        percentages or attenuation in Np/m.
    uniform_damping : float, optional
        Default: 0.02.
        Dimensionless ratio in [0, .5), used in uniform mode; .02 means 2%.
    
    damping_model : {'hysteretic', 'kjartansson', 'kelvin_voigt'}, optional
        Hysteretic uses fixed complex moduli. Kjartansson has constant Q.
        Kelvin-Voigt uses constant viscosity.
    reference_frequency_hz : float or None, optional
        Required for Kjartansson phase speeds and Kelvin-Voigt losses.

    Returns
    -------
    SeabedProfile
        Immutable model with the selected effective damping.
        Explicit dp/ds must lie in [0, .5). Resolved storage speeds must satisfy
        dp >= (4/3)*(vs/vp)**2*ds for nonnegative bulk-modulus loss.
    """
    from sripple import SeabedProfile, Water
    from sripple.profile import _material_types

    Layer, HalfSpace = _material_types(damping_model)
    if damping_mode not in ["per_material", "uniform", "elastic"]:
        raise ValueError("damping_mode must be per_material, uniform or elastic")
    if damping_mode == "uniform" and (
        isinstance(uniform_damping, (bool, np.bool_))
        or not isinstance(uniform_damping, (int, float, np.integer, np.floating))
        or not 0 <= uniform_damping < 0.5
    ):
        raise ValueError(
            "UNIFORM_DAMPING must be a ratio from 0 up to (excluding) 0.5. Use 0.02 for 2%."
        )

    def material(row, cls, label):
        if not isinstance(row, dict):
            raise ValueError(
                f"{label} must be a dictionary with vs, vp and density. Give finite layers a thickness in metres."
            )
        values = dict(row)
        required = {"vs", "vp", "density"}
        if cls is Layer:
            required.add("thickness")
        missing = sorted(required - set(values))
        unexpected = sorted(set(values) - required - {"dp", "ds"}, key=str)
        if missing or unexpected:
            raise ValueError(
                f"{label} has missing fields {missing} and unexpected fields {unexpected}. Use {sorted(required)} with optional dp and ds. Only finite layers have thickness."
            )
        if damping_mode == "uniform":
            values.update(dp=uniform_damping, ds=uniform_damping)
        if damping_mode == "elastic":
            values.update(dp=0.0, ds=0.0)
        for field in ("dp", "ds"):
            v = values.get(field)
            if isinstance(v, (int, float, np.number)) and not 0 <= v < 0.5:
                raise ValueError(
                    f"{label} {field} = {v}. Use a damping ratio in [0, 0.5), e.g. 0.02 for 2%."
                )
        try:
            return cls(**values)
        except (ValueError, TypeError) as error:
            raise ValueError(label + ": " + str(error)) from error

    if layers is None or isinstance(layers, dict):
        raise ValueError(
            "LAYERS must be a sequence of layer dictionaries. Use [] for a half-space alone."
        )
    solid = tuple(material(row, Layer, "Layer " + str(i + 1)) for i, row in enumerate(layers))
    hs = material(halfspace, HalfSpace, "Half-space")
    water = (
        None
        if water_depth_m is None
        else Water(water_depth_m, water_sound_speed_m_s, water_density_kg_m3)
    )
    return SeabedProfile(solid, hs, water, damping_model, reference_frequency_hz)


def show_profile(profile):
    """Display the effective material properties used by the calculation.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    
    Returns
    -------
    None
        Displays tables if enabled.
    """
    if profile.damping_model == "kelvin_voigt":
        notice(
            f"Kelvin–Voigt. Vp/Vs are storage speeds. P and S damping ratios apply at {profile.reference_frequency_hz:g} Hz and scale with frequency."
        )
    elif profile.damping_model == "kjartansson":
        notice(
            f"Kjartansson constant Q. Vp/Vs are phase speeds at {profile.reference_frequency_hz:g} Hz."
        )
    else:
        notice("Hysteretic. Vp/Vs are storage speeds. The material loss ratios are constant.")
    rows = []
    for i, m in enumerate(profile.layers + (profile.halfspace,)):
        rows.append(
            [
                "Layer " + str(i + 1) if i < len(profile.layers) else "Half-space",
                f"{m.thickness:g}" if i < len(profile.layers) else "infinite",
                f"{m.vs:g}",
                f"{m.vp:g}",
                f"{m.density:g}",
                "-" if m.dp is None else f"{100 * m.dp:g}",
                "-" if m.ds is None else f"{100 * m.ds:g}",
            ]
        )
    table(
        "Material model used by the calculation",
        [
            "Solid",
            "Thickness (m)",
            "Vs (m/s)",
            "Vp (m/s)",
            "Density (kg/m^3)",
            "P damping (%)",
            "S damping (%)",
        ],
        rows,
    )
    if profile.water is None:
        notice("No water: free-surface Rayleigh-wave case.")
    else:
        table(
            "Lossless water",
            ["Depth (m)", "Sound speed (m/s)", "Density (kg/m^3)"],
            [[profile.water.depth, profile.water.sound_speed, profile.water.density]],
        )


class _Progress:
    def __init__(self, label):
        from IPython.display import HTML, display

        self.HTML = HTML
        self.label = label
        self.handle = display(
            HTML(
                '<div style="padding:10px;background:#eaf3fa">'
                + html.escape(label)
                + ": starting</div>"
            ),
            display_id=True,
        )

    def text(self, text):
        if self.handle is None:  # Headless execution has no live IPython display.
            return
        self.handle.update(
            self.HTML(
                '<div style="padding:10px;background:#eaf3fa">'
                + html.escape(self.label + ": " + text)
                + "</div>"
            )
        )

    def modal(self, event):
        if event["phase"] == "band_started":
            self.text("frequency group " + str(event["band"] + 1) + " of " + str(event["bands"]))
        elif event["phase"] == "accuracy_refinement":
            self.text(
                "checking numerical resolution; " + f"{event['elapsed_seconds']:.1f}" + " s elapsed"
            )

    def done(self, text="completed"):
        self.text(text)


def run_modes(
    profile,
    frequencies_hz,
    *,
    max_seconds=180.0,
    cache=None,
    amplitudes=True,
    accuracy_checks=True,
    preview_mesh=None,
    source_direction="vertical",
):
    """Calculate P-SV speeds, attenuations and optional modal coefficients.

    Parameters
    ----------
    source_direction : {'vertical', 'radial'}, optional
        Vertical impact (default) or inline horizontal point force in +x.
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    max_seconds : float or None, optional
        Default: 180.0.
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    cache : ElasticReferenceCache or None, optional
        Default: None.
        Optional in-memory reusable elastic-reference cache; compatibility with
        model and numerical settings is checked.
    amplitudes : bool, optional
        Default: True.
        True computes all supported sensor coefficients in the shared solve.
        False returns velocities/attenuations without coefficients and skips
        amplitude convergence tests.
    accuracy_checks : bool, optional
        Default: True.
        True refines solid, water and half-space meshes and compares speed,
        attenuation and requested coefficients. False uses one mesh and labels
        an unchecked preview. Input and branch-tracking checks remain active.
    preview_mesh : MeshOptions or None, optional
        Default: None.
        Mesh used only with accuracy_checks=False. None uses
        MeshOptions.for_profile with max_dof=1200. Finer meshes generally cost more time and
        memory.
    
    Returns
    -------
    ModalResult
        Arrays shaped (frequency, local elastic rank), with diagnostics.
    """
    from sripple import MeshOptions, RunControl, compute_modes, compute_modes_auto

    if not isinstance(accuracy_checks, (bool, np.bool_)):
        raise ValueError("accuracy_checks must be True or False")
    progress = _Progress(
        "Modal accuracy checks" if accuracy_checks else "Modal preview - accuracy checks OFF"
    )
    try:
        if accuracy_checks:
            result = compute_modes_auto(
                profile,
                frequencies_hz,
                amplitudes=amplitudes,
                cache=cache,
                source_direction=source_direction,
                control=RunControl(progress=progress.modal, max_seconds=max_seconds),
            )
            require_verified(result)
        else:
            mesh = (
                MeshOptions.for_profile(
                    profile, frequencies_hz, max_dof=1200, pml_growth=1.25, n_pml=62
                )
                if preview_mesh is None
                else preview_mesh
            )

            def update(event):
                if event["phase"] == "frequency_finished":
                    progress.text(
                        f"{event['index'] + 1}/{event['count']} distinct frequencies completed"
                    )

            result = compute_modes(
                profile,
                frequencies_hz,
                mesh=mesh,
                amplitudes=amplitudes,
                strict=True,
                source_direction=source_direction,
                control=RunControl(progress=update, max_seconds=max_seconds),
            )
        result.run_metadata["notebook"] = {
            "accuracy_checks": bool(accuracy_checks),
            "accuracy_status": "checked" if accuracy_checks else "unchecked preview",
        }
        require_result(result, allow_unchecked=not accuracy_checks)
    except BaseException:
        progress.done("stopped; no new result accepted")
        raise
    progress.done(
        "passed all requested independent and combined checks"
        if accuracy_checks
        else "preview complete; numerical convergence was not checked"
    )
    if not accuracy_checks:
        notice(
            "Preview: automatic accuracy checks are OFF. Input validation and damping-mode tracking remain active. Plots and exports are marked unchecked.",
            "warning",
        )
    return result


def accuracy_checked(result):
    """Report whether a result passed automatic accuracy checks.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    
    Returns
    -------
    bool
        False for None, previews or incomplete checks.
    """
    return result is not None and bool(
        (result.diagnostics or {}).get("accuracy", {}).get("converged", False)
    )


def require_result(result, *, allow_unchecked=False):
    """Reject missing, failed or unapproved preview results.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    
    Returns
    -------
    None
        Raises ValueError if unusable.
    """
    if not accuracy_checked(result):
        preview = (
            result is not None
            and (result.run_metadata or {}).get("notebook", {}).get("accuracy_checks") is False
        )
        if not (allow_unchecked and preview and "accuracy" not in (result.diagnostics or {})):
            require_verified(result)
    if not np.isfinite(result.velocity).any():
        raise ValueError("No usable modal velocities were found for this model and frequency grid.")


def accuracy_label(result):
    """Return the status used on notebook plots and exports.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    
    Returns
    -------
    str
        Checked or unchecked-preview label.
    """
    status = (
        "Automatic accuracy checks passed"
        if accuracy_checked(result)
        else "Preview - accuracy checks OFF"
    )
    direction = getattr(result, "source_direction", None)
    return {"radial": "Inline force (+x)   |   ", "vertical": "Vertical force   |   "}.get(
        direction, ""
    ) + status


def require_verified(result):
    """Require successful mandatory accuracy checks.
    
    Parameters
    ----------
    result : ModalResult or LoveModeResult
        Result with diagnostics.accuracy.converged=True.
    
    Returns
    -------
    None
        Raises ValueError if unverified.
    """
    if result is None or not (result.diagnostics or {}).get("accuracy", {}).get("converged", False):
        raise ValueError(
            "No verified modal result. Run the calculation cell successfully before plotting or exporting."
        )


def validate_sensor(profile, sensor, gauge_length_m=None):
    """Check sensor and DAS gauge availability for this model.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    sensor : {'uz', 'ux', 'p', 'exx'}
        uz: vertical displacement; ux: radial horizontal displacement; p: water
        pressure at the seabed; exx: inline strain dux/dx (DAS). Pressure
        requires water. The selected point force is vertical or inline (+x).
    gauge_length_m : float or None, optional
        Default: None.
        Positive DAS gauge length L in metres, allowed only for exx. None is
        point strain; finite L applies abs(sin(k L/2)/(k L/2)) to a modal
        coefficient.
    
    Returns
    -------
    None
        Raises ValueError for incompatible choices.
    """
    if sensor not in SENSOR_LABELS:
        raise ValueError("Choose uz, ux, p or exx")
    if sensor == "p" and profile.water is None:
        raise ValueError("Pressure is unavailable without water; choose uz, ux or exx")
    if gauge_length_m is not None:
        from sripple.tlm import _positive_gauge_length

        _positive_gauge_length(gauge_length_m)
    if gauge_length_m is not None and sensor != "exx":
        raise ValueError("A positive gauge_length_m applies only to sensor exx; otherwise use None")


def modal_summary(result, sensor="uz", gauge_length_m=None, *, allow_unchecked=False):
    """Summarize the selected predominant rank at each frequency.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    sensor : {'uz', 'ux', 'p', 'exx'}, optional
        Default: 'uz'.
        uz: vertical displacement; ux: radial horizontal displacement; p: water
        pressure at the seabed; exx: inline strain dux/dx (DAS). Pressure
        requires water. The selected point force is vertical or inline (+x).
    gauge_length_m : float or None, optional
        Default: None.
        Positive DAS gauge length L in metres, allowed only for exx. None is
        point strain; finite L applies abs(sin(k L/2)/(k L/2)) to a modal
        coefficient.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    
    Returns
    -------
    list of lists
        Frequency, count, rank, speed, attenuation and selection-confidence rows.
    """
    require_result(result, allow_unchecked=allow_unchecked)
    validate_sensor(result.profile, sensor, gauge_length_m)
    velocity, rank = result.predominant(sensor, gauge_length_m)
    confidence = (
        result.predominant_confidence(sensor)
        if accuracy_checked(result) and gauge_length_m is None
        else None
    )
    rows = []
    for i, f in enumerate(result.frequency):
        j = None if not np.isfinite(rank[i]) else int(rank[i])
        status = (
            "no usable coefficient"
            if j is None
            else "not checked (preview)"
            if not accuracy_checked(result)
            else "finite gauge: not assessed"
            if confidence is None
            else "near tie"
            if confidence["near_tie"][i]
            else "separated"
            if confidence["reliable"][i]
            else "not established"
        )
        rows.append(
            [
                f"{f:g}",
                int(np.isfinite(result.velocity[i]).sum()),
                "-" if j is None else "M" + str(int(result.elastic_rank[i, j])),
                "-" if j is None else f"{velocity[i]:.2f}",
                "-" if j is None else f"{result.attenuation[i, j]:.4g}",
                status,
            ]
        )
    table(
        SENSOR_LABELS[sensor] + " - " + accuracy_label(result),
        [
            "Frequency (Hz)",
            "Modes found",
            "Selected rank",
            "Phase speed (m/s)",
            "Attenuation (Np/m)",
            "Amplitude separation",
        ],
        rows,
    )
    return rows


def plot_profile_panels(profile, max_depth=None, *, include_density=False):
    """Plot Vs, Vp, Ds and Dp against depth, optionally with density.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    max_depth : float or None, optional
        Default: None.
        Largest displayed depth in metres below seabed, extending below all
        finite layers. None chooses automatically; the physical half-space
        remains infinite.
    include_density : bool, optional
        Default: False.
        True adds density (kg/m^3). Ds and Dp panels show percent (100*ratio);
        input ratios stay dimensionless.
    
    Returns
    -------
    matplotlib.figure.Figure
        Four or five solid-property panels.
    
    Notes
    -----
    Effective solid Vs, Vp, Ds and Dp, including the half-space display tail.
    """
    import matplotlib.pyplot as plt

    base = sum(m.thickness for m in profile.layers)
    if max_depth is not None and (
        isinstance(max_depth, (bool, np.bool_))
        or not isinstance(max_depth, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"PROFILE_MAX_DEPTH_M = {max_depth!r}. Enter a depth in metres or None.")
    end = max(30.0, 1.5 * base) if max_depth is None else float(max_depth)
    if not np.isfinite(end) or end <= base:
        raise ValueError(
            f"PROFILE_MAX_DEPTH_M = {end:g} m must extend below all finite layers ({base:g} m). Use None for automatic depth."
        )
    materials = profile.layers + (profile.halfspace,)
    edges = [0.0]
    for m in profile.layers:
        edges.append(edges[-1] + m.thickness)
    edges.append(end)
    depth = np.column_stack((edges[:-1], edges[1:])).ravel()
    fig, axes = plt.subplots(
        1, 5 if include_density else 4, figsize=(15 if include_density else 12, 4.3), sharey=True
    )
    properties = [
        ("vs", "Vs (m/s)", "Shear-wave speed"),
        ("vp", "Vp (m/s)", "P-wave speed"),
        ("ds", "Ds (%)", "S-wave damping"),
        ("dp", "Dp (%)", "P-wave damping"),
    ]
    if include_density:
        properties.append(("density", "Density (kg/m^3)", "Density"))
    for ax, (key, label, title) in zip(axes, properties):
        values = np.array(
            [getattr(m, key) if getattr(m, key) is not None else 0.0 for m in materials]
        )
        if key in ("ds", "dp"):
            values = 100 * values
        ax.axhspan(base, end, color="#edf3f6", zorder=-2)
        ax.plot(
            np.repeat(values, 2),
            depth,
            color={"ds": "#ae491b", "dp": "#ae491b", "density": "#167666"}.get(key, "#12649a"),
            lw=2.3,
        )
        for boundary in edges[1:-1]:
            ax.axhline(boundary, color="0.7", lw=0.7, ls=":")
        ax.set(
            xlabel=label, title=title, ylim=(end, 0), xlim=(0, max(float(values.max()) * 1.1, 1.0))
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Depth below seabed (m)" if profile.water else "Depth below surface (m)")
    surface = f"Water depth {profile.water.depth:g} m" if profile.water else "Dry surface"
    fig.suptitle(
        f"{surface}   |   {_law_label(profile)}   |   Shading marks the half-space", fontsize=11
    )
    fig.tight_layout()
    return fig


def _plot_limits(value, name, scale):
    if scale not in ("linear", "log"):
        raise ValueError(name + " scale must be linear or log")
    if value is None:
        return None
    values = real_coordinates(value, name)
    if values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]:
        raise ValueError(name + " limits must be a finite increasing pair, or None")
    if scale == "log" and values[0] <= 0:
        raise ValueError(name + " limits must be positive on a log scale")
    return tuple(values)


def _frequency_edges(f, scale):
    values = np.log(f) if scale == "log" else f
    if len(values) == 1:
        width = 0.05 if scale == "log" else 0.05 * f[0]
        edges = np.array([values[0] - width, values[0] + width])
    else:
        middle = (values[:-1] + values[1:]) / 2
        edges = np.r_[
            values[0] - (values[1] - values[0]) / 2,
            middle,
            values[-1] + (values[-1] - values[-2]) / 2,
        ]
    return np.exp(edges) if scale == "log" else np.maximum(edges, 0.0)


def _mode_limit(value):
    if value is not None and (
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1
    ):
        raise ValueError(
            "PLOT_MAX_MODES must be a positive whole number such as 3, or None for all modes."
        )
    return None if value is None else int(value)


def _speed_columns(result):
    """Rank by actual damped speed and retain the mode behind each point."""
    tracking = (result.diagnostics or {}).get("branch_tracking")
    if not tracking:
        f, rows = np.unique(result.frequency, return_index=True)
        v = result.velocity[rows]
        order = np.argsort(v, axis=1, kind="stable")
        return (
            f,
            np.take_along_axis(v, order, 1),
            np.take_along_axis(result.attenuation[rows], order, 1),
            None,
        )
    table = tracking["samples"]
    # Include missing requested rows as breaks, even if there is no sample.
    f = np.unique(np.r_[result.frequency, tracking["extra_frequencies"]])
    ix = np.searchsorted(f, table["frequency"])
    speed = 2 * np.pi * table["frequency"] / table["k"].real
    order = np.lexsort((table["branch_id"], speed, ix))
    n = np.bincount(ix, minlength=len(f))
    rank = np.arange(len(ix)) - np.repeat(np.cumsum(n) - n, n)
    shape = (len(f), int(n.max(initial=0)))
    v = np.full(shape, np.nan)
    a = np.full(shape, np.nan)
    ids = np.full(shape, -1, dtype=int)
    pos = (ix[order], rank)
    v[pos] = speed[order]
    a[pos] = table["k"][order].imag
    ids[pos] = table["branch_id"][order]
    return f, v, a, ids


def _segments(result, max_modes=None, mode_order="branch"):
    if mode_order == "speed":
        f, v, a, ids = _speed_columns(result)
        for j in range(min(max_modes or v.shape[1], v.shape[1])):
            # Do not join one physical branch to another, even briefly.
            breaks = [] if ids is None else np.flatnonzero(np.diff(ids[:, j])) + 1
            yield (
                j,
                np.insert(f, breaks, np.nan),
                np.insert(v[:, j], breaks, np.nan),
                np.insert(a[:, j], breaks, np.nan),
                "V" + str(j),
            )
        return
    if mode_order != "branch":
        raise ValueError("PLOT_MODE_ORDER must be 'speed' or 'branch'.")
    if (result.diagnostics or {}).get("branch_tracking") is not None:
        from sripple import branch_curves

        for j, f, v, a, _ in branch_curves(result):
            if max_modes is not None and j >= max_modes:
                break
            yield j, f, v, a, "B" + str(j)
    else:
        f, indices = np.unique(result.frequency, return_index=True)
        for j in range(min(max_modes or result.velocity.shape[1], result.velocity.shape[1])):
            yield j, f, result.velocity[indices, j], result.attenuation[indices, j], "M" + str(j)


def _elastic_heatmap(result, amplitude):
    out = np.full_like(amplitude, np.nan)
    i, j = np.where(np.isfinite(result.elastic_rank))
    out[i, result.elastic_rank[i, j].astype(int)] = amplitude[i, j]
    return out


def _mode_palette(result, mode_order, palette):
    """Keep branch colors consistent across the two display orders."""
    fx = branch = None
    tracking = (result.diagnostics or {}).get("branch_tracking")
    count = tracking["branch_count"] if tracking else result.velocity.shape[1]
    if mode_order == "speed":
        fx, speeds, _, branch = _speed_columns(result)
        count = speeds.shape[1]
        if tracking and count:
            # Match the branch colors at the highest fully populated row.
            # Keep that assignment fixed for the entire speed-ranked view.
            full = np.flatnonzero(np.sum(branch >= 0, axis=1) == count)[-1]
            colors = [int(j) for j in branch[full]]
            colors.extend(c for c in range(len(palette)) if c not in colors)
            palette = [palette[c % len(palette)] for c in colors]
    return tracking, count, palette, fx, branch


def plot_modal_results(
    result,
    sensor="uz",
    gauge_length_m=None,
    *,
    allow_unchecked=False,
    max_modes=None,
    mode_order="branch",
    frequency_limits=None,
    frequency_scale="linear",
    velocity_limits=None,
    velocity_scale="linear",
    attenuation_limits=None,
    attenuation_scale="linear",
):
    """Plot phase speed, attenuation and relative modal coefficients.
    
    Parameters
    ----------
    mode_order : {'branch', 'speed'}, optional
        Follow tracked branches or sort each frequency by damped phase speed.
        In speed order V0 is slowest. A change of branch interrupts the line.
    max_modes : int or None, optional
        Display the first N curves in the selected order.
        The coefficient panel uses speed rank in speed view and elastic rank otherwise. Selection and
        normalization always include all modes. None displays everything.
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    sensor : {'uz', 'ux', 'p', 'exx'}, optional
        Default: 'uz'.
        uz: vertical displacement; ux: radial horizontal displacement; p: water
        pressure at the seabed; exx: inline strain dux/dx (DAS). Pressure
        requires water. The selected point force is vertical or inline (+x).
    gauge_length_m : float or None, optional
        Default: None.
        Positive DAS gauge length L in metres, allowed only for exx. None is
        point strain; finite L applies abs(sin(k L/2)/(k L/2)) to a modal
        coefficient.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    frequency_limits : pair of float or None, optional
        Default: None.
        Displayed (f_min, f_max) in Hz; None uses the calculated range. Bounds
        must increase and be positive for log scaling.
    frequency_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Frequency-axis scale; log requires positive frequencies.
    velocity_limits : pair of float or None, optional
        Default: None.
        Displayed phase-speed bounds in m/s; None uses automatic bounds.
        Positive bounds are needed for log scaling.
    velocity_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Phase-speed-axis scale; log requires positive values and bounds.
    attenuation_limits : pair of float or None, optional
        Default: None.
        Displayed spatial-attenuation bounds in Np/m; None uses automatic
        bounds. Positive bounds are needed for log scaling.
    attenuation_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Attenuation-axis scale. Log shows positive values only; linear displays
        elastic zero attenuation.
    
    Returns
    -------
    matplotlib.figure.Figure
        Three panels; the same selected rank appears on both line panels.
    
    Notes
    -----
    Display settings affect this figure only; no numerical results are modified.
    """
    import matplotlib.pyplot as plt

    require_result(result, allow_unchecked=allow_unchecked)
    validate_sensor(result.profile, sensor, gauge_length_m)
    max_modes = _mode_limit(max_modes)
    xlimits = _plot_limits(frequency_limits, "Frequency", frequency_scale)
    vlimits = _plot_limits(velocity_limits, "Velocity", velocity_scale)
    alimits = _plot_limits(attenuation_limits, "Attenuation", attenuation_scale)
    if attenuation_scale == "log" and not np.any(
        np.isfinite(result.attenuation) & (result.attenuation > 0)
    ):
        raise ValueError(
            "Log attenuation requires positive attenuation. Use linear for an elastic result."
        )
    # Sorting and duplicate removal are for display only; the stored result keeps all rows.
    f, indices = np.unique(result.frequency, return_index=True)
    if frequency_scale == "log" and np.any(f <= 0):
        raise ValueError("Log frequency requires positive frequencies")
    edge = _frequency_edges(f, frequency_scale)
    if xlimits is None:
        xlimits = (float(f[0]), float(f[-1])) if len(f) > 1 else (float(edge[0]), float(edge[-1]))
    palette = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("tab20").colors[1::2])
    tracking, count, palette, fx, branch = _mode_palette(result, mode_order, palette)
    shown = min(count, max_modes or count)
    nm = min(shown, 24)
    legend_columns = 6
    legend_rows = int(np.ceil((nm + 1) / legend_columns))
    height = 4.1 + 0.3 * legend_rows + 0.25
    fig, axes = plt.subplots(1, 3, figsize=(13, height))

    def visible_attenuation(values):
        return np.where(values > 0, values, np.nan) if attenuation_scale == "log" else values

    starts = {item["branch_id"] for item in (tracking or {}).get("seed_starts", [])}
    start_points = {
        (item["upper_hz"], item["branch_id"]) for item in (tracking or {}).get("seed_starts", [])
    }
    for j, x, v, a, name in _segments(result, max_modes, mode_order):
        style = {
            "color": palette[j % len(palette)],
            "ls": ("-", "--", "-.", ":")[(j // len(palette)) % 4],
            "lw": 1.3,
            "alpha": 0.9,
            "label": name if j < nm else "_extra",
            "marker": "." if len(x) == 1 or (mode_order == "speed" and not tracking) else None,
        }
        if mode_order == "speed" and not tracking:
            style["ls"] = "None"
        axes[0].plot(x, v, **style)
        axes[1].plot(x, visible_attenuation(a), **style)
        if mode_order == "speed" and tracking:
            valid = np.isfinite(x) & np.isfinite(v)
            # Preserve both endpoints of a break, including a one-point run.
            endpoints = valid & (~np.r_[False, valid[:-1]] | ~np.r_[valid[1:], False])
            chosen = np.zeros(len(x), bool)
            chosen[np.isfinite(x)] = [
                (ff, bid) in start_points for ff, bid in zip(fx, branch[:, j])
            ]
            for ax, values in zip(axes[:2], (v, visible_attenuation(a))):
                for points, symbol, size in [(endpoints, ".", 14), (chosen, "^", 40)]:
                    take = points & np.isfinite(values)
                    if take.any():
                        ax.scatter(
                            x[take],
                            values[take],
                            marker=symbol,
                            s=size,
                            color=style["color"],
                            zorder=4,
                        )
        elif j in starts:
            for ax, values in zip(axes[:2], (v, visible_attenuation(a))):
                if np.isfinite(values[0]):
                    ax.scatter(
                        x[0],
                        values[0],
                        marker="^",
                        s=40,
                        facecolor=style["color"],
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=4,
                        clip_on=True,
                    )
    pred, rank = result.predominant(sensor, gauge_length_m)
    pred_attenuation = np.full(len(result.frequency), np.nan)
    selected = np.isfinite(rank)
    pred_attenuation[selected] = result.attenuation[
        np.flatnonzero(selected), rank[selected].astype(int)
    ]
    for ax, values in zip(
        axes[:2], (pred[indices], visible_attenuation(pred_attenuation[indices]))
    ):
        ax.plot(
            f,
            values,
            "o" if tracking else "o--",
            ms=4,
            color="black",
            lw=1.9,
            markerfacecolor="white",
            markeredgewidth=1.1,
            label="Predominant (" + sensor + ")",
            zorder=5,
        )
        ax.grid(alpha=0.25)
    axes[0].set(
        xlabel="Frequency (Hz)",
        ylabel="Phase speed (m/s)",
        title=SENSOR_LABELS[sensor],
        yscale=velocity_scale,
    )
    axes[1].set(
        xlabel="Frequency (Hz)",
        ylabel="Attenuation (Np/m)",
        yscale=attenuation_scale,
        title="Selected attenuation" + (" (positive)" if attenuation_scale == "log" else ""),
    )
    if vlimits is not None:
        axes[0].set_ylim(vlimits)
    if alimits is not None:
        axes[1].set_ylim(alimits)
    amplitude = result.normalized_amplitude(sensor, gauge_length_m)
    if mode_order == "speed":
        amplitude = np.take_along_axis(
            amplitude, np.argsort(result.velocity, axis=1, kind="stable"), axis=1
        )
    elif result.elastic_rank is not None:
        amplitude = _elastic_heatmap(result, amplitude)
    # Normalize before cropping. Local ranks can differ from tracked branch IDs.
    amplitude = amplitude[indices, :max_modes]
    image = axes[2].pcolormesh(
        edge,
        np.arange(amplitude.shape[1] + 1) - 0.5,
        amplitude.T,
        vmin=0,
        vmax=1,
        shading="flat",
        cmap="viridis",
    )
    axes[2].set(
        xlabel="Frequency (Hz)",
        ylabel="Damped speed rank" if mode_order == "speed" else "Elastic rank at each frequency",
        title="Relative modal coefficient",
    )
    from matplotlib.ticker import MaxNLocator

    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    for ax in axes:
        ax.set_xscale(frequency_scale)
        ax.set_xlim(xlimits)
    fig.colorbar(image, ax=axes[2], label="Fraction of largest coefficient")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=legend_columns,
        fontsize=8,
        title=(
            ("First 24 labels only. " if shown > 24 else "")
            + (
                "V = speed rank, slowest first. "
                if mode_order == "speed"
                else "B = tracked branch. "
                if tracking
                else "M = local mode rank. "
            )
            + (f"Showing {shown} of {count} curves. " if shown < count else "")
            + "Black markers use all modes."
            + (
                "  ▲ First resolved sample of a new mode."
                if starts and (mode_order == "speed" or any(j < shown for j in starts))
                else ""
            )
        ),
        title_fontsize=9,
    )
    fig.suptitle(
        accuracy_label(result), fontsize=11, color="0.2" if accuracy_checked(result) else "#975000"
    )
    bottom = (0.3 * legend_rows + 0.4) / height
    fig.tight_layout(rect=(0, bottom, 1, 0.96))
    return fig


def resolve_output_folder(output_parent=None):
    """Resolve the export parent directory.
    
    Parameters
    ----------
    output_parent : str or pathlib.Path or None, optional
        Default: None.
        Selected parent. None uses SRIPPLE_NOTEBOOK_OUTPUT_PARENT if set,
        otherwise outputs in the working directory (project root for examples). Relative paths use the
        kernel working directory; ~ is expanded. Blank strings are rejected.
    
    Returns
    -------
    pathlib.Path
        Absolute directory.
    
    """
    value = output_parent
    if value is None:
        cwd = Path.cwd()
        # Keep the distributed examples directory free of generated files.
        default_root = (
            cwd.parent
            if cwd.name == "examples" and (cwd.parent / "pyproject.toml").is_file()
            else cwd
        )
        value = (
            os.environ.get("SRIPPLE_NOTEBOOK_OUTPUT_PARENT")
            or os.environ.get("SCHOLTE_NOTEBOOK_OUTPUT_PARENT")
            or str(default_root / "outputs")
        )
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError("output_parent must be a path or None")
    if not str(value).strip():
        raise ValueError("Output folder cannot be blank; use None for the default")
    parent = Path(value).expanduser().absolute().resolve()
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(
            f"Cannot create output folder {parent}. Choose a writable directory in OUTPUT_FOLDER."
        ) from exc
    return parent


def new_run_folder(name, *, output_parent=None):
    """Create a unique run directory preserving previous runs.
    
    Parameters
    ----------
    name : str
        One nonempty directory-name component. Paths, . and .. are rejected.
        Timestamp and random suffix prevent reusing older run folders.
    output_parent : str or pathlib.Path or None, optional
        Default: None.
        Selected parent. None uses SRIPPLE_NOTEBOOK_OUTPUT_PARENT if set,
        otherwise outputs in the working directory (project root for examples). Relative paths use the
        kernel working directory; ~ is expanded. Blank strings are rejected.
    
    Returns
    -------
    pathlib.Path
        Absolute directory.
    
    """
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in (".", "..")
        or any(c in name for c in "/\\:")
    ):
        raise ValueError("name must be one nonempty directory-name component")
    parent = resolve_output_folder(output_parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = parent / (name + "_" + stamp + "_" + uuid4().hex[:6])
    folder.mkdir(parents=True, exist_ok=False)
    return folder


_figure_options = (300, False)


def _figure_settings(dpi, vector):
    global _figure_options
    if isinstance(dpi, bool) or not isinstance(dpi, (int, np.integer)) or not 72 <= dpi <= 1200:
        raise ValueError(
            f"FIGURE_DPI = {dpi!r}. Use an integer between 72 and 1200, for example 300."
        )
    if not isinstance(vector, bool):
        raise ValueError("SAVE_PDF must be True or False.")
    _figure_options = (int(dpi), vector)


def save_figure(fig, folder, name):
    """Save a displayed figure as a PNG (300 dpi by default) and optionally as PDF.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save; this changes no calculations.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    name : str
        Simple filename including extension, e.g. modal_results.png, within the
        chosen run folder.
    
    Returns
    -------
    None
        Saves into the existing run directory; repeating a filename replaces that image.
    """
    dpi, vector = getattr(fig, "_sripple_export", _figure_options)
    target = Path(folder) / name
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    if vector:
        fig.savefig(target.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight", facecolor="white")


def mode_citation(profile, source_direction, sensor=None):
    """Return the method and software credits for this run.

    Parameters
    ----------
    profile : SeabedProfile
        The presence of a water layer selects the Scholte-wave credit.
    source_direction : str
        Vertical or radial point force.
    sensor : str or None, optional
        Selected component. None describes the exported coefficient table.

    Returns
    -------
    str
        Citation guidance for the selected source and receiver.
    """
    from sripple import __version__

    software = f"Abbas, Aser (2026). SRipple (Version {__version__}) [Computer software]. Zenodo (all versions). https://doi.org/10.5281/zenodo.25410572"
    vertical = (
        "Bhaumik and Cox (2026), Eqs. 7–8, https://arxiv.org/abs/2611.19591"
        " for the predominant vertical Rayleigh mode under a vertical force."
    )
    if profile.water is not None:
        return (
            "Scholte waves. Cite SRipple for the coupled calculation and sensor-specific mode selection. "
            + software
        )
    if source_direction == "vertical" and sensor == "uz":
        return "Rayleigh waves. Cite " + vertical + " Cite the software as well. " + software
    extra = (
        " For the vertical receiver only, cite " + vertical
        if source_direction == "vertical" and sensor is None
        else ""
    )
    return "Rayleigh waves. Cite SRipple for sensor and source extensions. " + software + extra


def export_modes(result, folder, *, allow_unchecked=False):
    """Save a modal archive and summary files, then verify reload.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    
    Returns
    -------
    ModalResult
        Reloaded result checked against the original arrays.
    """
    from sripple import load_result

    require_result(result, allow_unchecked=allow_unchecked)
    path = folder / "modal_results.spm"
    result.save(path)
    restored = load_result(path)
    for name in ["frequency", "velocity", "attenuation", "tracking_ok", "elastic_rank"]:
        np.testing.assert_array_equal(getattr(result, name), getattr(restored, name))
    for sensor in result.amplitude:
        np.testing.assert_array_equal(result.amplitude[sensor], restored.amplitude[sensor])
    (folder / "MODE_CITATIONS.txt").write_text(
        mode_citation(result.profile, result.source_direction) + "\n", encoding="utf-8"
    )
    with (folder / "modal_results.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frequency_Hz",
                "elastic_rank",
                "velocity_m_s",
                "attenuation_Np_m",
                *result.amplitude,
                "accuracy_status",
                "source_direction",
            ]
        )
        for i, f in enumerate(result.frequency):
            for j in np.flatnonzero(np.isfinite(result.velocity[i])):
                coefficients = [result.amplitude[s][i, j] for s in result.amplitude]
                writer.writerow(
                    [
                        f,
                        int(result.elastic_rank[i, j]),
                        result.velocity[i, j],
                        result.attenuation[i, j],
                        *[float(v) if np.isfinite(v) else "" for v in coefficients],
                        accuracy_label(result),
                        result.source_direction,
                    ]
                )
    if "branch_tracking" in (result.diagnostics or {}):
        tracking = restored.diagnostics["branch_tracking"]
        table = tracking["samples"]
        with (folder / "speed_ranks.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "frequency_Hz",
                    "speed_rank",
                    "branch_id",
                    "velocity_m_s",
                    "attenuation_Np_m",
                    "requested",
                ]
            )
            f, v, a, b = _speed_columns(restored)
            requested = set(restored.frequency)
            for i, j in zip(*np.where(b >= 0)):
                writer.writerow([f[i], j, b[i, j], v[i, j], a[i, j], f[i] in requested])
        with (folder / "branch_starts.csv").open("x", newline="", encoding="utf-8") as stream:
            fields = [
                "branch_id",
                "lower_hz",
                "upper_hz",
                "elastic_rank",
                "velocity_m_s",
                "attenuation_np_m",
                "mesh_checked",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(tracking.get("seed_starts", []))
        rejected = [h for h in tracking["refinement"] if h["action"] == "new_seed_rejected"]
        if rejected:
            with (folder / "branch_rejections.csv").open(
                "x", newline="", encoding="utf-8"
            ) as stream:
                fields = [
                    "left",
                    "right",
                    "frequency",
                    "elastic_rank",
                    "real_k",
                    "attenuation_np_m",
                    "message",
                ]
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rejected)
        with (folder / "branch_tracking.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "frequency_Hz",
                    "branch_id",
                    "elastic_rank",
                    "velocity_m_s",
                    "real_k_rad_m",
                    "attenuation_Np_m",
                    "requested",
                    "mesh_checked",
                    "shape_status",
                    "mac",
                    "relative_step",
                    "margin",
                ]
            )
            for i, k in enumerate(table["k"]):
                f = table["frequency"][i]
                writer.writerow(
                    [
                        f,
                        table["branch_id"][i],
                        table["elastic_rank"][i],
                        2 * np.pi * f / k.real,
                        k.real,
                        k.imag,
                        *[
                            table[key][i]
                            for key in (
                                "requested",
                                "mesh_checked",
                                "shape_status",
                                "mac",
                                "relative_step",
                                "margin",
                            )
                        ],
                    ]
                )
    notice(
        "Saved and reloaded the complete modal result. "
        + accuracy_label(result)
        + ". Output folder: "
        + str(folder),
        "success" if accuracy_checked(result) else "warning",
    )
    return restored


def compare_sensors(
    result,
    *,
    allow_unchecked=False,
    mode_alpha=0.25,
    max_modes=None,
    mode_order="branch",
    frequency_limits=None,
    frequency_scale="linear",
    velocity_limits=None,
    velocity_scale="linear",
    attenuation_limits=None,
    attenuation_scale="linear",
):
    """Compare sensor-selected speed and attenuation over theoretical modes.
    
    Parameters
    ----------
    mode_order : {'branch', 'speed'}, optional
        Follow tracked branches or sort each frequency by damped phase speed.
        In speed order V0 is slowest. A change of branch interrupts the line.
    max_modes : int or None, optional
        Display the first N curves in the selected order.
        The coefficient panel uses speed rank in speed view and elastic rank otherwise. Selection and
        normalization always include all modes. None displays everything.
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    mode_alpha : float, optional
        Default: 0.25.
        Theoretical-mode opacity from 0 (hidden) to 1 (opaque).
    frequency_limits : pair of float or None, optional
        Default: None.
        Displayed (f_min, f_max) in Hz; None uses the calculated range. Bounds
        must increase and be positive for log scaling.
    frequency_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Frequency-axis scale; log requires positive frequencies.
    velocity_limits : pair of float or None, optional
        Default: None.
        Displayed phase-speed bounds in m/s; None uses automatic bounds.
        Positive bounds are needed for log scaling.
    velocity_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Phase-speed-axis scale; log requires positive values and bounds.
    attenuation_limits : pair of float or None, optional
        Default: None.
        Displayed spatial-attenuation bounds in Np/m; None uses automatic
        bounds. Positive bounds are needed for log scaling.
    attenuation_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Attenuation-axis scale. Log shows positive values only; linear displays
        elastic zero attenuation.
    
    Returns
    -------
    matplotlib.figure.Figure
        Two panels with distinct sensor selections.
    
    Notes
    -----
    Sensor-selected phase speed and attenuation over faint theoretical modes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    require_result(result, allow_unchecked=allow_unchecked)
    if not np.isfinite(mode_alpha) or not 0 <= mode_alpha <= 1:
        raise ValueError("mode_alpha must be between 0 and 1")
    max_modes = _mode_limit(max_modes)
    xlimits = _plot_limits(frequency_limits, "Frequency", frequency_scale)
    vlimits = _plot_limits(velocity_limits, "Velocity", velocity_scale)
    alimits = _plot_limits(attenuation_limits, "Attenuation", attenuation_scale)
    if attenuation_scale == "log" and not np.any(
        np.isfinite(result.attenuation) & (result.attenuation > 0)
    ):
        raise ValueError(
            "Log attenuation requires positive attenuation. Use linear for an elastic result."
        )
    sensors = [
        sensor
        for sensor in SENSOR_LABELS
        if sensor in result.amplitude and not (sensor == "p" and result.profile.water is None)
    ]
    if not sensors:
        raise ValueError(
            "Sensor comparison requires modal coefficients; amplitudes=False cannot supply them"
        )
    f, indices = np.unique(result.frequency, return_index=True)
    if frequency_scale == "log" and np.any(f <= 0):
        raise ValueError("Log frequency requires positive frequencies")
    if xlimits is None:
        edge = _frequency_edges(f, frequency_scale)
        xlimits = (float(f[0]), float(f[-1])) if len(f) > 1 else (float(edge[0]), float(edge[-1]))

    def visible(values):
        return np.where(values > 0, values, np.nan) if attenuation_scale == "log" else values

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    tracking = (result.diagnostics or {}).get("branch_tracking")
    for _j, x, v, a, _ in _segments(result, max_modes, mode_order):
        axes[0].plot(
            x,
            v,
            "." if mode_order == "speed" and not tracking else "-",
            color=".35",
            alpha=mode_alpha,
            lw=1.1,
            zorder=1,
            label="_theoretical_mode",
        )
        axes[1].plot(
            x,
            visible(a),
            "." if mode_order == "speed" and not tracking else "-",
            color=".35",
            alpha=mode_alpha,
            lw=1.1,
            zorder=1,
            label="_theoretical_mode",
        )
    styles = {
        "uz": ("#0072b2", "o", "-"),
        "ux": ("#d55e00", "s", "--"),
        "p": ("#cc79a7", "^", "-."),
        "exx": ("#009e73", "D", ":"),
    }
    handles = []
    marker_step = max(4, len(f) // 14)
    for order, sensor in enumerate(sensors):
        velocity, rank = result.predominant(sensor)
        attenuation = np.full(len(result.frequency), np.nan)
        valid = np.isfinite(rank)
        attenuation[valid] = result.attenuation[np.flatnonzero(valid), rank[valid].astype(int)]
        colour, marker, linestyle = styles[sensor]
        mark = np.arange(order % marker_step, len(f), marker_step)
        if tracking:
            linestyle = "None"
            mark = np.arange(len(f))
        for ax, values in zip(axes, (velocity[indices], visible(attenuation[indices]))):
            ax.plot(
                f, values, color=colour, ls=linestyle, lw=1.8, zorder=3, label=SENSOR_LABELS[sensor]
            )
            # Different sizes keep coincident picks visible without shifting data.
            ax.scatter(
                f[mark],
                values[mark],
                marker=marker,
                s=(46, 23, 14, 8)[order],
                facecolors="none",
                edgecolors=colour,
                linewidths=0.95,
                zorder=4,
            )
        handles.append(
            Line2D(
                [],
                [],
                color=colour,
                ls=linestyle,
                marker=marker,
                markerfacecolor="white",
                lw=1.8,
                label=SENSOR_LABELS[sensor],
            )
        )
    count = tracking["branch_count"] if tracking else result.velocity.shape[1]
    if mode_order == "speed":
        count = _speed_columns(result)[1].shape[1]
    curve_label = (
        "All theoretical modes"
        if max_modes is None or max_modes >= count
        else f"First {max_modes} of {count} curves"
    )
    handles.append(
        Line2D(
            [],
            [],
            marker="." if mode_order == "speed" and not tracking else None,
            ls="None" if mode_order == "speed" and not tracking else "-",
            color=".35",
            alpha=mode_alpha,
            lw=1.1,
            label=curve_label,
        )
    )
    axes[0].set(
        ylabel="Selected phase speed (m/s)",
        title="Sensor-selected phase velocity",
        yscale=velocity_scale,
    )
    axes[1].set(
        ylabel="Attenuation (Np/m)",
        title="Attenuation of each sensor-selected mode",
        yscale=attenuation_scale,
    )
    if vlimits is not None:
        axes[0].set_ylim(vlimits)
    if alimits is not None:
        axes[1].set_ylim(alimits)
    for ax in axes:
        ax.set(xlabel="Frequency (Hz)", xscale=frequency_scale, xlim=xlimits)
        ax.grid(alpha=0.2)
    axes[0].set_gid("sensor_phase_velocity")
    axes[1].set_gid("sensor_attenuation")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=9)
    fig.suptitle("Sensor-dependent predominant modes\n" + accuracy_label(result), fontsize=11)
    fig.tight_layout(rect=(0, 0.16, 1, 0.94))
    return fig


def gauge_comparison(result, lengths=(None, 2.0, 5.0, 10.0), *, allow_unchecked=False):
    """Compare inline-strain mode selection for several DAS gauges.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    lengths : sequence of float or None, optional
        Default: (None, 2.0, 5.0, 10.0).
        Positive gauge lengths in metres; None means point strain.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    
    Returns
    -------
    matplotlib.figure.Figure
        Selected speed versus frequency for each gauge.
    """
    import matplotlib.pyplot as plt

    require_result(result, allow_unchecked=allow_unchecked)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for index, length in enumerate(lengths):
        v, _ = result.predominant("exx", gauge_length=length)
        ax.plot(
            result.frequency,
            v,
            ls="none",
            marker=("o", "s", "^", "D")[index % 4],
            mfc="none",
            ms=(6.5, 4.5, 3, 2)[index % 4],
            mew=0.85,
            label="Point strain" if length is None else f"{length:g} m gauge",
        )
    ax.set(
        xlabel="Frequency (Hz)", ylabel="Selected phase speed (m/s)", title="DAS gauge averaging"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle(accuracy_label(result), fontsize=10)
    fig.tight_layout()
    return fig


def elastic_reference_plot(
    profile, frequencies_hz, max_seconds=180.0, *, accuracy_checks=True, preview_mesh=None
):
    """Remove damping and compare modes with the disba elastic solver.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    max_seconds : float or None, optional
        Default: 180.0.
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    accuracy_checks : bool, optional
        Default: True.
        True refines solid, water and half-space meshes and compares speed,
        attenuation and requested coefficients. False uses one mesh and labels
        an unchecked preview. Input and branch-tracking checks remain active.
    preview_mesh : MeshOptions or None, optional
        Default: None.
        Mesh used only with accuracy_checks=False. None uses
        MeshOptions.for_profile with max_dof=1200. Finer meshes generally cost more time and
        memory.
    
    Returns
    -------
    matplotlib.figure.Figure
        Elastic phase speeds; attenuation is not validated.
    """
    import matplotlib.pyplot as plt

    try:
        from disba import PhaseDispersion
    except ImportError as error:
        raise ImportError(
            "This optional comparison requires disba. Install the package test extra, or set RUN_ELASTIC_REFERENCE=False."
        ) from error
    elastic = profile.elastic()
    checked = run_modes(
        elastic,
        frequencies_hz,
        max_seconds=max_seconds,
        amplitudes=False,
        accuracy_checks=accuracy_checks,
        preview_mesh=preview_mesh,
    )
    rows = []
    if elastic.water is not None:
        rows.append([elastic.water.depth, elastic.water.sound_speed, 0.0, elastic.water.density])
    rows.extend([[m.thickness, m.vp, m.vs, m.density] for m in elastic.layers])
    hs = elastic.halfspace
    rows.append([0.0, hs.vp, hs.vs, hs.density])
    model = np.array(rows) / 1000.0
    solver = PhaseDispersion(*model.T, algorithm="dunkin", dc=0.0001)
    periods = np.sort(1 / np.asarray(frequencies_hz))
    fig, ax = plt.subplots(figsize=(8, 3.7))
    n = min(3, checked.velocity.shape[1])
    for j in range(n):
        ax.plot(
            checked.frequency,
            checked.velocity[:, j],
            "-",
            color="0.65",
            label=("Checked elastic modes" if accuracy_checks else "Preview elastic modes")
            if j == 0
            else None,
        )
        curve = solver(periods, mode=j, wave="rayleigh")
        ax.plot(1 / curve.period, curve.velocity * 1000.0, ".", label="disba M" + str(j))
    ax.set(
        xlabel="Frequency (Hz)",
        ylabel="Elastic phase speed (m/s)",
        title="Same model and water properties, with damping removed",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle(accuracy_label(checked), fontsize=10)
    fig.tight_layout()
    return fig


def run_spectra(profile, frequencies_hz, offsets_m, *, rtol=1e-4, max_seconds=None):
    """Calculate vertical-source vertical-displacement transfer spectra.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    offsets_m : array_like, shape (nr,)
        Positive source-receiver distances r in metres, rather than signed x
        coordinates.
    rtol : float, optional
        Default: 0.0001.
        Positive dimensionless relative integration tolerance. Smaller values
        generally require more samples; this controls numerical convergence, not
        uncertainty in soil properties.
    max_seconds : float or None, optional
        Default: None (no deadline).
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    
    Returns
    -------
    tuple
        Complex spectra (nf, nr) per unit force and integration diagnostics.
    """
    from sripple import RunControl, synthetic_vertical_records

    from .._waveform_checks import synthesis_damping

    synthesis_damping(profile, None)
    progress = _Progress("Synthetic spectra")
    control = RunControl(max_seconds=max_seconds)
    rows = []
    records = []
    try:
        for i, f in enumerate(frequencies_hz):
            control.check()
            progress.text(f"{i + 1}/{len(frequencies_hz)} frequencies; {f:g} Hz")
            resolved = profile.at_frequency(f)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                values, info = synthetic_vertical_records(
                    resolved, [f], offsets_m, rtol=rtol, return_info=True
                )
            record = info[0]
            if not (
                record["range_converged"] and record["step_converged"] and np.isfinite(values).all()
            ):
                raise RuntimeError(
                    f"Synthesis at {f:g} Hz is not verified. Change the accuracy/work settings before using these spectra."
                )
            unexpected = [str(item.message) for item in caught]
            if unexpected:
                raise RuntimeError("Numerical warning during synthesis: " + "; ".join(unexpected))
            rows.append(values[0])
            records.append(record)
            control.check()
    except BaseException:
        progress.done("stopped; spectra not accepted")
        raise
    progress.done("all frequency range and spacing checks passed")
    return np.asarray(rows), records


def check_acquisition(
    frequencies_hz,
    offsets_m,
    modal_result,
    *,
    peak_hz,
    delay_s,
    velocity_min=None,
    velocity_max=None,
    velocity_step=1.0,
):
    """Check basic acquisition sampling and construct a trial-speed grid.
    
    Parameters
    ----------
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    offsets_m : array_like, shape (nr,)
        Positive source-receiver distances r in metres, rather than signed x
        coordinates.
    modal_result : ModalResult
        Verified modes supplying speed bounds.
    peak_hz : float
        Source peak frequency, Hz.
    delay_s : float
        Source delay, seconds, in the arrival-window estimate.
    velocity_min : float or None, optional
        Default: None.
        Minimum trial speed in m/s; None derives it from modes.
    velocity_max : float or None, optional
        Default: None.
        Maximum trial speed in m/s; None derives it from modes.
    velocity_step : float, optional
        Default: 1.0.
        Positive trial-speed increment, m/s.
    
    Returns
    -------
    ndarray
        Trial phase speeds in m/s; unsuitable sampling raises.
    """
    f = real_coordinates(frequencies_hz, "frequencies_hz")
    offsets = real_coordinates(offsets_m, "offsets_m")
    if not np.isfinite(f).all() or not np.isfinite(offsets).all():
        raise ValueError("Frequencies and receiver offsets must be finite.")
    if f.ndim != 1 or len(f) < 2 or f[0] <= 0 or not np.allclose(np.diff(f), f[0]):
        raise ValueError("Use frequencies df, 2*df, ..., fmax with positive df")
    if (
        offsets.ndim != 1
        or len(offsets) < 3
        or np.any(offsets <= 0)
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("Use at least three positive, increasing receiver offsets")
    peak_hz = _positive_scalar(peak_hz, "peak_hz")
    velocity_step = _positive_scalar(velocity_step, "velocity_step")
    delay_s = _real_scalar(delay_s, "delay_s")
    if delay_s < 0:
        raise ValueError("Check the wavelet, delay and positive velocity-grid step")
    require_verified(modal_result)
    v = modal_result.velocity[np.isfinite(modal_result.velocity)]
    low = float(np.floor(0.85 * v.min())) if velocity_min is None else _positive_scalar(velocity_min, "velocity_min")
    high = float(np.ceil(1.1 * v.max())) if velocity_max is None else _positive_scalar(velocity_max, "velocity_max")
    if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high):
        raise ValueError("Velocity plot bounds must be positive and increasing")
    if np.max(np.diff(offsets)) > low / (2 * f.max()):
        raise ValueError(
            "Receiver spacing is too large for the plotted velocity/frequency range. Reduce receiver spacing or fmax."
        )
    estimated = delay_s + offsets.max() / v.min() + 3 / peak_hz
    if 1 / f[0] <= estimated:
        raise ValueError(
            f"Record length {1 / f[0]:g} s is too short for the estimated arrival/window {estimated:.2f} s. Reduce df."
        )
    if f.max() < 2.5 * peak_hz:
        raise ValueError(
            "Increase fmax or reduce the wavelet peak frequency to include its spectral band"
        )
    table(
        "Sampling checks",
        ["Quantity", "Value"],
        [
            ["Record length (s)", f"{1 / f[0]:g}"],
            ["Time step (s)", f"{1 / (2 * f.max()):.5f}"],
            ["Estimated arrival + wavelet window (s)", f"{estimated:.3f}"],
            ["Receivers", len(offsets)],
            ["Aperture (m)", f"{np.ptp(offsets):g}"],
            ["Velocity image range (m/s)", f"{low:g} to {high:g}"],
        ],
    )
    return _velocity_grid(low, high, velocity_step)


def _velocity_grid(low, high, step):
    """Bound the work and never exceed the requested maximum trial speed."""
    low = _positive_scalar(low, "velocity_min")
    high = _positive_scalar(high, "velocity_max")
    step = _positive_scalar(step, "velocity_step")
    if high <= low:
        raise ValueError("Dispersion velocity bounds must be positive and increasing.")
    if step > high - low:
        raise ValueError(
            "IMAGE_VELOCITY_STEP_M_S exceeds the plotted range. Reduce it to sample at least two velocities."
        )
    steps = (high - low) / step
    if steps > 10000:
        raise ValueError("Too many trial velocities; increase velocity_step")
    count = int(np.floor(np.nextafter(steps, np.inf)))
    grid = low + np.arange(count + 1) * step
    if grid[-1] > high:
        if grid[-1] > np.nextafter(high, np.inf):
            grid = grid[:-1]
        else:
            grid[-1] = high
    if len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("Choose a larger velocity step to give distinct trial speeds.")
    return grid


def compare_spectra(base, fine):
    """Measure the largest scaled spectrum difference at each frequency.
    
    Parameters
    ----------
    base : complex ndarray
        Original (nf, nr) spectra.
    fine : complex ndarray
        Refined spectra with the same shape.
    
    Returns
    -------
    ndarray, shape (nf,)
        Relative change over receivers with a small-amplitude floor.
    """
    base, fine = np.asarray(base), np.asarray(fine)
    if base.shape != fine.shape or base.ndim != 2 or not base.size:
        raise ValueError("Both spectra need matching, nonempty frequency and receiver dimensions.")
    if not np.isfinite(base).all() or not np.isfinite(fine).all():
        raise ValueError("Spectra must contain finite samples.")
    scale = np.maximum(abs(fine), 1e-6 * np.max(abs(fine), axis=1, keepdims=True))
    # A zero reference row agrees only with another all-zero row. Any
    # nonzero discrepancy has no finite relative error and fails a tolerance check.
    delta = abs(base - fine)
    error = np.where(delta == 0, 0.0, np.inf)
    np.divide(delta, scale, out=error, where=scale > 0)
    return np.max(error, axis=1)


def plot_records(time_s, traces, offsets_m):
    """Display normalized vertical records as an offset-time waterfall.
    
    Parameters
    ----------
    time_s : array_like
        Time samples, seconds, shape (nt,).
    traces : ndarray
        Vertical records, shape (nt, nr).
    offsets_m : array_like, shape (nr,)
        Positive source-receiver distances r in metres, rather than signed x
        coordinates.
    
    Returns
    -------
    matplotlib.figure.Figure
        Display scaling leaves physical traces unchanged.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    spacing = float(np.min(np.diff(offsets_m)))
    # Sparse display only; beamforming continues to use every receiver.
    for j in range(0, len(offsets_m), max(1, len(offsets_m) // 20)):
        trace = traces[:, j]
        peak = np.max(abs(trace))
        if peak > 0:
            ax.plot(offsets_m[j] + 0.7 * spacing * trace / peak, time_s, color="0.2", lw=0.7)
    ax.set(
        xlabel="Offset (m)",
        ylabel="Time (s)",
        title="Vertical displacement - each trace normalized for display",
        ylim=(time_s[-1], 0),
    )
    fig.tight_layout()
    return fig


def _screen_image_picks(picks, frequencies, offsets, velocities, min_aperture_wavelengths=1.0):
    """Screen image markers by aperture/wavelength and trial-grid boundaries.

    This is a plotting heuristic, not a measurement uncertainty estimate.
    The power image and underlying simulated records are not modified.
    """
    min_aperture_wavelengths = _real_scalar(min_aperture_wavelengths, "min_aperture_wavelengths")
    if min_aperture_wavelengths < 0:
        raise ValueError("min_aperture_wavelengths must be finite and nonnegative")
    picks = np.asarray(picks, float)
    f = np.asarray(frequencies, float)
    v = np.asarray(velocities, float)
    aperture = float(np.ptp(offsets))
    cycles = np.divide(
        f * aperture, picks, out=np.zeros_like(picks), where=np.isfinite(picks) & (picks > 0)
    )
    usable = (
        np.isfinite(picks) & (cycles >= min_aperture_wavelengths) & (picks > v[0]) & (picks < v[-1])
    )
    return np.where(usable, picks, np.nan), usable, cycles


def _modal_overlay(ax, modal, label, **style):
    """Follow tracked P–SV branches, retaining refined points and breaks."""
    if (modal.diagnostics or {}).get("branch_tracking") is not None:
        curves = ((f, v) for _, f, v, _, _ in _segments(modal))
    else:
        curves = ((modal.frequency, v) for v in modal.velocity.T)
    for i, (freq, speed) in enumerate(curves):
        marker = "." if np.isfinite(speed).sum() == 1 else None
        ax.plot(freq, speed, label=label if i == 0 else None, marker=marker, **style)


def dispersion_image(
    spectra,
    offsets_m,
    frequencies_hz,
    velocity_grid,
    modal_result,
    title="Dispersion image",
    *,
    min_aperture_wavelengths=1.0,
):
    """Plot receiver phase power and checked modal overlays.
    
    Parameters
    ----------
    spectra : complex ndarray, shape (nf, nr)
        Receiver spectra indexed by frequency then receiver, using exp(-i omega
        t). Check the producing function to distinguish unit-force transfer from
        source-weighted spectra.
    offsets_m : array_like, shape (nr,)
        Positive source-receiver distances r in metres, rather than signed x
        coordinates.
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    velocity_grid : array_like
        Increasing positive trial speeds in m/s.
    modal_result : ModalResult
        Verified P-SV modes for the same grid/model.
    title : str, optional
        Default: 'Dispersion image'.
        Figure title.
    min_aperture_wavelengths : float, optional
        Default: 1.0.
        Minimum wavelengths across the receiver aperture for displayed image
        picks. Default 1.0; 0 disables this aperture screen. Grid-boundary
        maxima remain hidden. This is a display heuristic, not a resolution
        guarantee. With one to two wavelengths across the aperture the
        array wavenumber resolution (about 2*pi/L) is comparable to the
        wavenumber itself, so displayed maxima there can still be biased;
        use 2 or more when markers will be interpreted as picks.
    
    Returns
    -------
    tuple
        Figure, raw power (nf, n_velocity), screened picks in m/s (NaN when hidden).
    """
    import matplotlib.pyplot as plt

    from sripple import fdbf_power, pick_maximum

    require_verified(modal_result)
    if not np.array_equal(modal_result.frequency, frequencies_hz):
        raise ValueError("Modal and image frequencies must match in value and order.")
    power = fdbf_power(spectra, offsets_m, frequencies_hz, velocity_grid)
    raw_picks = pick_maximum(power, velocity_grid)
    picks, _usable, _cycles = _screen_image_picks(
        raw_picks, frequencies_hz, offsets_m, velocity_grid, min_aperture_wavelengths
    )
    maximum = power.max(axis=1, keepdims=True)
    normalized = np.divide(power, maximum, out=np.zeros_like(power), where=maximum > 0)
    fig, ax = plt.subplots(figsize=(9, 4.1))
    image = ax.pcolormesh(
        frequencies_hz, velocity_grid, normalized.T, cmap="Greys", vmin=0, vmax=1, shading="nearest"
    )
    _modal_overlay(ax, modal_result, "Checked modal speeds", color="#3996b8", lw=1)
    pred, _ = modal_result.predominant("uz")
    ax.plot(frequencies_hz, pred, "o", color="#0b6d3c", ms=4, label="Largest modal coefficient")
    ax.plot(frequencies_hz, picks, "x", color="#cf4a31", ms=4, label="Image maximum")
    ax.set(
        xlabel="Frequency (Hz)",
        ylabel="Phase speed (m/s)",
        title=title,
        ylim=(velocity_grid[0], velocity_grid[-1]),
    )
    ax.legend(fontsize=8, loc="upper right")
    fig.colorbar(image, ax=ax, label="Normalized image power")
    fig.tight_layout()
    return fig, power, picks


def export_spectra(folder, frequencies_hz, offsets_m, spectra, time_s, traces, records, settings):
    """Save spectra, records and checks, then verify reload.
    
    Parameters
    ----------
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    offsets_m : array_like, shape (nr,)
        Positive source-receiver distances r in metres, rather than signed x
        coordinates.
    spectra : complex ndarray, shape (nf, nr)
        Receiver spectra indexed by frequency then receiver, using exp(-i omega
        t). Check the producing function to distinguish unit-force transfer from
        source-weighted spectra.
    time_s : array_like
        Time samples, seconds.
    traces : ndarray
        Records, shape (nt, nr).
    records : list of dict
        Integration checks, one per frequency.
    settings : dict
        JSON-compatible source/model/numerical settings.
    
    Returns
    -------
    None
        Writes synthetic_records.npz and synthetic_settings.json.
    """
    with (folder / "synthetic_records.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            frequency_hz=frequencies_hz,
            offsets_m=offsets_m,
            spectra=spectra,
            time_s=time_s,
            traces=traces,
        )
    payload = {"settings": settings, "integration_checks": records}
    (folder / "synthetic_settings.json").write_bytes(
        json.dumps(payload, indent=2, allow_nan=False, default=_json_scalar).encode("utf-8")
    )
    with np.load(folder / "synthetic_records.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["spectra"], spectra)
        np.testing.assert_array_equal(stored["traces"], traces)
    notice(
        "Synthetic spectra, traces, model settings and numerical checks saved in " + str(folder),
        "success",
    )


def run_continuum_comparison(modal, *, max_seconds=180.0, allow_unchecked=False):
    """Refine seeded P-SV roots independently without a depth mesh.
    
    Parameters
    ----------
    modal : ModalResult
        P-SV modes supplying model and complex-wavenumber seeds. Continuum
        checks refine these seeds; they do not discover missing modes.
    max_seconds : float or None, optional
        Default: 180.0.
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    
    Returns
    -------
    ContinuumResult
        Accepted roots and per-mode speed/attenuation agreement flags.
    """
    from sripple import RunControl, verify_modes

    require_result(modal, allow_unchecked=allow_unchecked)
    progress = _Progress("Continuum velocity and attenuation reference")

    def update(event):
        if event["phase"] == "continuum_mode_started":
            progress.text(f"{event['frequency']:g} Hz; mode M{event['mode']}")

    try:
        result = verify_modes(
            modal, strict=False, control=RunControl(progress=update, max_seconds=max_seconds)
        )
    except BaseException:
        progress.done("stopped; no new reference accepted")
        raise
    requested = np.isfinite(result.seed_wavenumber)
    count = int(requested.sum())
    accepted = int(result.accepted.sum())
    agree = int(result.agreement.sum())
    rows = []
    for i, j in np.argwhere(requested):
        good = bool(result.accepted[i, j])
        status = (
            (
                "within comparison targets"
                if result.agreement[i, j]
                else "outside comparison targets"
            )
            if good
            else str(result.messages[i, j])
        )
        rows.append(
            [
                f"{result.frequency[i]:g}",
                "M" + str(j),
                f"{modal.velocity[i, j]:.6g}",
                f"{result.velocity[i, j]:.6g}" if good else "-",
                f"{modal.attenuation[i, j]:.6g}",
                f"{result.attenuation[i, j]:.6g}" if good else "-",
                status,
            ]
        )
    table(
        "Same-model continuum comparison",
        [
            "Hz",
            "Mode",
            "TLM speed (m/s)",
            "Continuum speed (m/s)",
            "TLM attenuation (Np/m)",
            "Continuum attenuation (Np/m)",
            "Status",
        ],
        rows,
    )
    progress.done(f"{accepted}/{count} roots accepted; {agree}/{count} within comparison targets")
    notice(
        "Continuum reference: "
        + str(accepted)
        + "/"
        + str(count)
        + " roots accepted; "
        + str(agree)
        + " within velocity/attenuation targets. This checks local seeded roots, not missing modes or predominant coefficients.",
        "success" if count > 0 and agree == count else "warning",
    )
    return result


def export_continuum(result, folder):
    """Save continuum roots and explicit comparison status.
    
    Parameters
    ----------
    result : ContinuumResult
        Local verification result; failed slots remain explicit.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    
    Returns
    -------
    None
        Writes NPZ, CSV and settings JSON.
    """
    numeric = folder / "continuum_reference.npz"
    with numeric.open("xb") as stream:
        np.savez_compressed(
            stream,
            frequency_hz=result.frequency,
            seed_wavenumber=result.seed_wavenumber,
            continuum_wavenumber=result.complex_wavenumber,
            accepted=result.accepted,
            residual=result.residual,
            relative_shift=result.relative_shift,
            relative_velocity_error=result.relative_velocity_error,
            attenuation_error=result.attenuation_error,
            agreement=result.agreement,
            messages=result.messages.astype(str),
        )
    with (folder / "continuum_comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frequency_Hz",
                "mode_rank",
                "seed_velocity_m_s",
                "continuum_velocity_m_s",
                "seed_attenuation_Np_m",
                "continuum_attenuation_Np_m",
                "boundary_residual",
                "relative_velocity_error",
                "attenuation_error_Np_m",
                "accepted",
                "within_comparison_targets",
                "status",
            ]
        )
        for i, j in np.argwhere(np.isfinite(result.seed_wavenumber)):
            values = [
                2 * np.pi * result.frequency[i] / result.seed_wavenumber[i, j].real,
                result.velocity[i, j],
                result.seed_wavenumber[i, j].imag,
                result.attenuation[i, j],
                result.residual[i, j],
                result.relative_velocity_error[i, j],
                result.attenuation_error[i, j],
            ]
            writer.writerow(
                [
                    result.frequency[i],
                    j,
                    *[float(v) if np.isfinite(v) else "" for v in values],
                    bool(result.accepted[i, j]),
                    bool(result.agreement[i, j]),
                    result.messages[i, j],
                ]
            )
    settings = {
        "package_version": result.run_metadata["package_version"],
        "profile": asdict(result.profile),
        "damping": result.damping,
        "options": asdict(result.options),
        "method": "continuum boundary matching",
        "seeds_from": "SRipple",
        "independent_mode_completeness_checked": False,
        "independent_predominant_amplitudes_checked": False,
    }
    (folder / "continuum_settings.json").write_bytes(
        json.dumps(settings, indent=2, allow_nan=False, default=_json_scalar).encode("utf-8")
    )
    with np.load(numeric, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["continuum_wavenumber"], result.complex_wavenumber)
        np.testing.assert_array_equal(data["accepted"], result.accepted)


def build_mode_shape_plots(
    modal,
    folder,
    *,
    reference=None,
    frequency_hz=20.0,
    mode_ranks=None,
    max_depth=None,
    displacement_mode=None,
    phase_degrees=0.0,
    wavelengths=2.0,
    max_seconds=180.0,
    allow_unchecked=False,
):
    """Reconstruct P-SV shapes and save a relative displacement snapshot.
    
    Parameters
    ----------
    modal : ModalResult
        P-SV modes supplying model and complex-wavenumber seeds. Continuum
        checks refine these seeds; they do not discover missing modes.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    reference : ContinuumResult or None, optional
        Default: None.
        Matching continuum roots; None refines seeds at the selected frequency.
    frequency_hz : float, optional
        Default: 20.0.
        Requested positive frequency, Hz; nearest calculated frequency is used
        and reported.
    mode_ranks : sequence of int or None, optional
        Default: None.
        Zero-based local ranks M0, M1, ...; None uses the first three accepted
        ranks.
    max_depth : float or None, optional
        Default: None.
        Largest displayed depth in metres below seabed, extending below all
        finite layers. None chooses automatically; the physical half-space
        remains infinite.
    displacement_mode : int or None, optional
        Default: None.
        Snapshot rank; None uses the first plotted rank. The notebook can supply
        its sensor-selected rank.
    phase_degrees : float, optional
        Default: 0.0.
        Snapshot phase, degrees; 360 degrees is a period.
    wavelengths : float, optional
        Default: 2.0.
        Positive horizontal display span in wavelengths lambda=2*pi/Re(k).
    max_seconds : float or None, optional
        Default: 180.0.
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    allow_unchecked : bool, optional
        Default: False.
        True permits an explicitly produced notebook preview. False requires
        passed accuracy checks. This never turns a failed accuracy check into a
        pass.
    
    Returns
    -------
    tuple
        Shape figure, displacement figure, list of ModeShape objects, snapshot ModeShape.
    """
    from sripple import ContinuumError, RunControl, mode_shape, solve_continuum_modes
    from sripple.plotting import plot_displacement, plot_mode_shapes

    require_result(modal, allow_unchecked=allow_unchecked)
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("MODE_SHAPE_FREQUENCY_HZ must be positive and finite")
    index = int(np.argmin(abs(modal.frequency - frequency_hz)))
    frequency = float(modal.frequency[index])
    damping = float((modal.run_metadata or {}).get("settings", {}).get("damping", 0.0) or 0.0)
    if reference is None:
        reference = solve_continuum_modes(
            modal.profile,
            [frequency],
            modal.complex_wavenumber[index],
            damping=damping,
            strict=False,
            control=RunControl(max_seconds=max_seconds),
        )
        row = 0
    else:
        if reference.profile != modal.profile or not np.array_equal(
            reference.frequency, modal.frequency
        ):
            raise ValueError("Shape reference does not match this modal result")
        row = index
    available = np.flatnonzero(reference.accepted[row])
    if mode_ranks is None:
        ranks = available[:3].tolist()
    else:
        ranks = []
        for rank in mode_ranks:
            if isinstance(rank, (bool, np.bool_)) or int(rank) != rank or rank < 0:
                raise ValueError("MODE_SHAPE_RANKS must contain nonnegative integer ranks")
            rank = int(rank)
            if rank not in available:
                raise ContinuumError(
                    "No accepted continuum root for requested M"
                    + str(rank)
                    + " at "
                    + str(frequency)
                    + " Hz"
                )
            if rank not in ranks:
                ranks.append(rank)
    if not ranks:
        raise ContinuumError("No accepted continuum shapes at the selected frequency")
    shapes = [mode_shape(reference, row, rank, max_depth=max_depth) for rank in ranks]
    # The caller supplies the sensor-selected rank explicitly when desired.
    selected = ranks[0] if displacement_mode is None else displacement_mode
    if (
        isinstance(selected, (bool, np.bool_))
        or int(selected) != selected
        or selected not in available
    ):
        raise ContinuumError("Requested displacement mode has no accepted continuum root")
    selected = int(selected)
    snapshot = next((shape for shape in shapes if shape.mode_index == selected), None)
    if snapshot is None:
        snapshot = mode_shape(reference, row, selected, max_depth=max_depth)
    fig = plot_mode_shapes(shapes)
    save_figure(fig, folder, "mode_shapes.png")
    displacement_fig, x, ux, uz = plot_displacement(
        snapshot, wavelengths=wavelengths, phase_degrees=phase_degrees
    )
    save_figure(displacement_fig, folder, "mode_displacement.png")
    with (folder / "mode_shapes.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            depth_m=shapes[0].depth,
            mode_ranks=np.array(ranks),
            frequency_hz=np.array(frequency),
            wavenumber=np.array([shape.wavenumber for shape in shapes]),
            ux=np.array([shape.ux for shape in shapes]),
            uz=np.array([shape.uz for shape in shapes]),
            snapshot_depth_m=snapshot.depth,
            snapshot_mode=np.array(selected),
            snapshot_wavenumber=np.array(snapshot.wavenumber),
            snapshot_x_m=x,
            snapshot_ux=ux,
            snapshot_uz=uz,
        )
    settings = {
        "requested_frequency_hz": float(frequency_hz),
        "actual_frequency_hz": frequency,
        "mode_ranks": ranks,
        "snapshot_mode": selected,
        "normalization": shapes[0].normalization,
        "phase_degrees": float(phase_degrees),
        "wavelengths": float(wavelengths),
        "source": "accepted continuum roots seeded from SRipple",
        "absolute_source_strength_included": False,
        "cylindrical_spreading_included": False,
    }
    (folder / "mode_shape_settings.json").write_bytes(
        json.dumps(settings, indent=2, allow_nan=False, default=_json_scalar).encode("utf-8")
    )
    notice(
        f"Mode shapes use {frequency:g} Hz (requested {frequency_hz:g} Hz). Each mode is normalized separately; these are not absolute displacement amplitudes."
    )
    return fig, displacement_fig, shapes, snapshot


def run_love_modes(profile, frequencies_hz, *, max_seconds=180.0):
    """Calculate checked transverse SH/Love modes in the layered solids.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    frequencies_hz : array_like, shape (nf,)
        Positive frequencies f in hertz (Hz). More distinct frequencies usually
        require more solves; repeated frequencies can be reused.
    max_seconds : float or None, optional
        Default: 180.0.
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    
    Returns
    -------
    LoveModeResult
        Speeds, attenuation, transverse coefficients and branch status. Trapped Love modes require a shear-wave guide.
    
    Notes
    -----
    Analytic Love roots with mandatory count, boundary and coefficient checks.
    """
    from sripple import RunControl, compute_love_modes

    progress = _Progress("SH / Love modes")

    def update(event):
        if event["phase"] == "love_frequency_finished":
            progress.text(f"{event['index'] + 1}/{event['count']} frequencies checked")

    try:
        result = compute_love_modes(
            profile, frequencies_hz, control=RunControl(progress=update, max_seconds=max_seconds)
        )
    except BaseException:
        progress.done("stopped; no new Love result accepted")
        raise
    progress.done(f"checked; {int(result.accepted.sum())} Love mode/frequency entries")
    excluded = int(np.sum(np.isin(result.branch_status, ["nondecaying", "nonpassive"])))
    if excluded:
        notice(
            f"{excluded} continued branch entries are non-decaying/nonpassive and are explicitly excluded from trapped Love curves. See the exported branch_status and messages.",
            "warning",
        )
    unranked = int(np.sum(np.asarray(result.branch_status).astype(str) == "unranked"))
    if unranked:
        notice(
            f"{unranked} accepted Love roots were recovered by frequency continuation but their local rank is ambiguous (status unranked); curves joining them by rank are not branch-continuous there.",
            "warning",
        )
    if not result.accepted.any():
        notice(
            "No trapped Love modes found in this model/band. Transverse SH/body-wave motion can still exist."
        )
    return result


def export_love(result, folder):
    """Save Love modes together with diagnostic exclusions and status.
    
    Parameters
    ----------
    result : LoveModeResult
        Verified result. Non-decaying diagnostic roots are not accepted trapped
        modes.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    
    Returns
    -------
    None
        Writes NPZ/CSV/JSON and verifies the numeric archive.
    
    Notes
    -----
    Save checked Love roots/coefficients and reload every array without pickle.
    """
    require_verified(result)
    folder = Path(folder)
    arrays = {
        "frequency_hz": result.frequency,
        "elastic_wavenumber": result.elastic_wavenumber,
        "complex_wavenumber": result.complex_wavenumber,
        "velocity_m_s": result.velocity,
        "attenuation_Np_m": result.attenuation,
        "coefficient_ut": result.amplitude["ut"],
        "residual": result.residual,
        "accepted": result.accepted,
        "messages": result.messages.astype(str),
        "branch_status": result.branch_status.astype(str),
        "tracked_wavenumber": result.tracked_wavenumber,
    }
    payload = {
        "profile": asdict(result.profile),
        "damping": result.damping,
        "options": asdict(result.options),
        "run_metadata": result.run_metadata,
        "diagnostics": result.diagnostics,
        "coefficient": "abs(k * residue(G_SH)); Love-only ranking; not the total transverse point-force field",
        "shapes": "relative solid displacement; normalization depends on plotted depth",
    }
    text = json.dumps(payload, indent=2, allow_nan=False, default=_json_scalar)
    with (folder / "love_modes.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    with (folder / "love_modes.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(folder / "love_modes.npz", allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value)
    with (folder / "love_modes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frequency_Hz",
                "local_elastic_Love_rank",
                "velocity_m_s",
                "attenuation_Np_m",
                "coefficient_ut",
                "boundary_residual",
                "accepted",
                "branch_status",
                "tracked_real_k",
                "tracked_imag_k",
            ]
        )
        for i, f in enumerate(result.frequency):
            for j in np.flatnonzero(np.isfinite(result.elastic_wavenumber[i])):
                writer.writerow(
                    [
                        f,
                        int(j),
                        result.velocity[i, j],
                        result.attenuation[i, j],
                        result.amplitude["ut"][i, j],
                        result.residual[i, j],
                        bool(result.accepted[i, j]),
                        str(result.branch_status[i, j]),
                        result.tracked_wavenumber[i, j].real,
                        result.tracked_wavenumber[i, j].imag,
                    ]
                )
    notice("Love roots, coefficients and checks saved/reloaded in " + str(folder), "success")
    return payload
