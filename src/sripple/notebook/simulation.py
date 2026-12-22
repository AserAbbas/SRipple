"""Simulation notebook workflow: shared responses, acquisition previews and exports.

Sources and receivers lie in the x-z plane. Positive depth is below the solid surface.
Vertical and inline sources use the same receiver types. Transverse
horizontal sources act in +y; their selected sensor components also use +y.
"""

import hashlib
import json
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .._waveform_checks import check_rtol, real_coordinates
from ..profile import _integer_count
from ..waveform_io import _check_depths
from . import helpers as ui

_IMPORTED_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
from sripple.waveform_io import SENSOR_TYPES, WaveformExportError, export_waveforms


def check_helpers():
    """Check that simulation helpers belong to this release and kernel.
    
    Returns
    -------
    None
        Raises RuntimeError if a restart is needed.
    """
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _IMPORTED_SHA:
        raise RuntimeError("Simulation helpers changed. Restart the kernel and Run All.")
    if ui.PACKAGE_DIR != Path(__file__).resolve().parents[1]:
        raise RuntimeError("Helpers belong to different releases. Restart the kernel.")


def receiver_groups(
    profile, groups, source_x_m=0.0, *, source_depth_m=0.0, source_direction="vertical"
):
    """Validate and copy source/receiver geometry and sensor settings.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Required fields: type, x_m. The label defaults to the sensor type.
        Types: vertical_displacement,
        radial_displacement (m); vertical_velocity, radial_velocity (m/s);
        vertical_acceleration, radial_acceleration (m/s^2); inline_strain
        (dimensionless), strain_rate (1/s); pressure (Pa);
        transverse_displacement (m), transverse_velocity (m/s),
        transverse_acceleration (m/s^2). Transverse force accepts transverse
        sensors only. Vertical and radial forces accept the other sensors.
        Pressure receivers must be at the seabed or in the water.
        Optional gauge_length_m=L>0 applies to strain/rate only:
        [ux(r+L/2)-ux(r-L/2)]/L; None is point strain. Positions x_m are signed
        absolute coordinates, not offsets.
    source_depth_m : float, optional
        Positive down from ground or seabed. Set depth_m in each group, scalar or per channel.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Coordinates lie in the x-z plane. Receivers cannot coincide with the source.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    list of dict
        Sorted positions, nonnegative offsets, component codes and units.
    
    Notes
    -----
    Copy and validate groups; x is signed position, offset is abs(x-source).
    """
    if not isinstance(source_direction, str) or source_direction not in (
        "vertical",
        "radial",
        "transverse",
    ):
        raise ValueError(
            "SOURCE_DIRECTION must be vertical, radial (inline +x) or transverse (+y)."
        )
    sx = real_coordinates(source_x_m, "source_x_m")
    if sx.ndim or not np.isfinite(sx):
        raise ValueError("source_x_m must be one finite number in metres")
    source_x_m = float(sx)
    if not groups:
        raise ValueError("Define at least one receiver group")
    result = []
    labels = set()
    for i, item in enumerate(groups):
        if not isinstance(item, dict) or not {"type", "x_m"} <= set(item):
            raise ValueError(
                f"Receiver group {i + 1} needs type and x_m. Supply positions in metres, e.g. x_m=[2, 4, 6]."
            )
        unknown = set(item) - {"label", "type", "x_m", "gauge_length_m", "depth_m"}
        if unknown:
            raise ValueError(
                f"Unknown receiver group field {unknown} in group {i + 1}. Use label, type, x_m, depth_m and optional gauge_length_m."
            )
        kind = item.get("type")
        label = str(item.get("label", kind))
        if kind not in SENSOR_TYPES:
            raise ValueError("Receiver type must be one of " + ", ".join(SENSOR_TYPES))
        if not label or label in labels:
            raise ValueError("Receiver group labels must be nonempty and unique")
        labels.add(label)
        x = real_coordinates(item["x_m"], "Receiver x_m").copy()
        if x.ndim != 1 or not x.size or not np.isfinite(x).all():
            raise ValueError("Each group needs finite x_m positions.")
        component, order, unit = SENSOR_TYPES[kind]
        gauge = item.get("gauge_length_m")
        from sripple.depth import positions

        r = abs(x - source_x_m)
        if np.any(r == 0) and np.all(np.asarray(item.get("depth_m", 0.0)) == source_depth_m):
            raise ValueError(
                f"{label}: A point receiver cannot coincide with the point source. Change x or depth."
            )
        _, _, z = positions(
            profile, r, source_depth_m, item.get("depth_m", 0.0), source_direction, (component,)
        )
        if len(np.unique(x)) == 1 and len(x) > 1 and len(np.unique(z)) == len(z):
            idx = np.argsort(z)
        elif len(np.unique(x)) == len(x):
            idx = np.argsort(x)
        else:
            raise ValueError(
                "Use distinct x_m positions or a vertical string with one x and distinct depths. Separate boreholes into groups."
            )
        x, r, z = x[idx], r[idx], z[idx]
        if (component == "ut") != (source_direction == "transverse"):
            raise ValueError(
                "Select transverse sensors for a transverse source; vertical/radial/strain/pressure sensors for a vertical or radial source"
            )
        if component == "p" and profile.water is None:
            raise ValueError("Pressure receivers require water")
        if gauge is not None:
            from sripple.tlm import _positive_gauge_length

            gauge = _positive_gauge_length(gauge)
            if component != "exx":
                raise ValueError("A positive gauge_length_m applies only to strain or strain_rate")
            if np.any(r <= gauge / 2):
                raise ValueError("A strain gauge cannot touch or cross the point source")
        result.append(
            {
                "label": label,
                "type": kind,
                "x_m": x,
                "depth_m": z,
                "offset_m": r,
                "component": component,
                "source_direction": source_direction,
                "source_side": np.where(x < source_x_m, -1.0, 1.0),
                "derivative_order": order,
                "unit": unit,
                "gauge_length_m": gauge,
            }
        )
    return result


def _plan(groups, *, with_depth=False):
    # A common offset does not imply a common Green function at different depths.
    pairs = set()
    endpoints = []
    for group in groups:
        r = group["offset_m"]
        z = group.get("depth_m", np.zeros_like(r))
        gauge = group["gauge_length_m"]
        left = list(zip(r if gauge is None else r - gauge / 2, z))
        right = [] if gauge is None else list(zip(r + gauge / 2, z))
        pairs.update(left)
        pairs.update(right)
        endpoints.append((group["component"] if gauge is None else "ux", left, right, gauge))
    lookup = {pair: i for i, pair in enumerate(sorted(pairs))}
    mapping = tuple(
        (c, tuple(map(lookup.get, left)), tuple(map(lookup.get, right)) if right else None, gauge)
        for c, left, right, gauge in endpoints
    )
    offsets, depths = np.array(list(lookup)).T
    base = offsets, tuple(sorted({v[0] for v in mapping})), mapping
    return (*base, depths) if with_depth else base


def _partition(groups):
    pressure = [i for i, g in enumerate(groups) if g["component"] == "p"]
    solids = [i for i, g in enumerate(groups) if g["component"] != "p"]
    if pressure and solids and any(np.any(g.get("depth_m", 0.0)) for g in groups):
        return [pressure, solids]


def _mapped(data, mapping):
    out = {}
    for i, (component, left, right, gauge) in enumerate(mapping):
        value = data[component][list(left)]
        if right is not None:
            value = (data[component][list(right)] - value) / gauge
        out[str(i)] = value
    return out


class ResponseCache:
    """Bounded in-memory cache of converged mechanical transfer responses.
    
    Parameters
    ----------
    max_bytes : int, optional
        Positive approximate memory budget in bytes; default 128*1024**2 (128 MiB).
        Least recently used entries are discarded when this budget is reached.
    
    Notes
    -----
    Keys include model, force direction, geometry, components, gauges and numerical
    settings. Waveform, amplitude and temporal derivatives are excluded for reuse.
    Only complete successful calculations enter the cache. Restart for a fresh cache.
    """

    def __init__(self, max_bytes=128 * 1024**2):
        self.max_bytes = _integer_count(max_bytes, "max_bytes")
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, key):
        if key not in self.entries:
            return None
        data, info, size = self.entries.pop(key)
        self.entries[key] = (data, info, size)
        return {c: a.copy() for c, a in data.items()}, deepcopy(info)

    def put(self, key, data, info):
        size = (
            sum(a.nbytes for a in data.values())
            + len(json.dumps(info, default=ui._json_scalar))
            + 256
        )
        if size > self.max_bytes:
            return
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[2]
        while self.entries and self.bytes + size > self.max_bytes:
            self.bytes -= self.entries.popitem(last=False)[1][2]
        self.entries[key] = ({c: a.copy() for c, a in data.items()}, deepcopy(info), size)
        self.bytes += size


def _validate_run_limits(rtol, max_refine, max_samples):
    # A complete cache hit bypasses the solver. Validate before any coercion
    # or dictionary lookup so invalid inputs fail identically on a repeat.
    check_rtol(rtol)
    for field, value, minimum in (("max_refine", max_refine, 1), ("max_samples", max_samples, 32)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or int(value) != value
            or value < minimum
        ):
            raise ValueError(f"{field} must be a whole number of at least {minimum}.")


def run_simulation(
    profile,
    groups,
    source,
    *,
    source_x_m=0.0,
    source_depth_m=0.0,
    rtol=1e-4,
    max_refine=10,
    max_samples=2000000,
    max_seconds=None,
    cache=None,
    progress=None,
    source_direction="vertical",
):
    """Compute shared responses and synthesize the selected receiver quantities.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Receiver dictionaries with unique label, type (SENSOR_TYPES key), x_m
        (signed positions in m, repeated x for a vertical string), optional gauge_length_m for strain. Add
        dictionaries to add groups; see receiver_groups for choices.
    source : SampledSource
        Prepared force from pm.prepare_source, including actual bandlimited
        force, spectrum and active bins.
    source_depth_m : float, optional
        Positive down from ground or seabed. Set depth_m in each group, scalar or per channel.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Coordinates lie in the x-z plane. Receivers cannot coincide with the source.
    rtol : float, optional
        Default: 0.0001.
        Positive dimensionless relative integration tolerance. Smaller values
        generally require more samples; this controls numerical convergence, not
        uncertainty in soil properties.
    max_refine : int, optional
        Default: 10.
        Maximum integration range/step refinements per frequency. Failure to
        converge raises; failed results never enter the cache.
    max_samples : int, optional
        Default: 2000000.
        Maximum wavenumber integration intervals per frequency, not the time-
        record sample count.
    max_seconds : float or None, optional
        Default: None (no deadline).
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    cache : ResponseCache or None, optional
        Default: None.
        Bounded converged mechanical-response cache. Compatible source
        waveforms, force amplitudes and temporal derivatives can reuse
        responses.
    progress : callable or None, optional
        Default: None.
        Callback receiving an event dict with phase, elapsed_seconds, and
        frequency/index/count when available; return value ignored.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    dict
        Executed profile/source, groups, integration checks, timings and settings. Base transfer is per unit force; derivatives are applied to spectra/traces.
    
    Notes
    -----
    Run only excited frequencies; reuse shared components across sensor groups.
    """
    from sripple import RunControl

    _validate_run_limits(rtol, max_refine, max_samples)
    control = RunControl(max_seconds=max_seconds, progress=progress)
    check_helpers()
    groups = receiver_groups(
        profile, groups, source_x_m, source_depth_m=source_depth_m, source_direction=source_direction
    )
    # Own metadata as well as the read-only source arrays. A caller can reuse
    # the original source object for another experiment after this run.
    source = replace(deepcopy(source))
    control.notify("calculation_started", operation="run_simulation")
    parts = _partition(groups) or [range(len(groups))]
    solved = set()
    runs = []
    merged = [None] * len(groups)
    for domain, ids in enumerate(parts):
        run = _domain_response(
            profile, [groups[i] for i in ids], source, source_x_m, source_depth_m,
            source_direction, rtol, max_refine, max_samples, max_seconds, cache,
            control, solved, domain, len(parts),
        )
        runs.append(run)
        for idx, group in zip(ids, run["groups"]):
            merged[idx] = group
    result = dict(
        runs[0],
        groups=merged,
        components=tuple(sorted(set().union(*(v["components"] for v in runs)))),
        integration_checks=[c for v in runs for c in v["integration_checks"]],
        solved_frequencies=len(solved),
        reused_frequencies=len(source.active_frequencies) - len(solved),
        solved_integrations=sum(v["solved_frequencies"] for v in runs),
        reused_integrations=sum(v["reused_frequencies"] for v in runs),
        elapsed_seconds=control.elapsed_seconds,
    )
    result["_snapshot"] = _execution_snapshot(result)
    control.notify("calculation_finished", operation="run_simulation")
    return result


def _domain_response(
    profile, groups, source, source_x_m, source_depth_m, source_direction,
    rtol, max_refine, max_samples, max_seconds, cache, parent, solved, domain, count,
):
    """Solve one compatible pressure or solid domain within the common time limit."""
    from sripple import (
        RunControl,
        __version__,
        synthesize_source_records,
        synthetic_sensor_records,
    )

    f = source.active_frequencies
    physical_index = {float(hz): i for i, hz in enumerate(f)}

    def report(event):
        phase = event["phase"]
        if phase in ("calculation_started", "calculation_finished"):
            return
        fields = {k: v for k, v in event.items() if k not in ("phase", "elapsed_seconds", "eigenproblems")}
        if phase in ("synthetic_frequency_started", "synthetic_frequency_finished"):
            fields.update(index=physical_index[float(event["frequency"])], count=len(f), reused=False)
        parent.notify(phase, domain_index=domain, domain_count=count, **fields)

    parent.check()
    control = RunControl(max_seconds=max_seconds, progress=report)
    offsets, components, mapping, depths = _plan(groups, with_depth=True)
    # Group derivative orders/labels do not affect mechanical response convergence.
    signature = (
        profile,
        source_direction,
        float(source_depth_m),
        tuple(depths),
        tuple(offsets),
        components,
        mapping,
        float(rtol),
        max_refine,
        max_samples,
    )
    rows = {c: [] for c in components}
    info = []
    missing = []
    hits = 0
    start = time.monotonic()
    for frequency in f:
        control.check()
        key = (signature, float(frequency))
        stored = None if cache is None else cache.get(key)
        if stored is None:
            missing.append(float(frequency))
        else:
            fields = {
                "frequency": float(frequency),
                "index": physical_index[float(frequency)],
                "count": len(f),
                "domain_index": domain,
                "domain_count": count,
                "reused": True,
            }
            parent.notify("synthetic_frequency_started", **fields)
            parent.notify("synthetic_frequency_finished", **fields)
    pending = []
    if missing:
        solved.update(missing)
        # The observable callback checks finite-gauge cancellation directly.
        observer = (
            (lambda values, frequency: _mapped(values, mapping))
            if any(g["gauge_length_m"] is not None for g in groups)
            else None
        )
        values, checks = synthetic_sensor_records(
            profile,
            missing,
            offsets,
            components=components,
            rtol=rtol,
            source_depth_m=source_depth_m,
            receiver_depth_m=depths,
            max_refine=max_refine,
            max_samples=max_samples,
            observables=observer,
            return_info=True,
            control=control,
            source_direction=source_direction,
        )
        for i, frequency in enumerate(missing):
            pending.append(
                ((signature, frequency), {c: values[c][i] for c in components}, checks[i])
            )
    newly = {key: (data, check) for key, data, check in pending}
    for frequency in f:
        control.check()
        key = (signature, float(frequency))
        stored = newly.get(key)
        if stored is None:
            stored = cache.get(key)
            hits += 1
        data, check = stored
        for c in components:
            rows[c].append(data[c])
        # Gauge callbacks index the requested groups, not the endpoint grid.
        # Annotate a copy because users may rename groups between cache hits.
        check = deepcopy(check)
        for steps in check.get("convergence_drivers", {}).values():
            for entry in steps:
                if entry["offset_m"] is None:
                    group = groups[int(entry["observable"])]
                    entry["offset_m"] = float(group["offset_m"][entry["index"]])
                    entry["component"] = group["component"]
                    entry["group"] = group["label"]
        info.append(check)
    control.check()
    mechanical = {c: np.asarray(values) for c, values in rows.items()}
    outputs = []
    for i, group in enumerate(groups):
        H = np.stack(
            [
                _mapped({c: mechanical[c][j] for c in components}, mapping)[str(i)]
                for j in range(len(f))
            ]
        )
        # Cache only nonnegative distances. A fixed +x point load reverses the
        # outward receiver, vertical, pressure and inline strain across x=0.
        if source_direction == "radial":
            H *= group["source_side"][None, :]
        t, traces, spectra = synthesize_source_records(
            H, f, source, derivative_order=group["derivative_order"], profile=profile
        )
        outputs.append(dict(**group, transfer=H, time_s=t, traces=traces, spectra=spectra))
    control.check()
    if cache is not None:
        for key, data, check in pending:
            cache.put(key, data, check)
    return {
        "profile": profile,
        "source_x_m": float(source_x_m),
        "source_depth_m": float(source_depth_m),
        "source_direction": source_direction,
        "source": source,
        "groups": outputs,
        "frequency_hz": f.copy(),
        "integration_checks": info,
        "rtol": float(rtol),
        "version": __version__,
        "elapsed_seconds": time.monotonic() - start,
        "integration_settings": {
            "scalar_damping_fallback": None,
            "rtol": float(rtol),
            "max_refine": int(max_refine),
            "max_samples": int(max_samples),
            "max_seconds": max_seconds,
        },
        "solved_frequencies": len(missing),
        "reused_frequencies": hits,
        "components": components,
    }


def plot_geometry(
    profile,
    groups,
    source_x_m=0.0,
    *,
    source_depth_m=0.0,
    source_direction="vertical",
    show_identical_rows=False,
):
    """Plot a cross-section and compare sensor layouts when positions differ.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Receiver dictionaries with unique label, type (SENSOR_TYPES key), x_m
        (signed positions in m, repeated x for a vertical string), optional gauge_length_m for strain. Add
        dictionaries to add groups; see receiver_groups for choices.
    source_depth_m : float, optional
        Positive down from ground or seabed. Set depth_m in each group, scalar or per channel.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Coordinates lie in the x-z plane. Receivers cannot coincide with the source.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    show_identical_rows : bool, optional
        Default: False.
        Show separate rows for multiple groups. One group always uses a
        single panel. At depth, up to three groups use the cross-section
        alone by default. The comparison ignores input order.

    Returns
    -------
    matplotlib.figure.Figure
        The optional second panel shows one row per group and the receiver count.
    """
    import matplotlib.pyplot as plt

    checked = receiver_groups(
        profile,
        groups,
        source_x_m,
        source_depth_m=source_depth_m,
        source_direction=source_direction,
    )
    if not isinstance(show_identical_rows, (bool, np.bool_)):
        raise ValueError("SHOW_IDENTICAL_RECEIVER_ROWS must be True or False without quotes.")
    # receiver_groups sorts signed coordinates. Equal absolute offsets can
    # still refer to receivers on opposite sides of the source.
    zs = np.concatenate([g["depth_m"] for g in checked])
    depth_view = bool(source_depth_m or np.any(zs))
    first = checked[0]["x_m"]
    same = all(
        np.array_equal(first, g["x_m"]) and np.array_equal(checked[0]["depth_m"], g["depth_m"])
        for g in checked[1:]
    )
    show_rows = len(checked) > 1 and (not same or show_identical_rows)
    if depth_view and len(checked) <= 3 and not show_identical_rows:
        show_rows = False
    if show_rows:
        row_height = 0.8 + 0.42 * len(checked)
        fig, (ax, tracks) = plt.subplots(
            2,
            1,
            figsize=(11, 4.4 + row_height),
            sharex=True,
            gridspec_kw={"height_ratios": [3.4, row_height]},
            constrained_layout=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(11, 4.3), constrained_layout=True)
    xs = np.unique(np.concatenate([g["x_m"] for g in checked]))
    positions = np.r_[source_x_m, xs]
    pad = max(2.0, np.ptp(positions) * 0.06)
    lo = positions.min() - pad
    hi = positions.max() + pad
    base = sum(l.thickness for l in profile.layers)
    end = max(20.0, base * 1.4, 1.15 * max(zs.max(), source_depth_m))
    top = 0.0
    earth = ("#F3CF93", "#D5E5C1", "#E7BBA7", "#E1D6EC", "#EDE1B9")
    water = 0 if profile.water is None else profile.water.depth
    for i, layer in enumerate(profile.layers):
        bottom = top + layer.thickness
        ax.axhspan(top, bottom, facecolor=earth[i % len(earth)], edgecolor="#938875", linewidth=0.6)
        if layer.thickness >= 0.075 * (end + max(water, 2.0)):
            ax.text(
                hi - 0.012 * (hi - lo),
                (top + bottom) / 2,
                f"Layer {i + 1}",
                ha="right",
                va="center",
                fontsize=9,
            )
        top = bottom
    ax.axhspan(top, end, color="0.8", alpha=0.5)
    ax.text(
        hi - 0.012 * (hi - lo), end - 0.018 * end, "Half-space", ha="right", va="bottom", fontsize=9
    )
    if water:
        ax.axhspan(-water, 0, color="#B9E3FA")
        ax.text(lo + 0.035 * (hi - lo), -water / 2, "Water", ha="left", va="center", clip_on=True)
    ax.axhline(0, color="0.3")
    ax.plot(
        source_x_m,
        source_depth_m,
        "r>" if source_direction == "radial" else "r*",
        ms=14,
        label={
            "vertical": "Vertical point force",
            "radial": "Inline point force (+x)",
            "transverse": "Horizontal +y force (out of section)",
        }[source_direction],
    )
    # Draw each location once so a later group cannot hide a co-located one.
    if len(checked) == 1:
        label = f"{checked[0]['label']} ({len(xs)})"
    elif same:
        label = f"{len(xs)} shared positions · {len(checked)} groups"
    else:
        label = f"Receiver positions ({len(xs)})"
    if depth_view and len(checked) > 1 and not same:
        for i, g in enumerate(checked):
            marker = ("v", "o", "s", "D")[i % 4]
            ax.plot(
                g["x_m"],
                g["depth_m"],
                marker,
                color=f"C{i % 10}",
                ms=6,
                label=(g["label"] if len(checked) <= 3 else None),
            )
    elif depth_view:
        points = np.unique(
            np.column_stack((np.concatenate([g["x_m"] for g in checked]), zs)), axis=0
        )
        ax.plot(
            *points.T,
            "v",
            color="#146a9c",
            ms=6,
            label=f"{checked[0]['label']} ({len(points)})"
            if len(checked) == 1
            else f"{len(points)} shared positions · {len(checked)} groups",
        )
    else:
        ax.plot(xs, np.zeros_like(xs), "v", color="#146a9c", ms=6, label=label)
    ax.set(
        xlim=(lo, hi),
        ylim=(end, -max(water, 2.0)),
        ylabel="Depth below seabed (m)" if water else "Depth below ground (m)",
        title=f"Source at z = {source_depth_m:g} m and receiver positions"
        if depth_view
        else "Source and receivers at the seabed"
        if water
        else "Source and receivers at the ground surface",
    )
    # Keep the legend clear of the surface, including for dry or shallow sites.
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4 if depth_view else 2,
        fontsize=9,
        frameon=False,
        handletextpad=0.5,
    )
    ax.set_title(ax.get_title(), y=1.0, pad=29)
    xlabel = "Horizontal position x (m)"
    if not show_rows:
        ax.set_xlabel(xlabel)
        return fig

    from textwrap import fill

    labels = []
    for i, g in enumerate(checked):
        x = g["x_m"]
        tracks.plot(x, np.full(len(x), i), "o", color=f"C{i % 10}", ms=4.5)
        labels.append(fill(f"{g['label']} ({len(x)})", width=32))
    tracks.axvline(source_x_m, color="r", ls=":", label="Source x")
    tracks.set(
        yticks=np.arange(len(checked)),
        yticklabels=labels,
        xlabel=xlabel,
        ylim=(len(checked) - 0.4, -0.6),
    )
    tracks.set_title("Receiver layout by sensor type", fontsize=10)
    tracks.grid(axis="x", alpha=0.2)
    return fig


def plot_source(source, *, source_direction="vertical"):
    """Preview requested and actually used forces in time and frequency.
    
    Parameters
    ----------
    source : SampledSource
        Prepared force from pm.prepare_source, including actual bandlimited
        force, spectrum and active bins.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    matplotlib.figure.Figure
        Time (s), force (N), frequency (Hz), force spectrum (N s).
    """
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.7))
    ax.plot(source.time, source.requested_force, color="0.55", ls="--", label="Requested force")
    ax.plot(source.time, source.force, color="C0", label="Force actually used")
    ax.set(
        xlabel="Time (s)",
        ylabel={"vertical": "Vertical", "radial": "Inline +x", "transverse": "Transverse +y"}[
            source_direction
        ]
        + " force (N)",
        title=source.kind.replace("_", " ").title(),
    )
    ax.legend(fontsize=8)
    requested = abs(np.fft.rfft(source.requested_force)) * source.dt
    bx.plot(source.frequency, requested, color="0.55", ls="--", label="Requested spectrum")
    bx.plot(source.frequency, abs(source.spectrum), color="C0", label="Used spectrum")
    bx.plot(source.active_frequencies, abs(source.spectrum[source.active]), ".", ms=3, color="C0")
    bx.axvline(
        source.metadata["max_simulation_frequency_hz"],
        color="C3",
        ls=":",
        label="Simulation band limit",
    )
    bx.set(
        xlabel="Frequency (Hz)",
        ylabel="Force spectrum (N s)",
        xlim=(0, min(source.frequency[-1], 1.5 * source.metadata["max_simulation_frequency_hz"])),
    )
    bx.legend(fontsize=8)
    for a in (ax, bx):
        a.grid(alpha=0.2)
    fig.suptitle(
        "DC removed; filtered force normalized to the specified peak. Dots are frequencies to be solved.",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def sampling_notes(
    profile, groups, source, source_x_m=0.0, *, source_depth_m=0.0, source_direction="vertical"
):
    """Explain periodic records, bandwidth and a rough arrival window.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    groups : sequence of dict
        Receiver dictionaries with unique label, type (SENSOR_TYPES key), x_m
        (signed positions in m, repeated x for a vertical string), optional gauge_length_m for strain. Add
        dictionaries to add groups; see receiver_groups for choices.
    source : SampledSource
        Prepared force from pm.prepare_source, including actual bandlimited
        force, spectrum and active bins.
    source_depth_m : float, optional
        Positive down from ground or seabed. Set depth_m in each group, scalar or per channel.
    source_x_m : float, optional
        Default: 0.0.
        Signed source x position in metres. Coordinates lie in the x-z plane. Receivers cannot coincide with the source.
    source_direction : {'vertical', 'radial', 'transverse'}, optional
        Default: 'vertical'.
        radial is a fixed +x force. Transverse is horizontal +y,
        perpendicular to the x receiver line. Transverse uses +y on both sides;
        radial points outward from the source.
    
    Returns
    -------
    list of str
        Displayed notes; not a guarantee that all late arrivals fit.
    """
    checked = receiver_groups(
        profile,
        groups,
        source_x_m,
        source_depth_m=source_depth_m,
        source_direction=source_direction,
    )
    depth_view = bool(source_depth_m or any(np.any(g["depth_m"]) for g in checked))
    far = max(
        float(
            np.hypot(
                g["offset_m"] + (g["gauge_length_m"] or 0.0) / 2, g["depth_m"] - source_depth_m
            ).max()
        )
        for g in checked
    )
    active = source.active_frequencies
    speed = profile.vs_min
    work = 0.0
    largest = 0.0
    # Initial split-integration grid in sripple.synthetics. The pole
    # interval spans 6*w/v with dk <= (w/v)*Dmin/10. Extra refinements,
    # tails, layers and cache hits make this a workload indicator only.
    from ..synthetics import _surface_contour

    radii, _, _ = _plan(checked)
    contour_bins = 0
    for hz in active:
        resolved = profile.at_frequency(float(hz), 0.0)
        vmin = resolved.vs_min
        if resolved.water is not None:
            vmin = min(vmin, resolved.water.sound_speed)
        speed = min(speed, vmin)
        loss = resolved.min_damping(0.0)
        if depth_view or loss == 0 or _surface_contour(resolved, hz, radii, 0.0, None):
            contour_bins += 1
            continue  # Contour integration has no real-axis pole spacing.
        intervals = max(60.0 / loss, 240.0 * hz * far / vmin)
        work += intervals
        largest = max(largest, intervals)
    estimate = source.metadata["energy_end_s"] + 1.25 * far / speed
    messages = []

    def show(text, warning=False):
        messages.append(text)
        ui.notice(text, "warning" if warning else "info")

    if source.metadata.get("bandwidth_warning"):
        show(source.metadata["bandwidth_warning"], True)
    show(
        f"{len(active):,} excited frequencies at {1 / source.duration:g} Hz spacing. "
        f"Sample interval {source.dt:g} s. Smaller time steps alone do not add "
        "mechanical solves at a fixed record duration and source band."
    )
    if depth_view:
        show(
            "Timing estimate uses the largest straight-line distance. Allow extra time for reflections."
        )
    if profile.min_damping(0.0) == 0:
        show(
            "Zero damping uses an outgoing integration contour. Check that late "
            "arrivals do not wrap into the start of the record by increasing its duration."
        )
    elif not depth_view and contour_bins:
        show(
            f"An outgoing contour is expected for {contour_bins} frequencies to "
            "avoid an excessively fine real grid. Material damping is unchanged."
        )
    if work and (len(active) >= 500 or work >= 10_000_000 or largest >= 500_000):
        show(
            f"Potentially expensive simulation. {len(active):,} frequencies, "
            f"about {work:,.0f} initial real-grid intervals before refinement "
            "on a fresh run. Low damping can require fine spacing. Check the "
            "duration and frequency range. For a preview, consider a positive "
            "SOURCE_AMPLITUDE_FLOOR and inspect the resulting pulse.",
            True,
        )
    if source.periodic:
        show("Periodic steady-state source. The record repeats every period.")
    else:
        if estimate >= source.duration:
            show(
                f"Record duration may be insufficient. The estimated arrival window "
                f"reaches {estimate:.3g} s at {far:g} m, compared with a "
                f"{source.duration:g} s record. Late arrivals may wrap into the "
                "beginning. Increase RECORD_DURATION_S and compare the traces.",
                True,
            )
        else:
            show(
                f"Fourier records repeat every {source.duration:g} s. "
                f"The estimated arrival window reaches {estimate:.3g} s. "
                "Check for later arrivals by repeating with a longer record."
            )
        if source.metadata["edge_peak_fraction"] > 0.02:
            show(
                "The used source has noticeable amplitude near the record edges. "
                "Check its timing, frequency range and record duration.",
                True,
            )
    if source.metadata["band_energy_fraction_before_peak_renormalization"] < 0.9:
        show(
            "Bandlimiting or mean removal changes the requested source appreciably. "
            "Inspect the force preview.",
            True,
        )
    return messages


def plot_waterfall(
    group, *, time_limits=None, position_limits=None, normalization="trace", max_traces=35
):
    """Plot normalized traces alongside the physical-amplitude time map.
    
    Parameters
    ----------
    group : dict
        Calculated group from run_simulation(...)["groups"], containing
        positions, spectra, time_s, traces, component, type and unit.
    time_limits : pair of float or None, optional
        Default: None.
        Displayed (start, end) in seconds; None uses the full record.
    position_limits : pair of float or None, optional
        Default: None.
        Displayed (x_min, x_max) in metres; None uses all receivers.
    normalization : {'trace', 'global'}, optional
        Default: 'trace'.
        trace uses each trace peak; global uses a shared peak. Physical-
        amplitude panel and exports retain their units.
    max_traces : int, optional
        Default: 35.
        Positive maximum displayed waterfall traces; all receivers remain in
        calculations/maps/exports.
    
    Returns
    -------
    matplotlib.figure.Figure
        Display normalization changes no stored samples.
    """
    import matplotlib.pyplot as plt

    if normalization not in ("trace", "global"):
        raise ValueError("normalization must be trace or global")
    max_traces = _integer_count(max_traces, "max_traces")
    t = group["time_s"]
    traces = group["traces"]
    x = group["x_m"]
    vertical = len(x) > 1 and np.ptp(x) == 0
    x = group["depth_m"] if vertical else x
    peak = np.max(abs(traces))
    for name, limits, samples in [
        ("TIME_LIMITS_S", time_limits, t),
        ("POSITION_LIMITS_M", position_limits, x),
    ]:
        if limits is None:
            continue
        try:
            bounds = real_coordinates(limits, name)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} needs two numbers or None for the full range.") from exc
        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or bounds[0] >= bounds[1]
            or not np.any((samples >= bounds[0]) & (samples <= bounds[1]))
        ):
            raise ValueError(
                f"{name} = {limits!r}. Choose increasing limits containing data in [{min(samples):g}, {max(samples):g}] or use None."
            )
    axis_label = "Receiver depth z (m)" if vertical else "Receiver x (m)"
    spacing = float(np.min(np.diff(x))) if len(x) > 1 else 1.0
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8))
    # Choose traces from the visible window. Decimating the entire survey
    # first can yield an empty waterfall for a valid receiver selection.
    visible = np.arange(len(x))
    if position_limits is not None:
        lo, hi = np.asarray(position_limits, float)
        visible = visible[(x >= lo) & (x <= hi)]
        spacing = min(spacing, hi - lo)
    chosen = np.linspace(0, len(visible) - 1, min(len(visible), int(max_traces)), dtype=int)
    for j in visible[chosen]:
        scale = np.max(abs(traces[:, j])) if normalization == "trace" else peak
        line = np.zeros_like(t) if scale == 0 else traces[:, j] / scale
        ax.plot(x[j] + 0.45 * spacing * line, t, color="C0", lw=0.7)
    ax.set(
        xlabel=axis_label,
        ylabel="Time (s)",
        title=f"Waterfall - {normalization} normalization",
        ylim=(t[-1], 0),
    )
    limit = max(peak, 1e-300)
    if len(x) == 1:
        # A single coordinate has no neighbour for pcolormesh to infer
        # the pixel edges. Show its history without implying an aperture.
        dt = (t[1] - t[0]) / 2
        image = bx.pcolormesh(
            [x[0] - 0.5, x[0] + 0.5],
            np.r_[t - dt, t[-1] + dt],
            traces,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            shading="flat",
            rasterized=True,
        )
        bx.set_xticks(x)
    else:
        image = bx.pcolormesh(
            x, t, traces, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest", rasterized=True
        )
    bx.set(xlabel=axis_label, ylabel="Time (s)", title="Physical amplitudes", ylim=(t[-1], 0))
    fig.colorbar(image, ax=bx, label=group["unit"])
    for a in (ax, bx):
        if time_limits is not None:
            a.set_ylim(time_limits[1], time_limits[0])
        if position_limits is not None:
            a.set_xlim(position_limits)
    direction = {"ut": "  |  Transverse +y", "ux": "  |  Radial, positive outward"}.get(
        group["component"], ""
    )
    if group.get("source_direction") == "radial":
        direction += "  |  Inline force +x"
    if vertical:
        direction += f"  |  x = {group['x_m'][0]:g} m"
    elif np.any(group.get("depth_m", 0)) and np.ptp(group["depth_m"]) == 0:
        direction += f"  |  z = {group['depth_m'][0]:g} m"
    elif np.any(group.get("depth_m", 0)):
        direction += f"  |  z = {min(group['depth_m']):g} to {max(group['depth_m']):g} m"
    count = f"{len(x)} receiver{'s' if len(x) != 1 else ''}"
    if len(chosen) < len(x):
        count = f"Showing {len(chosen)} of {len(x)} traces"
    fig.suptitle(
        f"{group['label']}  |  {count}  |  Array peak {peak:.3g} {group['unit']}{direction}",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def _dispersion_cells(group, frequencies, normalized, input_frequencies):
    """Insert one blank display column per unmeasured interval.

    Use true FFT bin widths where known. Avoid allocating a dense FFT grid
    for long records or widely separated tones. Picks stay on measured bins.
    """
    t = np.asarray(group.get("time_s", []))
    width = np.min(np.diff(input_frequencies))
    if t.size > 1 and t[1] > t[0]:
        width = 1.0 / (t.size * (t[1] - t[0]))
    gap = np.diff(frequencies) > width * (1 + 1e-7)
    if not gap.any():
        return None
    edges = [frequencies[0] - width / 2]
    columns = []
    for i, hz in enumerate(frequencies):
        if i and gap[i - 1]:
            edges.append(hz - width / 2)
            columns.append(np.full(normalized.shape[1], np.nan))
        columns.append(normalized[i])
        edges.append(hz + width / 2)
    return np.asarray(edges), np.ma.masked_invalid(np.array(columns).T)


def plot_dispersion(
    group,
    frequencies,
    *,
    velocity_min=80.0,
    velocity_max=600.0,
    velocity_step=2.0,
    modal=None,
    min_aperture_wavelengths=1.0,
    steering="plane",
    weighting="none",
    normalize_traces=True,
):
    """Plot steered array power and optional theoretical-mode overlays.
    
    Parameters
    ----------
    group : dict
        Calculated group from run_simulation(...)["groups"], containing
        positions, spectra, time_s, traces, component, type and unit.
    frequencies : array_like, shape (nf,)
        Solved response frequencies, Hz, matching group spectra.
    velocity_min : float, optional
        Default: 80.0.
        Positive lower trial speed, m/s. Also sets the spacing frequency limit
        velocity_min/(2*largest receiver gap).
    velocity_max : float, optional
        Default: 600.0.
        Upper trial speed, m/s, greater than velocity_min.
    velocity_step : float, optional
        Default: 2.0.
        Positive trial-speed increment, m/s; finer steps cost more plotting time
        without adding mechanical solves.
    modal : ModalResult or LoveModeResult or None, optional
        Default: None.
        Checked theoretical modes for the same model; Love for transverse
        sensors. Largest modal coefficient differs from array-image maximum.
        This image does not measure attenuation.
    steering : {"plane", "cylindrical"}, optional
        Phase alignment. The example notebook sets cylindrical explicitly.
    weighting : {"none", "sqrt"}, optional
        Unit weights or square root of source distance in metres.
    normalize_traces : bool, optional
        Normalize each spectrum to unit magnitude before weighting (default True).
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
    tuple or None
        Figure and data dict, or None with too few distances/bins. Data include power, frequency_hz, velocity_m_s, screened picks_m_s, raw_picks_m_s, pick_usable and aperture_wavelengths.
    
    Notes
    -----
    Steered array power, limited to the conservatively unaliased band.
    """
    if np.ptp(group.get("depth_m", 0.0)) > 0 or np.any(group["offset_m"] == 0):
        print("Dispersion image skipped. Use a horizontal array at one depth with nonzero offsets.")
        return None
    import matplotlib.pyplot as plt

    from sripple import fdbf_power, pick_maximum

    v = ui._velocity_grid(velocity_min, velocity_max, velocity_step)
    r, index = np.unique(group["offset_m"], return_index=True)
    if len(r) < 3:
        ui.notice(
            "Dispersion image skipped: need at least three distinct source distances.", "warning"
        )
        return None
    f = np.asarray(frequencies)
    limit = velocity_min / (2 * np.max(np.diff(r)))
    signal = np.max(abs(group["spectra"]), axis=1)
    selected = (f <= limit) & (signal > signal.max() * 1e-6)
    if not np.any(selected):
        ui.notice(
            "Dispersion image skipped: no excited frequencies within the receiver-spacing limit.",
            "warning",
        )
        return None
    f = f[selected]
    spectra = group["spectra"][selected][:, index]
    if group.get("source_direction") == "radial":
        # Align opposite-side polarity only in the unsigned-distance image.
        spectra = spectra * group["source_side"][index]
    if (
        modal is not None
        and group.get("source_direction") in ("radial", "vertical")
        and getattr(modal, "source_direction", None) != group["source_direction"]
    ):
        raise ValueError("The modal reference must use the same source direction as the records.")
    power = fdbf_power(
        spectra, r, f, v, normalize_traces=normalize_traces, steering=steering, weighting=weighting
    )
    raw_picks = pick_maximum(power, v)
    weights = "√r weights" if weighting == "sqrt" else "unit weights"
    amplitude = "phase only" if normalize_traces else "trace amplitudes"
    subtitle = f"{steering.capitalize()} steering · {weights} · {amplitude}"
    picks, usable, cycles = ui._screen_image_picks(raw_picks, f, r, v, min_aperture_wavelengths)
    pick_info = {
        "raw_picks_m_s": raw_picks,
        "pick_usable": usable,
        "aperture_wavelengths": cycles,
        "min_aperture_wavelengths": float(min_aperture_wavelengths),
        "aperture_m": float(np.ptp(r)),
    }
    pick_info.update(
        steering=steering,
        weighting=weighting,
        normalize_traces=normalize_traces,
        offset_m=r,
        receiver_weights=np.sqrt(r) if weighting == "sqrt" else np.ones_like(r, dtype=float),
    )
    if not usable.all():
        ui.notice(
            f"Hidden {int((~usable).sum())} image maxima: fewer than {min_aperture_wavelengths:g} wavelengths across the array, or a maximum at a trial-velocity boundary. This display screen is not an uncertainty estimate."
        )
    maximum = np.nanmax(power, axis=1, keepdims=True)
    normalized = np.divide(power, maximum, out=np.zeros_like(power), where=maximum > 0)
    if len(f) == 1:
        fig, ax = plt.subplots(figsize=(8, 3.7))
        ax.plot(v, normalized[0], color="0.25", label=f"Array power at {f[0]:g} Hz")
        if np.isfinite(picks[0]):
            ax.axvline(picks[0], color="C3", ls=":", label="Image maximum")
        if modal is not None:
            ui.require_verified(modal)
            matched = np.flatnonzero(np.isclose(modal.frequency, f[0], rtol=1e-10, atol=1e-12))
            if len(matched):
                row = int(matched[0])
                for j, speed in enumerate(modal.velocity[row]):
                    if np.isfinite(speed):
                        ax.axvline(
                            speed,
                            color="C0",
                            alpha=0.3,
                            lw=1,
                            label="Checked theoretical modes" if j == 0 else None,
                        )
                pred, _ = modal.predominant(group["component"], group["gauge_length_m"])
                if np.isfinite(pred[row]):
                    ax.axvline(pred[row], color="C2", ls="--", label="Largest modal coefficient")
        ax.set(
            xlabel="Trial phase speed (m/s)",
            ylabel="Normalized array power",
            xlim=(velocity_min, velocity_max),
            ylim=(0, 1.05),
            title=f"{group['label']} · {f[0]:g} Hz\n{subtitle}",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        ui.notice(
            "Only one usable image frequency: showing array power versus trial velocity, not a broadband dispersion curve."
        )
        return fig, dict(frequency_hz=f, velocity_m_s=v, power=power, picks_m_s=picks, **pick_info)
    fig, ax = plt.subplots(figsize=(9, 4))
    cells = _dispersion_cells(group, f, normalized, np.asarray(frequencies))
    style = {"cmap": "cividis", "vmin": 0, "vmax": 1, "rasterized": True}
    if cells is None:
        image = ax.pcolormesh(f, v, normalized.T, shading="nearest", **style)
    else:
        edges, pixels = cells
        velocity_edges = np.r_[v - velocity_step / 2, v[-1] + velocity_step / 2]
        image = ax.pcolormesh(edges, velocity_edges, pixels, shading="flat", **style)
        ui.notice("Blank frequency intervals have no retained measurements.")
    ax.plot(
        f,
        picks,
        "o",
        color="#bc3e1c",
        mec="white",
        mew=0.7,
        ms=4.7,
        label=f"Screened maximum ({usable.sum()}/{len(f)})",
    )
    if modal is not None:
        ui.require_verified(modal)
        from matplotlib import patheffects

        # Keep tracked lines visible against both light and dark array power.
        ui._modal_overlay(
            ax, modal, "Checked theoretical modes", color="#a0e8ef", lw=1.1,
            path_effects=[patheffects.withStroke(linewidth=2.1, foreground="#153449")],
        )
        pred, _ = modal.predominant(group["component"], group["gauge_length_m"])
        ax.plot(
            modal.frequency,
            pred,
            "o",
            ms=3,
            color="C2",
            label="Largest modal coefficient (not image maximum)",
        )
    ax.set(
        xlabel="Frequency (Hz)",
        ylabel="Phase speed (m/s)",
        ylim=(velocity_min, velocity_max),
        title=f"{group['label']}\n{subtitle}",
    )
    if modal is None:
        ax.legend(fontsize=8, loc="upper right")
    else:
        ax.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.20))
    fig.colorbar(image, ax=ax, label="Power normalized at each frequency")
    fig.tight_layout()
    ui.notice(
        f"Image uses {len(f)} excited bins, up to {f.max():g} Hz. Receiver-spacing limit: {limit:g} Hz at {velocity_min:g} m/s. Sparse/narrowband images do not establish a broadband dispersion curve."
    )
    return fig, dict(frequency_hz=f, velocity_m_s=v, power=power, picks_m_s=picks, **pick_info)


def tighter_check(result, *, max_seconds=None, max_samples=2000000):
    """Repeat up to three selected frequencies at half the integration tolerance.
    
    Parameters
    ----------
    result : dict
        Successful run_simulation result to check.
    max_seconds : float or None, optional
        Default: None (no deadline).
        Positive cooperative time limit in seconds for this stage; None disables
        it. Checks occur between numerical stages, not inside an active native
        matrix solve.
    max_samples : int, optional
        Default: 2000000.
        Maximum wavenumber integration intervals per frequency, not the time-
        record sample count.
    
    Returns
    -------
    dict
        Frequencies, per-group changes and integration checks, also stored in result. Raises if disagreement exceeds the comparison threshold.
    """
    from sripple import RunControl, synthetic_sensor_records

    groups = result["groups"]
    parts = _partition(groups)
    if parts:
        checks = [
            tighter_check(
                dict(result, groups=[groups[i] for i in ids]),
                max_seconds=max_seconds,
                max_samples=max_samples,
            )
            for ids in parts
        ]
        report = {
            "frequencies_hz": checks[0]["frequencies_hz"],
            "relative_changes": {k: v for d in checks for k, v in d["relative_changes"].items()},
            "integration_checks": [v for d in checks for v in d["integration_checks"]],
        }
        result["tighter_check"] = report
        return report
    offsets, components, mapping, depths = _plan(groups, with_depth=True)
    f = result["frequency_hz"]
    indices = np.unique(np.linspace(0, len(f) - 1, min(3, len(f))).astype(int))
    chosen = f[indices]
    observer = (
        (lambda values, frequency: _mapped(values, mapping))
        if any(g["gauge_length_m"] is not None for g in groups)
        else None
    )
    fine, checks = synthetic_sensor_records(
        result["profile"],
        chosen,
        offsets,
        components=components,
        source_depth_m=result.get("source_depth_m", 0.0),
        receiver_depth_m=depths,
        rtol=result["rtol"] / 2,
        source_direction=result.get("source_direction", "vertical"),
        max_refine=result["integration_settings"]["max_refine"],
        max_samples=max_samples,
        observables=observer,
        return_info=True,
        control=RunControl(max_seconds=max_seconds),
    )
    changes = {}
    for i, group in enumerate(groups):
        values = np.stack(
            [
                _mapped({c: fine[c][j] for c in components}, mapping)[str(i)]
                for j in range(len(chosen))
            ]
        )
        if result.get("source_direction") == "radial":
            values *= group["source_side"][None, :]
        scale = np.maximum(
            abs(values),
            np.maximum(1e-6 * np.max(abs(values), axis=1, keepdims=True), np.finfo(float).tiny),
        )
        change = float(np.max(abs(group["transfer"][indices] - values) / scale))
        changes[group["label"]] = change
        if change > 5 * result["rtol"]:
            raise RuntimeError(
                "Tighter integration disagrees for "
                + group["label"]
                + "; reduce rtol before interpreting this run"
            )
    report = {
        "frequencies_hz": chosen.tolist(),
        "relative_changes": changes,
        "integration_checks": checks,
    }
    result["tighter_check"] = report
    return report


def _execution_snapshot(run):
    """Commit the completed acquisition independently of the eventual disk files."""
    digest = hashlib.sha256()

    def update(value):
        if isinstance(value, np.ndarray):
            if not np.isfinite(value).all():
                raise ValueError("The simulation contains nonfinite data. Rerun Step 4.")
            digest.update(repr((value.dtype.str, value.shape)).encode())
            digest.update(np.ascontiguousarray(value).view(np.uint8))
        else:
            digest.update(json.dumps(value, sort_keys=True, allow_nan=False, default=ui._json_scalar).encode())
        digest.update(b"\\0")

    update(asdict(run["profile"]))
    source = run["source"]
    for value in vars(source).values():
        update(value)
    if not np.allclose(np.diff(source.time), source.dt, rtol=1e-8, atol=0):
        raise ValueError("Source sampling metadata and time samples disagree. Rebuild the source.")
    for name in (
        "version", "source_x_m", "source_depth_m", "source_direction", "frequency_hz",
        "integration_settings", "integration_checks", "rtol", "solved_frequencies",
        "reused_frequencies",
    ):
        update(run[name])
    update(len(run["groups"]))
    for group in run["groups"]:
        for key in sorted(group):
            update(key)
            update(group[key])
    return digest.digest()


def _validate_snapshot(run):
    """Reject stale or damaged native runs before writing either file."""
    try:
        valid = run["_snapshot"] == _execution_snapshot(run)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            "Simulation inputs or records are missing or invalid. Rerun Step 4 before saving."
        ) from error
    if not valid:
        raise ValueError("Simulation data changed after calculation. Rerun Step 4 before saving.")


def export_simulation(result, folder, *, waveform_formats=None, waveform_groups=None):
    """Save the executed inputs and outputs and verify numeric reload.
    
    Parameters
    ----------
    result : dict
        Successful run_simulation snapshot, rather than edited but unexecuted
        inputs.
    folder : pathlib.Path
        Existing run directory, normally returned by new_run_folder. Numeric
        archives use exclusive creation. Saving a figure again can replace that
        figure name within the same run.
    waveform_formats : sequence or str, optional
        Additional time series to save. Choose csv, dat, miniseed or su.
    waveform_groups : sequence of int, optional
        Zero-based groups. The default includes all receiver groups.
    
    Returns
    -------
    dict
        Metadata written alongside simulation_records.npz. Existing files are not overwritten.
    
    Notes
    -----
    Export the exact executed inputs and samples; no executable pickle or stale UI state.
    """
    from sripple.waveform_io import seal_records

    _check_depths(result)
    _validate_snapshot(result)
    folder = Path(folder)
    source = result["source"]
    arrays = {
        "time_s": source.time,
        "source_requested_force_N": source.requested_force,
        "source_used_force_N": source.force,
        "source_frequency_hz": source.frequency,
        "source_spectrum_Ns": source.spectrum,
        "source_active": source.active,
        "response_frequency_hz": result["frequency_hz"],
    }
    groups = []
    for i, g in enumerate(result["groups"]):
        prefix = f"group_{i}_"
        for key in ("x_m", "offset_m", "transfer", "spectra", "traces"):
            arrays[prefix + key] = g[key]
        arrays[prefix + "depth_m"] = g.get("depth_m", np.zeros_like(g["x_m"]))
        groups.append(
            {
                k: g[k]
                for k in (
                    "label",
                    "type",
                    "component",
                    "derivative_order",
                    "unit",
                    "gauge_length_m",
                )
            }
        )
    payload = {
        "version": result["version"],
        "profile": asdict(result["profile"]),
        "source_x_m": result["source_x_m"],
        "source_depth_m": result.get("source_depth_m", 0.0),
        "source_direction": result.get("source_direction", "vertical"),
        "source": source.metadata,
        "receiver_groups": groups,
        "rtol": result["rtol"],
        "integration_settings": result["integration_settings"],
        "integration_checks": result["integration_checks"],
        "elapsed_seconds": result["elapsed_seconds"],
        "solved_frequencies": result["solved_frequencies"],
        "reused_frequencies": result["reused_frequencies"],
        "tighter_check": result.get("tighter_check"),
        "physics": {
            "vertical": "Vertical point force; radial outward",
            "radial": "Fixed horizontal +x point force; radial outward; full P-SV and SH angular projection",
            "transverse": "Horizontal +y point force; receivers on x line; transverse +y; full SH plus P-SV angular projection",
        }[result.get("source_direction", "vertical")]
        + "; depths positive down from top of solid, negative in water",
        "transfer_definition": "Base mechanical component per unit selected-direction force; temporal derivative applied in group spectra and traces",
    }
    seal_records(payload, arrays)
    text = json.dumps(payload, indent=2, allow_nan=False, default=ui._json_scalar)
    with (folder / "simulation_settings.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    with (folder / "simulation_records.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(folder / "simulation_records.npz", allow_pickle=False) as saved:
        for k, value in arrays.items():
            np.testing.assert_array_equal(saved[k], value)
    if waveform_formats is not None and not (
        isinstance(waveform_formats, (tuple, list)) and not waveform_formats
    ):
        payload["waveform_export"] = save_waveforms(
            result, folder, waveform_formats, waveform_groups
        )
    return payload


def save_waveforms(result, folder, formats, groups=None):
    """Report individual failures without losing a valid native run.

    Parameters
    ----------
    result : dict
        Completed simulation with physical time records.
    folder : path
        Parent folder for a new waveform subfolder.
    formats : sequence or str
        Choose csv, dat, miniseed and/or su.
    groups : sequence of int, optional
        Zero-based group indices. None selects all groups.

    Returns
    -------
    dict
        The files saved and any errors reported for individual formats.
    """
    try:
        report = export_waveforms(result, folder, formats=formats, groups=groups, strict=False)
    except WaveformExportError as error:
        report = {"files": [], "errors": [str(error)]}
    for item in report["files"]:
        print("Saved", Path(report["folder"]) / item["name"])
        for note in item.get("notes", []):
            print("  Check", note)
    for error in report["errors"]:
        print("Waveform export skipped —", error)
    if report["errors"]:
        print("Native time histories remain in", Path(folder) / "simulation_records.npz")
    return report


def integration_summary(result, count=5):
    """Summarize the last controlling receiver for each integration stage.

    Parameters
    ----------
    result : dict
        Executed output of run_simulation, including integration_checks.
    count : int, optional
        Number of frequencies to show, ranked by interval count. Default 5.

    Returns
    -------
    list of dict
        One entry per checked stage, including the component, receiver offset
        in metres, refinement count and final relative change.
    """
    rows = []
    for rec in sorted(result["integration_checks"], key=lambda x: -x["n_k"])[:count]:
        for stage, steps in rec.get("convergence_drivers", {}).items():
            d = steps[-1]
            rows.append(
                {
                    "frequency_hz": float(rec["frequency"]),
                    "intervals": int(rec["n_k"]),
                    "stage": stage,
                    "refinements": len(steps),
                    "component": d.get("component", d["observable"]),
                    "group": d.get("group", ""),
                    "offset_m": d["offset_m"],
                    "relative_change": d["relative_change"],
                }
            )
    return rows
