# SPDX-License-Identifier: GPL-3.0-or-later
"""Export real SRipple simulation records. Native files remain the source of truth."""

import csv
import hashlib
import json
import re
import struct
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from .version import __version__

SENSOR_TYPES = {
    "vertical_displacement": ("uz", 0, "m"),
    "radial_displacement": ("ux", 0, "m"),
    "vertical_velocity": ("uz", 1, "m/s"),
    "radial_velocity": ("ux", 1, "m/s"),
    "vertical_acceleration": ("uz", 2, "m/s^2"),
    "radial_acceleration": ("ux", 2, "m/s^2"),
    "inline_strain": ("exx", 0, "strain"),
    "strain_rate": ("exx", 1, "1/s"),
    "pressure": ("p", 0, "Pa"),
    "transverse_displacement": ("ut", 0, "m"),
    "transverse_velocity": ("ut", 1, "m/s"),
    "transverse_acceleration": ("ut", 2, "m/s^2"),
}
_FORMATS = {
    "csv": "csv",
    "seg2": "dat",
    "seg-2": "dat",
    "dat": "dat",
    "su": "su",
    "mseed": "miniseed",
    "miniseed": "miniseed",
}
_EPOCH = "2000-01-01T00:00:00Z"


class WaveformExportError(ValueError):
    """The simulation cannot be exported with the requested settings."""


def _formats(values):
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)) or not values:
        raise WaveformExportError(
            "Choose one or more of 'csv', 'dat', 'miniseed', 'su'."
        )
    out = []
    for name in values:
        fmt = _FORMATS.get(str(name).strip().lower().lstrip("."))
        if fmt is None:
            raise WaveformExportError(
                f"Unknown waveform format {name!r}. Choose 'csv', 'dat' (SEG-2), 'miniseed' or 'su'."
            )
        if fmt not in out:
            out.append(fmt)
    return out


def _array(value, name, ndim):
    a = np.asarray(value)
    if (
        a.dtype.kind not in "iuf"
        or a.ndim != ndim
        or not a.size
        or not np.isfinite(a).all()
    ):
        raise WaveformExportError(
            f"{name} must contain finite real values. Export completed time traces, not frequency-domain spectra."
        )
    return np.asarray(a, dtype=np.float64)


def _needs_depth(meta):
    """Before SRipple 0.6 all simulations were at the surface.

    Older third-party traces have no version. Accept that layout only when
    *all* evidence of depth-capable records is absent.
    """
    if "version" not in meta:
        return False
    version = str(meta["version"])
    return not re.fullmatch(r"0\.[0-5]\.\d+(?:(?:\.dev|a|b|rc)\d+)?", version)


def _depth_layout(meta, count, present, declared=()):
    expected = set(range(count))
    if not (present or declared or "source_depth_m" in meta or _needs_depth(meta)):
        return False
    if "source_depth_m" not in meta or set(present) != expected:
        raise WaveformExportError(
            "Missing source or receiver depth data. Restore the matching native records and settings."
        )
    _array(meta["source_depth_m"], "Source depth_m", 0)
    return True


def _check_depths(run):
    """Validate all depths before saving any group, even in partial mode."""
    groups = run["groups"]
    present = {i for i, group in enumerate(groups) if "depth_m" in group}
    if _depth_layout(run, len(groups), present):
        for group in groups:
            if _array(group["depth_m"], "Receiver depth_m", 1).shape != np.shape(
                group["x_m"]
            ):
                raise WaveformExportError(
                    "Supply one depth per receiver before exporting."
                )


def _depth_indices(names):
    return {
        int(match[1])
        for name in names
        if (match := re.fullmatch(r"group_(\d+)_depth_m", name))
    }


_SEAL = "sripple_run_sha256"


def _typed_digest(value):
    """Distinguish reshaped and reinterpreted samples with identical byte streams."""
    a = np.asarray(value)
    digest = hashlib.sha256(json.dumps([a.dtype.str, a.shape]).encode("ascii"))
    digest.update(np.ascontiguousarray(a))
    return digest.hexdigest()


def _settings_digest(payload):
    # Normalize NumPy scalars and integer map keys as in the native JSON file.
    payload = json.loads(
        json.dumps(payload, allow_nan=False, default=lambda v: v.item())
    )
    text = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def seal_records(payload, arrays):
    """Bind the settings and the typed record inventory to this specific run."""
    payload["record_layout"] = 1
    payload["array_sha256"] = {k: _typed_digest(v) for k, v in arrays.items()}
    arrays[_SEAL] = np.array(_settings_digest(payload))


def _verify_settings(meta, archive, hashes):
    version = str(meta.get("version", ""))
    legacy = not version or re.fullmatch(
        r"0\.(?:[0-5]\.\d+|6\.0)(?:(?:\.dev|a|b|rc)\d+)?", version
    )
    if legacy and "record_layout" not in meta and _SEAL not in archive.files:
        return False
    if (
        meta.get("record_layout") != 1
        or _SEAL not in archive.files
        or set(archive.files) != set(hashes) | {_SEAL}
        or len(archive.files) != len(hashes) + 1
        or archive[_SEAL].item() != _settings_digest(meta)
    ):
        raise WaveformExportError(
            "Checksum mismatch in the native settings, depth or array inventory. "
            "Restore the matching, unedited JSON and NPZ files."
        )
    return True


@contextmanager
def _open_run(run):
    if isinstance(run, dict):
        if (
            "source" not in run
            or "groups" not in run
            or not hasattr(run["source"], "time")
        ):
            raise WaveformExportError(
                "Pass the result of run_simulation or a saved simulation folder. Modal curves alone have no time traces."
            )
        _check_depths(run)
        if "_snapshot" in run:
            from .notebook.simulation import _validate_snapshot

            _validate_snapshot(run)
        yield run, run["source"].time, run["groups"], lambda i: run["groups"][i]
        return
    if not isinstance(run, (str, Path)):
        raise WaveformExportError(
            "Pass a completed simulation or the path to a saved simulation folder."
        )
    root = Path(run).expanduser()
    if root.name == "simulation_records.npz":
        root = root.parent
    files = (root / "simulation_records.npz", root / "simulation_settings.json")
    if not all(p.is_file() for p in files):
        raise WaveformExportError(
            f"Choose a saved SRipple simulation. Keep simulation_records.npz and simulation_settings.json together in {root}."
        )
    meta = json.loads(files[1].read_text(encoding="utf-8-sig"))
    with np.load(files[0], allow_pickle=False) as z:
        hashes = meta.get("array_sha256", {})
        count = len(meta["receiver_groups"])
        modern = _depth_layout(
            meta, count, _depth_indices(z.files), _depth_indices(hashes)
        )

        sealed = _verify_settings(meta, z, hashes)

        def array(key):
            a = z[key]
            expected = hashes.get(key)
            if (hashes or _needs_depth(meta)) and not expected:
                raise WaveformExportError(
                    f"Missing checksum for {key}. Restore the matching native settings."
                )
            digest = (
                _typed_digest(a)
                if sealed
                else hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
            )
            if expected and digest != expected:
                raise WaveformExportError(
                    f"Checksum mismatch for {key}. Restore the matching native records and settings."
                )
            return a

        # Invalid depth data invalidate the geometry of the run. Check before
        # writing any selected group, including when strict=False.
        depths = {}
        if modern:
            for i in range(count):
                z_key = f"group_{i}_depth_m"
                depths[i] = _array(array(z_key), "Receiver depth_m", 1)
                if depths[i].shape != array(f"group_{i}_x_m").shape:
                    raise WaveformExportError(
                        "Supply one depth per receiver before exporting."
                    )

        def group(i):
            fields = {k: array(f"group_{i}_{k}") for k in ("x_m", "offset_m", "traces")}
            if modern:
                fields["depth_m"] = depths[i]
            return dict(meta["receiver_groups"][i], **fields)

        yield meta, array("time_s"), meta["receiver_groups"], group


def _group(g, i, t, sx, direction, sz=0.0):
    kind = g["type"]
    if kind not in SENSOR_TYPES:
        raise WaveformExportError(
            f"Unknown receiver type {kind!r}. Use a supported simulation sensor."
        )
    comp, order, unit = SENSOR_TYPES[kind]
    if (g["component"], g["derivative_order"], g["unit"]) != (comp, order, unit):
        raise WaveformExportError(
            f"{kind} component or unit mismatch. Export the unedited simulation result."
        )
    if (direction == "transverse") != (comp == "ut"):
        raise WaveformExportError(
            "Source direction and receiver component disagree. Check the simulation."
        )
    x = _array(g["x_m"], "Receiver x_m", 1)
    y = _array(g["traces"], "Receiver traces", 2)
    if y.shape != (len(t), len(x)):
        raise WaveformExportError(
            f"Traces have shape {y.shape}. Expected ({len(t)}, {len(x)}) in time × receiver order."
        )
    if "time_s" in g and not np.array_equal(g["time_s"], t):
        raise WaveformExportError(
            "Receiver and source sampling differ. Re-run this group on the same time grid."
        )
    z = _array(g.get("depth_m", np.zeros_like(x)), "Receiver depth_m", 1)
    if z.shape != x.shape or not np.isfinite(sz):
        raise WaveformExportError(
            "Check source depth and supply one depth per receiver."
        )
    if np.any((x == sx) & (z == sz)) or len(
        np.unique(np.column_stack([x, z]), axis=0)
    ) != len(x):
        raise WaveformExportError(
            "Use distinct receiver positions away from the source."
        )
    offsets = _array(g["offset_m"], "Receiver offset_m", 1)
    if offsets.shape != x.shape or not np.allclose(
        offsets, abs(x - sx), rtol=1e-11, atol=1e-10
    ):
        raise WaveformExportError(
            "Receiver offsets disagree with source and receiver positions."
        )
    gauge = g.get("gauge_length_m")
    return {
        "group": i,
        "label": str(g["label"]),
        "type": kind,
        "unit": unit,
        "component": comp,
        "derivative_order": order,
        "gauge_length_m": None if gauge is None else float(gauge),
        "source_x_m": sx,
        "source_depth_m": sz,
        "depth_m": z.tolist(),
        "x_m": x.tolist(),
        "offset_m": offsets.tolist(),
    }, y


def _float32(a):
    with np.errstate(over="ignore", under="ignore"):
        out = a.astype("<f4")
    if not np.isfinite(out).all() or np.any((out == 0) & (a != 0)):
        raise WaveformExportError(
            "Samples exceed the float32 range or underflow to zero. Use CSV, MiniSEED or native NPZ for float64. No rescaling was applied."
        )
    return out


def _strings(lines):
    # SEG-2 strings have a two-byte length including that length and the NUL.
    result = bytearray()
    for line in lines:
        text = line.encode("ascii") + b"\0"
        result += struct.pack("<H", len(text) + 2) + text
    result += b"\0\0"
    return bytes(result) + b"\0" * (-len(result) % 4)


def _dat(path, g, y, dt):
    n, nr = y.shape
    if nr > 16383:
        raise WaveformExportError(
            "SEG-2 permits at most 16,383 receiver pointers per file. Split this receiver group."
        )
    if 4 * n * nr >= 2**32:
        raise WaveformExportError(
            "SEG-2 exceeds the 32-bit file offset limit. Split this group or shorten the record."
        )
    header = struct.pack("<4H6B18x", 0x3A55, 1, 4 * nr, nr, 1, 0, 0, 1, 10, 0)
    file_info = _strings(
        [
            "TRACE_SORT COMMON_SOURCE",
            "UNITS METERS",
            "NOTE SRipple synthetic time zero. See waveforms.json.",
        ]
    )
    pos = 32 + 4 * nr + len(file_info)
    starts, descriptors = [], []
    for j, x in enumerate(g["x_m"], 1):
        fields = _strings(
            [
                f"CHANNEL_NUMBER {j}",
                f"RECEIVER_STATION_NUMBER {j}",
                f"SRIPPLE_SOURCE_Z_M {g['source_depth_m']:.17g}",
                f"SRIPPLE_RECEIVER_Z_M {g['depth_m'][j - 1]:.17g}",
                f"SOURCE_LOCATION {g['source_x_m']:.17g}",
                f"RECEIVER_LOCATION {x:.17g}",
                f"SAMPLE_INTERVAL {dt:.17g}",
                "DELAY 0",
                "SKEW 0",
                "DESCALING_FACTOR 1",
                "AMPLITUDE_RECOVERY NONE",
                f"SRIPPLE_SENSOR {g['type']}",
                f"SRIPPLE_UNIT {g['unit']}",
            ]
        )
        desc = struct.pack("<HHIIB19x", 0x4422, 32 + len(fields), 4 * n, n, 4) + fields
        starts.append(pos)
        descriptors.append(desc)
        pos += len(desc) + 4 * n
    if pos >= 2**32:
        raise WaveformExportError(
            "SEG-2 file exceeds 32-bit offsets. Split this group or shorten the simulation."
        )
    with path.open("xb") as fp:
        fp.write(header)
        fp.write(struct.pack(f"<{nr}I", *starts))
        fp.write(file_info)
        for desc, trace in zip(descriptors, y.T):
            fp.write(desc)
            fp.write(_float32(trace).tobytes())
    return {
        "format": "SEG-2 revision 1",
        "encoding": "IEEE float32 little-endian",
        "delay_s": 0.0,
    }


def _su(path, g, y, dt):
    n, nr = y.shape
    us = round(dt * 1e6)
    if not 1 <= us <= 65535 or abs(dt * 1e6 - us) > 1e-8:
        raise WaveformExportError(
            f"SU needs an integer sample interval of 1–65535 microseconds. Got {dt * 1e6:.12g} microseconds. Change SAMPLE_INTERVAL_S or choose SEG-2/MiniSEED."
        )
    if n > 65535:
        raise WaveformExportError(
            f"SU holds at most 65,535 samples per trace. Got {n:,}. Shorten RECORD_DURATION_S or use SEG-2/MiniSEED."
        )
    coords = np.array(
        [g["source_x_m"]] + g["x_m"] + [g["source_depth_m"]] + g["depth_m"]
    )
    for factor in (1, 10, 100, 1000, 10000):
        ints = np.rint(coords * factor)
        if (
            np.all(abs(ints) <= 2147483647)
            and np.allclose(coords, ints / factor, rtol=0, atol=1.0e-10)
            and len(np.unique(ints)) == len(np.unique(coords))
        ):
            break
    else:
        raise WaveformExportError(
            "SU cannot represent these x positions with one signed 32-bit coordinate scale (finest 0.0001 m). Use SEG-2/MiniSEED or adjust the coordinates."
        )
    sx = int(ints[0])
    notes = []
    if n > 32767 or us > 32767:
        notes.append(
            "Use a reader with unsigned ns and dt and explicit little-endian byte order. Some SU readers use signed 16-bit fields."
        )
    with path.open("xb") as fp:
        for j, trace in enumerate(y.T, 1):
            h = bytearray(240)
            struct.pack_into("<iiii", h, 0, j, j, 1, j)
            struct.pack_into("<h", h, 28, 1)
            dx = int(ints[j]) - sx
            if dx % factor == 0 and abs(dx // factor) <= 2147483647:
                struct.pack_into("<i", h, 36, dx // factor)
            elif "offset" not in " ".join(notes):
                notes.append(
                    "The integer offset field is zero for nonrepresentable distances. Use scaled gx and sx."
                )
            # Relative elevations referenced to z=0, scalar at bytes 69-70.
            struct.pack_into("<ii", h, 40, -int(ints[nr + 1 + j]), -int(ints[nr + 1]))
            struct.pack_into("<h", h, 68, -factor if factor != 1 else 1)
            struct.pack_into(
                "<hiiiiH",
                h,
                70,
                -factor if factor != 1 else 1,
                sx,
                0,
                int(ints[j]),
                0,
                1,
            )
            struct.pack_into("<HH", h, 114, n, us)
            struct.pack_into("<f", h, 180, dt)
            struct.pack_into("<i", h, 204, nr)
            fp.write(h)
            fp.write(_float32(trace).tobytes())
    return {
        "format": "Seismic Unix",
        "encoding": "IEEE float32 little-endian",
        "notes": notes,
        "coordinate_divisor": factor,
        "sample_interval_us": us,
    }


def _band(rate):
    for threshold, code in ((5000, "J"), (1000, "G"), (250, "D"), (80, "E"), (10, "S")):
        if rate >= threshold:
            return code
    if rate > 1:
        return "M"
    for threshold, code in (
        (1, "L"),
        (0.1, "V"),
        (0.01, "U"),
        (0.001, "W"),
        (0.0001, "R"),
        (0.00001, "P"),
        (0.000001, "T"),
    ):
        if rate >= threshold:
            return code
    return "Q"


def _miniseed(path, g, y, dt):
    try:
        from obspy import Stream, Trace, UTCDateTime, read
    except ImportError as exc:
        raise WaveformExportError(
            "MiniSEED requires ObsPy. Install obspy in this kernel and restart, or choose SEG-2/SU."
        ) from exc
    if y.shape[1] > 99999 or g["group"] >= 100:
        raise WaveformExportError(
            "MiniSEED station or location IDs exhausted. Use fewer than 100,000 receivers and group indices below 100."
        )
    rate = 1.0 / dt
    # Local synthetic IDs, not claims about a physical instrument or acquisition.
    comp = g["component"]
    suffix = {"uz": "HZ", "ux": "HR", "ut": "HT", "exx": "S1", "p": "DH"}[comp]
    if g["derivative_order"] == 2:
        suffix = "N" + suffix[1]
    channel = _band(rate) + suffix
    location = f"{g['group']:02}"
    start = UTCDateTime(_EPOCH)
    identifiers = []
    stream = Stream()
    for j, trace in enumerate(y.T, 1):
        head = {
            "network": "XX",
            "station": f"R{j:04}",
            "location": location,
            "channel": channel,
            "sampling_rate": rate,
            "starttime": start,
        }
        tr = Trace(np.ascontiguousarray(trace, dtype=np.float64), header=head)
        identifiers.append(tr.id)
        stream.append(tr)
    stream.write(str(path), format="MSEED", encoding="FLOAT64", reclen=4096)
    del stream
    check = read(str(path), format="MSEED")
    by_id = {tr.id: tr for tr in check}
    if len(check) != len(identifiers) or set(by_id) != set(identifiers):
        raise WaveformExportError(
            "MiniSEED split or lost receiver records. Choose an exactly representable sampling rate or use SEG-2."
        )
    for key, trace in zip(identifiers, y.T):
        tr = by_id[key]
        if not np.isclose(tr.stats.sampling_rate, rate, rtol=1e-10, atol=0):
            raise WaveformExportError(
                f"MiniSEED changed {rate:.12g} Hz to {tr.stats.sampling_rate:.12g} Hz. Use a simpler sample interval or SEG-2."
            )
        if tr.stats.starttime != start or not np.array_equal(tr.data, trace):
            raise WaveformExportError(
                "MiniSEED read-back changed time or sample values. Use the native records."
            )
    return {
        "format": "MiniSEED 2",
        "encoding": "IEEE float64",
        "seed_ids": identifiers,
        "time_origin_utc": _EPOCH,
        "synthetic_epoch": True,
    }


def _csv(path, g, y, time):
    """One physical time sample per row, in the original receiver order."""
    columns = ["time_s"] + [
        f"R{i:04d}_x={x!r}m"
        + (
            f"_z={g['depth_m'][i - 1]!r}m"
            if any(g["depth_m"]) or g["source_depth_m"]
            else ""
        )
        + f" [{g['unit']}]"
        for i, x in enumerate(g["x_m"], 1)
    ]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        # The original time array preserves the exact samples. Python float
        # representations round-trip to float64 without building a second matrix.
        for t, samples in zip(time, y):
            writer.writerow([float(t), *samples.tolist()])
    return {"format": "CSV", "encoding": "UTF-8", "columns": columns, "delimiter": ","}


_WRITERS = {"csv": _csv, "dat": _dat, "su": _su, "miniseed": _miniseed}


def _validate_export(meta, time, available, groups):
    """Validate common inputs before creating an output folder."""
    t = _array(time, "Time samples", 1)
    if (
        len(t) < 2
        or t[0] != 0
        or t[1] <= 0
        or not np.allclose(np.diff(t), t[1], rtol=1e-9, atol=0)
    ):
        raise WaveformExportError(
            "Waveform export needs a uniform, increasing time grid starting at 0 seconds. Use the unmodified simulation."
        )
    dt = float(t[1])
    sx = float(meta["source_x_m"])
    direction = meta.get("source_direction", "vertical")
    if not np.isfinite(sx) or direction not in ("vertical", "radial", "transverse"):
        raise WaveformExportError(
            "Check the source coordinate and direction in the simulation."
        )
    if groups is None:
        groups = list(range(len(available)))
    if (
        not isinstance(groups, (list, tuple))
        or not groups
        or any(
            isinstance(i, bool)
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(available)
            for i in groups
        )
        or len(set(groups)) != len(groups)
    ):
        raise WaveformExportError(
            f"Choose distinct group indices from 0 to {len(available) - 1}, or groups=None for all."
        )
    return t, dt, sx, direction, groups


def _write(run, root, formats, groups, strict):
    with _open_run(run) as (meta, time, available, get_group):
        t, dt, sx, direction, groups = _validate_export(meta, time, available, groups)
        report = {
            "exporter": __version__,
            "simulation_version": meta.get("version"),
            "source_x_m": sx,
            "source_direction": direction,
            "time_origin_s": 0.0,
            "sample_interval_s": dt,
            "samples_per_trace": len(t),
            "groups": [],
            "files": [],
            "errors": [],
        }
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".sripple_export_") as tmp:
            stage = Path(tmp) / "waveforms"
            stage.mkdir()
            for index in groups:
                i = int(index)
                try:
                    g, y = _group(
                        get_group(i),
                        i,
                        t,
                        sx,
                        direction,
                        float(meta.get("source_depth_m", 0.0)),
                    )
                except (KeyError, ValueError, TypeError) as exc:
                    report["errors"].append(f"Group {i}: {exc}")
                    continue
                report["groups"].append(g)
                for fmt in formats:
                    file = stage / f"group_{i:02}_{g['type']}.{fmt}"
                    try:
                        info = _WRITERS[fmt](file, g, y, t if fmt == "csv" else dt)
                        report["files"].append(
                            dict(
                                name=file.name,
                                group=i,
                                bytes=file.stat().st_size,
                                **info,
                            )
                        )
                    except Exception as exc:
                        if file.exists():
                            file.unlink()
                        report["errors"].append(
                            f"Group {i} ({g['label']}), .{fmt}: {exc}"
                        )
                del y
            if report["errors"] and strict:
                raise WaveformExportError(
                    "No waveform files saved. " + " | ".join(report["errors"])
                )
            (stage / "waveforms.json").write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
            )
            dest = root / "waveforms"
            num = 1
            while dest.exists():
                dest = root / f"waveforms_{num:03}"
                num += 1
            stage.rename(dest)
            report["folder"] = str(dest.resolve())
            return report


def export_waveforms(
    simulation,
    folder=None,
    *,
    formats=("dat", "miniseed", "su"),
    groups=None,
    strict=True,
):
    """Export a simulation result or saved simulation folder into a fresh subfolder.

    Pass one format name or a list. Choose 'csv' for a time_s column and one
    physical trace per receiver, with position in metres and units in the
    header. CSV is opt-in. 'dat' is SEG-2, 'miniseed' requires ObsPy
    and 'su' is little-endian Seismic Unix. Each selected receiver group (zero
    based) is written separately. A JSON file preserves positions and units.
    Use strict=False to retain valid formats and inspect report['errors'].
    The default raises WaveformExportError without publishing a partial set.
    For a saved simulation the output parent defaults to the original run.
    For an in-memory result provide folder explicitly. Returns a report dict.
    """
    formats = _formats(formats)
    if not isinstance(strict, bool):
        raise WaveformExportError("Choose strict=True or strict=False.")
    if folder is None:
        if not isinstance(simulation, (str, Path)):
            raise WaveformExportError(
                "Provide an output folder for an in-memory simulation."
            )
        folder = Path(simulation)
        if folder.name == "simulation_records.npz":
            folder = folder.parent
    try:
        return _write(simulation, Path(folder).expanduser(), formats, groups, strict)
    except WaveformExportError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        BadZipFile,
        EOFError,
    ) as exc:
        raise WaveformExportError(
            f"Cannot export waveforms. Check the native run and write access to {folder}. {exc}"
        ) from exc
