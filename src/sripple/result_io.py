# SPDX-License-Identifier: GPL-3.0-or-later
"""Versioned result archives: JSON plus numeric NPZ arrays, never pickle."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .profile import (
    SeabedProfile,
    Water,
    _ResolvedLayer,
    _ResolvedHalfSpace,
    _material_types,
)

_SCHEMA = 1


def _validate_modal(result):
    """Missing damping must not turn a lossy calculation into an elastic one."""
    f, v = result.frequency, result.velocity
    if (
        not isinstance(f, np.ndarray)
        or not isinstance(v, np.ndarray)
        or f.ndim != 1
        or v.ndim != 2
        or v.shape[0] != len(f)
        or f.dtype.kind not in "iuf"
        or v.dtype.kind not in "iuf"
        or not np.all(np.isfinite(f) & (f > 0))
        or np.any(np.isinf(v) | (v <= 0))
    ):
        raise ValueError("Invalid archived frequencies or phase velocities")
    for name in ("attenuation", "tracking_ok", "elastic_rank"):
        a = getattr(result, name)
        if a is not None and (not isinstance(a, np.ndarray) or a.shape != v.shape):
            raise ValueError("Invalid archived " + name + " dimensions")
    if any(a.shape != v.shape for a in result.amplitude.values()):
        raise ValueError("Invalid archived sensor dimensions")
    settings = (result.run_metadata or {}).get("settings", {})
    alpha = result.attenuation
    if alpha is None:
        if result.profile.max_damping(settings.get("damping", 0.0)) > 0:
            raise ValueError(
                "Missing attenuation in a damped modal result. Restore the original archive."
            )
    elif (
        alpha.dtype.kind not in "iuf"
        or np.isinf(alpha).any()
        or np.any(np.isfinite(v) & ~np.isfinite(alpha))
    ):
        raise ValueError("Invalid attenuation for a resolved mode")
    if result.tracking_ok is not None and (
        result.tracking_ok.dtype.kind != "b"
        or np.any(np.isfinite(v) & ~result.tracking_ok)
    ):
        raise ValueError("Invalid tracking status for a resolved mode")


def _write_archive(path, overwrite, text, arrays):
    """Stage replacements beside the destination so failure preserves its contents."""
    path = Path(path)
    if not overwrite:
        with path.open("xb") as stream:
            np.savez_compressed(stream, manifest=np.array(text), **arrays)
        return
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "modal.npz"
        np.savez_compressed(temp, manifest=np.array(text), **arrays)
        temp.replace(path)


def _restore_profile(profile, manifest):
    model = profile.get("damping_model", "hysteretic")
    if model in ("kjartansson", "kelvin_voigt") and manifest["schema_version"] != 2:
        raise ValueError("Causal material profiles require archive schema 2")
    layer_cls, half_cls = _material_types(model)
    layers = profile["layers"]
    # A resolved Kelvin-Voigt snapshot contains effective losses, not
    # user-entered reference ratios. Preserve that distinction on reload.
    resolved = manifest.get("resolved_materials", [False] * (len(layers) + 1))
    if (
        len(resolved) != len(layers) + 1
        or any(type(x) is not bool for x in resolved)
        or (any(resolved) and model != "hysteretic")
    ):
        raise ValueError("Invalid resolved material layout")
    return SeabedProfile(
        tuple(
            (_ResolvedLayer if resolved[i] else layer_cls)(**v)
            for i, v in enumerate(layers)
        ),
        (_ResolvedHalfSpace if resolved[-1] else half_cls)(**profile["halfspace"]),
        None if profile["water"] is None else Water(**profile["water"]),
        damping_model=model,
        reference_frequency_hz=profile.get("reference_frequency_hz"),
    )


def save_result(result, path, *, overwrite=False):
    """Save a P-SV modal result in a non-pickle NPZ archive.

    Parameters
    ----------
    result : result object
        Successful result object for this operation; use its
        accepted/tracking/accuracy flags to distinguish usable modes.
    path : str or pathlib.Path
        Target filename, normally ending in .npz.
    overwrite : bool, optional
        Default: False.
        False rejects an existing archive; True explicitly permits replacing it.

    Returns
    -------
    None
        The archive is written to the exact supplied path.

    Notes
    -----
    Save a result including profile, raw arrays, provenance and diagnostics.

    Exact path is used; existing files are refused by default. No callables,
    cache objects or pickle data are stored. Arrays retain dtype and shape.
    """
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError("overwrite must be True or False")
    _validate_modal(result)
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object arrays cannot be saved")
            key = "array_" + str(len(arrays))
            arrays[key] = value
            return {"$array": key}
        if isinstance(value, np.generic):
            return encode(value.item())
        if isinstance(value, complex):
            return {"$complex": [value.real, value.imag]}
        if is_dataclass(value):
            return {"$dataclass": type(value).__name__, "values": encode(asdict(value))}
        if isinstance(value, dict):
            if not all(isinstance(k, str) for k in value):
                raise TypeError("Archive dictionary keys must be strings")
            return {"$dict": {k: encode(v) for k, v in value.items()}}
        if isinstance(value, tuple):
            return {"$tuple": [encode(v) for v in value]}
        if isinstance(value, list):
            return [encode(v) for v in value]
        if value is None or isinstance(value, (str, int, bool)):
            return value
        if isinstance(value, float):
            if np.isfinite(value):
                return value
            return {
                "$float": "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")
            }
        raise TypeError(f"Unsupported archive value: {type(value).__name__}")

    content = {
        name: encode(getattr(result, name))
        for name in [
            "frequency",
            "velocity",
            "amplitude",
            "n_dof",
            "attenuation",
            "tracking_ok",
            "elastic_rank",
            "diagnostics",
            "run_metadata",
        ]
    }
    manifest = {
        "format": "sripple.result",
        "schema_version": 2 if result.profile.frequency_dependent else _SCHEMA,
        "profile": encode(asdict(result.profile)),
        "content": content,
    }
    materials = result.profile.layers + (result.profile.halfspace,)
    resolved = [isinstance(m, (_ResolvedLayer, _ResolvedHalfSpace)) for m in materials]
    if any(resolved):
        manifest["resolved_materials"] = resolved
    text = json.dumps(manifest, allow_nan=False, separators=(",", ":"))
    _write_archive(path, overwrite, text, arrays)


def load_result(path):
    """Load a P-SV result archive without executable pickle objects.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing result archive saved by save_result.

    Returns
    -------
    ModalResult
        Reconstructed model, arrays, diagnostics and run metadata. Supports
        SRipple, SeisRipple and legacy Scholte PM modal archives (schemas 1 and 2).

    Notes
    -----
    Read the documented numeric/JSON archive with allow_pickle=False.
    """
    from .tlm import MeshOptions, ModalResult

    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"].item()))
        if manifest.get("format") not in (
            "sripple.result",
            "seisripple.result",
            "scholte_pm.result",
        ) or manifest.get("schema_version") not in (1, 2):
            raise ValueError("Unsupported result archive format or schema version")

        def decode(value):
            if isinstance(value, list):
                return [decode(v) for v in value]
            if not isinstance(value, dict):
                return value
            if "$array" in value:
                a = archive[value["$array"]]
                if a.dtype.hasobject:
                    raise ValueError("Object arrays are not permitted")
                return a.copy()
            if "$complex" in value:
                return complex(*value["$complex"])
            if "$float" in value:
                return float(value["$float"])
            if "$tuple" in value:
                return tuple(decode(v) for v in value["$tuple"])
            if "$dict" in value:
                return {k: decode(v) for k, v in value["$dict"].items()}
            if "$dataclass" in value:
                data = decode(value["values"])
                if value["$dataclass"] == "MeshOptions":
                    return MeshOptions(**data)
                raise ValueError("Unsupported archive dataclass")
            raise ValueError("Invalid archive value")

        p = _restore_profile(decode(manifest["profile"]), manifest)
        data = {k: decode(v) for k, v in manifest["content"].items()}
    result = ModalResult(profile=p, **data)
    _validate_modal(result)
    return result
