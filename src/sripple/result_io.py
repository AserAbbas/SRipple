# SPDX-License-Identifier: GPL-3.0-or-later
"""Versioned result archives: JSON plus numeric NPZ arrays, never pickle."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from .profile import SeabedProfile, Water, _material_types

_SCHEMA = 1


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
            return {"$float": "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")}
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
    text = json.dumps(manifest, allow_nan=False, separators=(",", ":"))
    with Path(path).open("wb" if overwrite else "xb") as stream:
        np.savez_compressed(stream, manifest=np.array(text), **arrays)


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

        profile = decode(manifest["profile"])
        if (
            profile.get("damping_model", "hysteretic") in ("kjartansson", "kelvin_voigt")
            and manifest["schema_version"] != 2
        ):
            raise ValueError("Causal material profiles require archive schema 2")
        layer_cls, half_cls = _material_types(profile.get("damping_model", "hysteretic"))
        p = SeabedProfile(
            tuple(layer_cls(**v) for v in profile["layers"]),
            half_cls(**profile["halfspace"]),
            None if profile["water"] is None else Water(**profile["water"]),
            damping_model=profile.get("damping_model", "hysteretic"),
            reference_frequency_hz=profile.get("reference_frequency_hz"),
        )
        data = {k: decode(v) for k, v in manifest["content"].items()}
    f, v = data["frequency"], data["velocity"]
    if f.ndim != 1 or v.ndim != 2 or v.shape[0] != len(f):
        raise ValueError("Invalid archived result dimensions")
    for name in ["attenuation", "tracking_ok", "elastic_rank"]:
        if data[name] is not None and data[name].shape != v.shape:
            raise ValueError("Invalid archived " + name + " dimensions")
    if any(a.shape != v.shape for a in data["amplitude"].values()):
        raise ValueError("Invalid archived sensor dimensions")
    return ModalResult(profile=p, **data)
