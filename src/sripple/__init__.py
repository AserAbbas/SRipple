# SPDX-License-Identifier: GPL-3.0-or-later
"""SRipple models Scholte, Rayleigh and Love waves in layered media.

Quick start::

    import numpy as np
    from sripple import SeabedProfile, compute_modes
    prof = SeabedProfile.from_arrays(thickness=[6, 8], vs=[250, 130, 350],
                                     vp=[1600, 1520, 1750], density=[1900, 1700, 1950],
                                     water_depth=10)
    res = compute_modes(prof, np.arange(2, 40.5, 0.5))
    v_pred, mode = res.predominant("uz")
"""
from .adaptive import AccuracyError, AccuracyOptions, compute_modes_auto
from .beamforming import fdbf_power, pick_maximum
from .exact import (
                    hankel_amplitude,
                    ricker_spectrum,
                    seabed_impedance,
                    synthetic_vertical_records,
                    to_time_domain,
                    vertical_green,
)
from .profile import DAMPING_MODELS, HalfSpace, Layer, SeabedProfile, Water
from .tlm import (
                    SENSORS,
                    MeshOptions,
                    ModalResult,
                    compute_modes,
                    convergence_check,
                    elastic_reference,
                    legacy_search_band,
)

__all__ = ["DAMPING_MODELS", "Layer", "HalfSpace", "Water", "SeabedProfile", "MeshOptions", "ModalResult",
           "compute_modes", "legacy_search_band", "compute_modes_auto", "AccuracyOptions", "AccuracyError", "SENSORS", "elastic_reference", "convergence_check", "vertical_green", "synthetic_vertical_records",
           "seabed_impedance", "hankel_amplitude", "ricker_spectrum", "to_time_domain", "fdbf_power", "pick_maximum"]
from .control import (
                    CalculationCancelled,
                    CalculationInterrupted,
                    CalculationTimeout,
                    RunControl,
)
from .result_io import load_result, save_result
from .version import __version__ as _package_version

__version__ = _package_version

__all__ += ["RunControl", "CalculationInterrupted", "CalculationCancelled", "CalculationTimeout", "save_result", "load_result"]

from .cache import ElasticReferenceCache

__all__ += ["ElasticReferenceCache"]

from .continuum import (
                    ContinuumError,
                    ContinuumOptions,
                    ContinuumResult,
                    ModeShape,
                    displacement_snapshot,
                    mode_shape,
                    solve_continuum_modes,
                    verify_modes,
)

__all__ += ["ContinuumOptions", "ContinuumResult", "ContinuumError", "solve_continuum_modes",
            "verify_modes", "ModeShape", "mode_shape", "displacement_snapshot"]

from .synthetics import SyntheticConvergenceError, synthetic_sensor_records

__all__ += ["synthetic_sensor_records", "SyntheticConvergenceError"]

from .sources import (
                    SOURCE_KINDS,
                    SampledSource,
                    prepare_source,
                    synthesize_source_records,
)

__all__ += ["SampledSource", "SOURCE_KINDS", "prepare_source", "synthesize_source_records"]

from .love import (
                    LoveError,
                    LoveModeResult,
                    LoveModeShape,
                    LoveOptions,
                    compute_love_modes,
                    love_mode_shape,
                    sh_surface_green,
)

__all__ += ["LoveOptions","LoveModeResult","LoveError","LoveModeShape","compute_love_modes",
            "sh_surface_green","love_mode_shape"]

from .tracking import TrackingOptions, branch_curves, track_branches

__all__ += ["TrackingOptions", "track_branches", "branch_curves"]

from .decomposition import (
                    DecompositionError,
                    WavefieldComparison,
                    WavefieldDecomposition,
                    decompose_wavefield,
)

__all__ += ["decompose_wavefield", "WavefieldDecomposition", "WavefieldComparison", "DecompositionError"]

from .waveform_io import WaveformExportError, export_waveforms

__all__ += ["export_waveforms", "WaveformExportError"]
