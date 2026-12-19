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
from .profile import DAMPING_MODELS
from .profile import Layer, HalfSpace, Water, SeabedProfile
from .tlm import MeshOptions, ModalResult, compute_modes, SENSORS, elastic_reference, convergence_check, legacy_search_band
from .exact import (vertical_green, synthetic_vertical_records, seabed_impedance, hankel_amplitude,
                    ricker_spectrum, to_time_domain)
from .beamforming import fdbf_power, pick_maximum
from .adaptive import AccuracyOptions, AccuracyError, compute_modes_auto

__all__ = ["DAMPING_MODELS", "Layer", "HalfSpace", "Water", "SeabedProfile", "MeshOptions", "ModalResult",
           "compute_modes", "legacy_search_band", "compute_modes_auto", "AccuracyOptions", "AccuracyError", "SENSORS", "elastic_reference", "convergence_check", "vertical_green", "synthetic_vertical_records",
           "seabed_impedance", "hankel_amplitude", "ricker_spectrum", "to_time_domain", "fdbf_power", "pick_maximum"]
from .version import __version__

from .control import RunControl, CalculationInterrupted, CalculationCancelled, CalculationTimeout
from .result_io import save_result, load_result
__all__ += ["RunControl", "CalculationInterrupted", "CalculationCancelled", "CalculationTimeout", "save_result", "load_result"]

from .cache import ElasticReferenceCache
__all__ += ["ElasticReferenceCache"]

from .continuum import (ContinuumOptions, ContinuumResult, ContinuumError, solve_continuum_modes,
                        verify_modes, ModeShape, mode_shape, displacement_snapshot)
__all__ += ["ContinuumOptions", "ContinuumResult", "ContinuumError", "solve_continuum_modes",
            "verify_modes", "ModeShape", "mode_shape", "displacement_snapshot"]

from .synthetics import synthetic_sensor_records, SyntheticConvergenceError
__all__ += ["synthetic_sensor_records", "SyntheticConvergenceError"]

from .sources import SampledSource, SOURCE_KINDS, prepare_source, synthesize_source_records
__all__ += ["SampledSource", "SOURCE_KINDS", "prepare_source", "synthesize_source_records"]

from .love import (LoveOptions,LoveModeResult,LoveError,LoveModeShape,compute_love_modes,
                   sh_surface_green,love_mode_shape)
__all__ += ["LoveOptions","LoveModeResult","LoveError","LoveModeShape","compute_love_modes",
            "sh_surface_green","love_mode_shape"]

from .tracking import TrackingOptions, track_branches, branch_curves
__all__ += ["TrackingOptions", "track_branches", "branch_curves"]

from .decomposition import decompose_wavefield, WavefieldDecomposition, WavefieldComparison, DecompositionError
__all__ += ["decompose_wavefield", "WavefieldDecomposition", "WavefieldComparison", "DecompositionError"]

from .waveform_io import export_waveforms, WaveformExportError
__all__ += ["export_waveforms", "WaveformExportError"]
