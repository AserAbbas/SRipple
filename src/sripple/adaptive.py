# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic discretization checks for isotropic 1-D trapped-wave models.

The controller checks empirical convergence, not a proof of continuum mode
completeness. It refines the solid, water and half-space separately and then
checks their combined refinement. Unverified results are rejected by default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Iterable, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cache import ElasticReferenceCache
from .control import CalculationInterrupted, checkpoint, controlled
from .profile import (
    SeabedProfile,
    _boolean,
    _damping_ratio,
    _integer_count,
    _positive_scalar,
)
from .provenance import run_metadata as build_run_metadata
from .tlm import (
    MeshLimitError,
    MeshOptions,
    ModalResult,
    _check_frequencies,
    compute_modes,
)

__all__ = ["AccuracyOptions", "AccuracyError", "compute_modes_auto"]


@dataclass(frozen=True)
class AccuracyOptions:
    """Empirical mesh-convergence targets and finite work limits.

    Parameters
    ----------
    velocity_rtol : float, default 1e-4
        Relative phase-speed agreement target (1e-4 is 0.01%).
    attenuation_rtol : float, default 1e-3
        Relative attenuation target, combined with the absolute-over-k term below.
    attenuation_atol_over_k : float, default 1e-8
        Dimensionless floor: allowed alpha difference includes this times |Re(k)|.
    amplitude_rtol : float, default 5e-3
        Relative Hankel-coefficient target (0.5%), for requested amplitudes.
    amplitude_floor : float, default 1e-6
        Ignore coefficients smaller than this fraction of that sensor's maximum
        in both compared runs. All supported point sensors are otherwise checked.
    mode_match_rtol : float, default .1
        Maximum relative wavenumber separation for matching modes between meshes.
    max_refinements : int, default 5
        Maximum refinement attempts per frequency-band calculation.
    max_solver_calls : int, default 200
        Global band-grid solver-call budget, including retries.
    max_dof : int, default 1200
        Maximum dense matrix dimension, checked before allocation.
    max_distance : float or None, default None
        Optional propagation distance r in metres, requiring
        abs(delta alpha)*r <= log_amplitude_tol.
    log_amplitude_tol : float, default 1e-3
        Allowed dimensionless change in log amplitude over max_distance.
    frequency_band_ratio : float or None, default 2
        Largest max/min frequency ratio per mesh band. None disables band grouping.
    initial_pml_growth : float, default 2
        Initial half-space length growth ratio when mesh=None, greater than one.
    initial_n_pml : int, default 20
        Initial number of half-space elements when mesh=None.

    Notes
    -----
    Solid, water and half-space refinements and their combined refinement must
    agree. These are empirical numerical checks, not proof of complete mode
    discovery, model validity or uncertainty in material properties.
    """

    velocity_rtol: float = 1e-4
    attenuation_rtol: float = 1e-3
    attenuation_atol_over_k: float = 1e-8
    amplitude_rtol: float = 5e-3
    amplitude_floor: float = 1e-6
    mode_match_rtol: float = 0.1
    max_refinements: int = 5
    max_solver_calls: int = 200
    max_dof: int = 1200
    max_distance: Optional[float] = None
    log_amplitude_tol: float = 1e-3

    frequency_band_ratio: Optional[float] = 2.0
    initial_pml_growth: float = 2.0
    initial_n_pml: int = 20

    def __post_init__(self):
        for name in (
            "velocity_rtol",
            "attenuation_rtol",
            "attenuation_atol_over_k",
            "amplitude_rtol",
            "amplitude_floor",
            "mode_match_rtol",
            "log_amplitude_tol",
        ):
            object.__setattr__(self, name, _positive_scalar(getattr(self, name), name))
        if self.amplitude_floor >= 1 or self.mode_match_rtol >= 1:
            raise ValueError("amplitude_floor and mode_match_rtol must be less than one")
        for name in ("max_refinements", "max_solver_calls", "max_dof", "initial_n_pml"):
            object.__setattr__(self, name, _integer_count(getattr(self, name), name))
        for name in ("initial_pml_growth", "frequency_band_ratio", "max_distance"):
            value = getattr(self, name)
            if name == "initial_pml_growth" or value is not None:
                object.__setattr__(self, name, _positive_scalar(value, name))
        if self.initial_pml_growth <= 1:
            raise ValueError("initial_pml_growth must exceed one")
        if self.frequency_band_ratio is not None and self.frequency_band_ratio <= 1:
            raise ValueError("frequency_band_ratio must exceed one or be None")


class AccuracyError(RuntimeError):
    """Automatic accuracy could not be established within the configured limits.

    ``result`` is the last approximate ModalResult, if a solve was possible.
    Its diagnostics explain which comparisons failed. No result is certified
    by the existence of this exception or its approximate result.
    """

    def __init__(self, message: str, result: Optional[ModalResult] = None):
        super().__init__(message)
        self.result = result


class _WorkLimit(RuntimeError):
    pass


def _compare_modes(
    base: ModalResult, fine: ModalResult, options: AccuracyOptions, amplitudes: bool
) -> dict:
    """Match both sets and compare all requested quantities per frequency."""
    nf = len(base.frequency)
    okay = np.zeros(nf, bool)
    counts_equal = np.zeros(nf, bool)
    compared = np.zeros(nf, int)
    velocity = np.full(nf, np.nan)
    alpha_ratio = np.full(nf, np.nan)
    alpha_abs = np.full(nf, np.nan)
    amplitude = np.full(nf, np.nan)
    kb, kf = base.complex_wavenumber, fine.complex_wavenumber
    for i in range(nf):
        if (base.tracking_ok is not None and not base.tracking_ok[i].all()) or (
            fine.tracking_ok is not None and not fine.tracking_ok[i].all()
        ):
            continue
        ib, jf = np.flatnonzero(np.isfinite(kb[i])), np.flatnonzero(np.isfinite(kf[i]))
        counts_equal[i] = len(ib) == len(jf)
        # An empty pair cannot certify the absence of unresolved cutoff modes.
        if not len(ib) or not counts_equal[i]:
            continue
        a, b = kb[i, ib], kf[i, jf]
        distance = np.abs(a[:, None] - b[None, :]) / np.maximum(
            np.abs(a[:, None]), np.abs(b[None, :])
        )
        rr, cc = linear_sum_assignment(distance)
        if np.any(distance[rr, cc] > options.mode_match_rtol):
            continue
        ib, jf = ib[rr], jf[cc]
        a, b = a[rr], b[cc]
        compared[i] = len(ib)
        vb, vf = base.velocity[i, ib], fine.velocity[i, jf]
        velocity[i] = float(np.max(np.abs(vf - vb) / np.maximum(np.abs(vb), np.abs(vf))))
        da = np.abs(b.imag - a.imag)
        alpha_abs[i] = float(np.max(da))
        alpha_tol = options.attenuation_rtol * np.maximum(
            np.abs(a.imag), np.abs(b.imag)
        ) + options.attenuation_atol_over_k * np.maximum(np.abs(a.real), np.abs(b.real))
        alpha_ratio[i] = float(np.max(da / alpha_tol))
        amp_error = 0.0
        amp_ok = True
        if amplitudes:
            for sensor in base.amplitude:
                if sensor == "p" and base.profile.water is None:
                    continue
                ab, af = base.amplitude[sensor][i, ib], fine.amplitude[sensor][i, jf]
                if not (np.isfinite(ab).all() and np.isfinite(af).all()):
                    amp_ok = False
                    break
                scale = np.maximum(np.abs(ab), np.abs(af))
                peak = float(scale.max())
                significant = (
                    scale > options.amplitude_floor * peak
                    if peak > 0
                    else np.zeros(len(scale), bool)
                )
                if significant.any():
                    amp_error = max(
                        amp_error,
                        float(
                            np.max(np.abs(af[significant] - ab[significant]) / scale[significant])
                        ),
                    )
            amplitude[i] = amp_error if amp_ok else np.inf
        range_ok = (
            options.max_distance is None
            or alpha_abs[i] * options.max_distance <= options.log_amplitude_tol
        )
        okay[i] = (
            velocity[i] <= options.velocity_rtol
            and alpha_ratio[i] <= 1
            and amp_ok
            and (not amplitudes or amp_error <= options.amplitude_rtol)
            and range_ok
        )
    return {
        "frequency_ok": okay,
        "counts_equal": counts_equal,
        "compared": compared,
        "max_relative_velocity": velocity,
        "max_attenuation_tolerance_ratio": alpha_ratio,
        "max_absolute_attenuation": alpha_abs,
        "max_relative_amplitude": amplitude,
    }


def _pml_depth(mesh: MeshOptions) -> float:
    return (
        mesh.pml_first_length
        * np.expm1(mesh.n_pml * np.log(mesh.pml_growth))
        / (mesh.pml_growth - 1)
    )


def _pml_count(depth: float, first: float, growth: float) -> int:
    return max(1, int(np.ceil(np.log1p(depth * (growth - 1) / first) / np.log(growth))))


def _variants(mesh: MeshOptions, water: bool) -> dict[str, MeshOptions]:
    wpw = mesh.water_elements_per_wavelength
    depth = _pml_depth(mesh)
    first = 0.5 * mesh.pml_first_length
    growth = 1.0 + 0.5 * (mesh.pml_growth - 1.0)
    variants = {
        # A wavelength-based cap alone leaves thin layers unchanged. Increase
        # the minimum number in *each* finite layer, including thin layers
        # embedded in an otherwise well-resolved profile.
        "solid": replace(
            mesh,
            elements_per_wavelength=1.5 * mesh.elements_per_wavelength,
            min_elements_per_layer=(3 * mesh.min_elements_per_layer + 1) // 2,
        ),
        "halfspace_first": replace(
            mesh, pml_first_length=first, n_pml=_pml_count(depth, first, mesh.pml_growth)
        ),
        "halfspace_growth": replace(
            mesh, pml_growth=growth, n_pml=_pml_count(depth, mesh.pml_first_length, growth)
        ),
        "halfspace_depth": replace(mesh, n_pml=mesh.n_pml + 4),
    }
    if water:
        variants["water"] = replace(
            mesh,
            water_elements_per_wavelength=2.0 * wpw,
            min_water_elements=2 * mesh.min_water_elements,
        )
    return variants


def _combine(mesh: MeshOptions, names, variants) -> MeshOptions:
    changes = {}
    depth = _pml_depth(mesh)
    for name in names:
        other = variants[name]
        if name == "solid":
            changes["elements_per_wavelength"] = other.elements_per_wavelength
            changes["min_elements_per_layer"] = other.min_elements_per_layer
        elif name == "water":
            changes["water_elements_per_wavelength"] = other.water_elements_per_wavelength
            changes["min_water_elements"] = other.min_water_elements
        elif name == "halfspace_first":
            changes["pml_first_length"] = other.pml_first_length
        elif name == "halfspace_growth":
            changes["pml_growth"] = other.pml_growth
        if name.startswith("halfspace_"):
            depth = max(depth, _pml_depth(other))
    first = changes.get("pml_first_length", mesh.pml_first_length)
    growth = changes.get("pml_growth", mesh.pml_growth)
    changes["n_pml"] = _pml_count(depth, first, growth)
    return replace(mesh, **changes)


def _trial_record(result):
    """Save a snapshot in the frequency order of this band, including retries."""
    fields = (
        "n_failed",
        "near_real_discarded",
        "solver_used",
        "max_damping_used",
        "coupling_ratio",
        "roundoff_gap_ratio",
        "reduced_used",
        "reduced_fallback_reason",
        "sparse_used",
        "sparse_fallback",
        "sparse_fallback_reason",
        "sparse_stages",
    )
    return {
        "settings": result.run_metadata["settings"].copy(),
        "n_dof": result.n_dof,
        **{key: result.diagnostics[key].copy() for key in fields if key in result.diagnostics},
    }


def _compute_band(
    profile: SeabedProfile,
    frequencies: Iterable[float],
    *,
    accuracy: AccuracyOptions = AccuracyOptions(),
    mesh: Optional[MeshOptions] = None,
    amplitudes: bool = True,
    damping: float = 0.0,
    n_jobs: int = 1,
    strict: bool = True,
    reference_cache=None,
    source_direction="vertical",
    work=None,
    damped_solver="dense",
) -> ModalResult:
    """Resolve one frequency band using shared global work/control state."""
    f = _check_frequencies(frequencies)
    if mesh is None:
        # Starting half-space mesh kept at the 0.1.9 growth/count: the controller
        # refines it where needed, and the 0.1.10 low-level default only added
        # cost here (same certified results, 14-29% less CPU on three profiles).
        mesh = MeshOptions(
            pml_first_length=0.05 * profile.vs_min / float(f.max()),
            pml_growth=accuracy.initial_pml_growth,
            n_pml=accuracy.initial_n_pml,
        )
    limit = min(accuracy.max_dof, mesh.max_dof) if mesh.max_dof is not None else accuracy.max_dof
    mesh = replace(
        mesh,
        max_dof=limit,
        water_elements_per_wavelength=(
            mesh.water_elements_per_wavelength or mesh.elements_per_wavelength
        ),
    )
    cache = {}
    work = [0] if work is None else work
    calls = 0
    history = []
    solve_history = []
    last = None
    latest = {}
    converged = np.zeros(len(f), bool)
    reason = "accuracy targets were not reached before the refinement limit"

    def solve(opt, *, confirm=False):
        nonlocal calls, last
        # Accelerated trials are provisional. Always solve the combined refinement
        # with the complete dense spectrum, even if this mesh has been tried.
        solver = "dense" if confirm or profile.max_damping(damping) == 0 else damped_solver
        key = (opt, solver)
        if key in cache:
            return cache[key]
        if work[0] >= accuracy.max_solver_calls:
            raise _WorkLimit("automatic solver-call budget exhausted")
        checkpoint("accuracy_solve_started", solver_calls=work[0], mesh=asdict(opt))
        reference = None
        if reference_cache is not None and profile.max_damping(damping) > 0:
            reference = reference_cache.get_or_build(
                profile, f, opt, damping=damping, n_jobs=n_jobs
            )
        calls += 1
        work[0] += 1
        result = compute_modes(
            profile,
            f,
            warn_weak_decay=False,
            damped_solver=solver,
            mesh=opt,
            amplitudes=amplitudes,
            source_direction=source_direction,
            damping=damping,
            n_jobs=n_jobs,
            strict=False,
            reference=reference,
        )
        solve_history.append(_trial_record(result))
        if result.diagnostics["n_failed"].any() and work[0] < accuracy.max_solver_calls:
            calls += 1
            work[0] += 1
            result = compute_modes(
                profile,
                f,
                warn_weak_decay=False,
                damped_solver="dense",
                mesh=opt,
                amplitudes=amplitudes,
                source_direction=source_direction,
                damping=damping,
                n_jobs=n_jobs,
                strict=False,
                continuation_min_step=1.0 / 65536,
                continuation_max_solves=512,
                reference=reference,
            )
            solve_history.append(_trial_record(result))
        cache[key] = result
        last = result
        checkpoint("accuracy_solve_finished", solver_calls=work[0], n_dof=result.n_dof)
        return result

    try:
        base = solve(mesh)
        for iteration in range(accuracy.max_refinements):
            checkpoint("accuracy_refinement", iteration=iteration, solver_calls=work[0])
            choices = _variants(mesh, profile.water is not None)
            failed = []
            latest = {}
            for control, candidate in choices.items():
                fine = solve(candidate)
                check = _compare_modes(base, fine, accuracy, amplitudes)
                latest[control] = check
                history.append(
                    dict(iteration=iteration, control=control, mesh=asdict(candidate), **check)
                )
                if not check["frequency_ok"].all():
                    failed.append(control)
            if not failed:
                confirm_mesh = _combine(mesh, choices, choices)
                final = solve(confirm_mesh, confirm=True)
                check = _compare_modes(base, final, accuracy, amplitudes)
                latest["combined"] = check
                history.append(
                    dict(
                        iteration=iteration, control="combined", mesh=asdict(confirm_mesh), **check
                    )
                )
                converged = check["frequency_ok"].copy()
                if converged.all():
                    last = final
                    reason = "all independent and combined refinement checks passed"
                    break
                failed = list(choices)
            else:
                # Per-frequency certification also needs the combined check.
                converged[:] = False
            if iteration + 1 == accuracy.max_refinements:
                reason = "refinement limit reached; unresolved controls: " + ", ".join(failed)
                last = base
                break
            mesh = _combine(mesh, failed, choices)
            base = solve(mesh)
        else:
            converged[:] = False
    except CalculationInterrupted as error:
        if last is not None:
            last.diagnostics = dict(last.diagnostics)
            last.diagnostics["accuracy"] = {
                "converged": False,
                "frequency_converged": np.zeros(len(f), bool),
                "reason": str(error),
                "solver_calls": calls,
                "tolerances": asdict(accuracy),
                "history": history,
                "last_comparisons": latest,
                "amplitudes_checked": amplitudes,
                "solve_history": solve_history,
            }
        error.result = last
        raise
    except (MeshLimitError, _WorkLimit, np.linalg.LinAlgError, FloatingPointError) as error:
        reason = str(error)
        converged[:] = False
    success = bool(converged.all())
    if last is not None:
        last.diagnostics = dict(last.diagnostics)
        last.diagnostics["accuracy"] = {
            "converged": success,
            "frequency_converged": converged,
            "reason": reason,
            "solver_calls": calls,
            "tolerances": asdict(accuracy),
            "history": history,
            "last_comparisons": latest,
            "amplitudes_checked": amplitudes,
            "solve_history": solve_history,
            "final_mesh": asdict(last.diagnostics["mesh"]),
            "elastic_speed_upper_bound": (
                last.diagnostics["effective_vmax_by_frequency"].copy()
                if profile.frequency_dependent
                else profile.halfspace.vs * (1 - 1e-8)
            ),
            "cutoff_relative_guard": 1e-8,
        }
    if not success and (strict or last is None):
        raise AccuracyError("Automatic accuracy was not established: " + reason, last)
    return last


def _frequency_bands(f, ratio):
    unique = np.unique(f)
    if ratio is None:
        return [unique]
    bands = []
    start = 0
    for j in range(1, len(unique)):
        if unique[j] / unique[start] > ratio:
            bands.append(unique[start:j])
            start = j
    bands.append(unique[start:])
    return bands


def _merge_bands(
    profile,
    f,
    parts,
    accuracy,
    amplitudes,
    damping,
    requested_mesh,
    n_jobs,
    work,
    reference_cache,
    interrupted=None,
    reason_override=None,
    damped_solver="dense",
    strict=True,
):
    if not parts:
        return None
    nm = max(r.velocity.shape[1] for _, r in parts)
    vel = np.full((len(f), nm), np.nan)
    att = vel.copy()
    rank = vel.copy()
    trk = np.zeros((len(f), nm), bool)
    amp = {s: vel.copy() for s in parts[0][1].amplitude}
    integer_fields = (
        "eig_solves",
        "ramp_reuses",
        "rejected_steps",
        "n_elastic",
        "n_failed",
        "near_real_discarded",
        "sparse_used",
        "sparse_fallback",
        "sparse_stages",
        "reduced_used",
    )
    diag = {name: np.full(len(f), -1, int) for name in (*integer_fields, "n_dof_by_frequency")}
    diag["solver_used"] = np.full(len(f), "", dtype="U7")
    for key in ("max_damping_used", "coupling_ratio", "roundoff_gap_ratio"):
        diag[key] = np.full(len(f), np.nan)
    diag["reduced_fallback_reason"] = np.full(len(f), "", dtype="U40")
    diag["sparse_fallback_reason"] = np.full(len(f), "", dtype="U40")
    diag["max_ratio"] = np.full(len(f), np.nan)
    diag["effective_vmax_by_frequency"] = np.full(len(f), np.nan)
    okay = np.zeros(len(f), bool)
    band_index = np.full(len(f), -1, int)
    records = []
    history = []
    latest = {}
    for band_id, (_, r) in enumerate(parts):
        ac = r.diagnostics["accuracy"]
        rows = np.flatnonzero(np.isin(f, r.frequency))
        lookup = {float(x): i for i, x in enumerate(r.frequency)}
        src = np.array([lookup[float(f[i])] for i in rows])
        n = r.velocity.shape[1]
        vel[rows, :n] = r.velocity[src]
        att[rows, :n] = r.attenuation[src]
        rank[rows, :n] = r.elastic_rank[src]
        trk[rows, :] = True
        trk[rows, :n] = r.tracking_ok[src]
        for sensor in amp:
            amp[sensor][rows, :n] = r.amplitude[sensor][src]
        for name in (
            *integer_fields,
            "max_ratio",
            "sparse_fallback_reason",
            "solver_used",
            "max_damping_used",
            "coupling_ratio",
            "roundoff_gap_ratio",
            "reduced_fallback_reason",
        ):
            diag[name][rows] = r.diagnostics[name][src]
        sizes = r.diagnostics.get("n_dof_by_frequency")
        diag["n_dof_by_frequency"][rows] = r.n_dof if sizes is None else sizes[src]
        diag["effective_vmax_by_frequency"][rows] = r.diagnostics["effective_vmax_by_frequency"][
            src
        ]
        okay[rows] = ac["frequency_converged"][src]
        band_index[rows] = band_id
        records.append(dict(frequencies=r.frequency.copy(), input_indices=rows, **ac))
        history.extend(dict(band=band_id, **item) for item in ac.get("history", []))
        for name, comparison in ac.get("last_comparisons", {}).items():
            merged = latest.setdefault(name, {})
            for field, values in comparison.items():
                values = np.asarray(values)
                if field not in merged:
                    fill = (
                        False
                        if values.dtype.kind == "b"
                        else (0 if values.dtype.kind in "iu" else np.nan)
                    )
                    merged[field] = np.full(len(f), fill, dtype=values.dtype)
                merged[field][rows] = values[src]
    complete = bool(okay.all()) and interrupted is None
    reason = (
        "all frequency bands passed independent and combined refinement checks"
        if complete
        else (
            str(interrupted)
            if interrupted is not None
            else "; ".join(dict.fromkeys(x["reason"] for x in records if not x["converged"]))
        )
    )
    if reason_override is not None:
        reason = reason_override
    diag["n_dof"] = max(r.n_dof for _, r in parts)
    diag["mesh"] = parts[0][1].diagnostics["mesh"] if len(parts) == 1 else None
    diag["accuracy"] = {
        "converged": complete,
        "frequency_converged": okay,
        "reason": reason,
        "solver_calls": work[0],
        "tolerances": asdict(accuracy),
        "amplitudes_checked": amplitudes,
        "bands": records,
        "band_index": band_index,
        "history": history,
        "last_comparisons": latest,
        "final_mesh": records[0].get("final_mesh") if len(parts) == 1 else None,
        "elastic_speed_upper_bound": (
            diag["effective_vmax_by_frequency"].copy()
            if profile.frequency_dependent
            else profile.halfspace.vs * (1 - 1e-8)
        ),
        "cutoff_relative_guard": 1e-8,
    }
    metadata = build_run_metadata(
        profile,
        "compute_modes_auto",
        damped_solver=damped_solver,
        damping=float(damping),
        source_direction=parts[0][1].source_direction,
        vmax=None,
        effective_vmax_by_frequency=diag["effective_vmax_by_frequency"].tolist(),
        accuracy=asdict(accuracy),
        requested_mesh=requested_mesh,
        amplitudes=bool(amplitudes),
        n_jobs=int(n_jobs),
        strict=bool(strict),
        frequency_bands=[x["frequencies"] for x in records],
        elastic_cache=reference_cache.stats(),
        status="interrupted"
        if interrupted is not None
        else ("verified" if complete else "unverified"),
    )
    return ModalResult(f.copy(), vel, amp, profile, diag["n_dof"], att, trk, rank, diag, metadata)


@controlled
def compute_modes_auto(
    profile: SeabedProfile,
    frequencies: Iterable[float],
    *,
    accuracy: AccuracyOptions = AccuracyOptions(),
    mesh: Optional[MeshOptions] = None,
    amplitudes: bool = True,
    damping: float = 0.0,
    n_jobs: int = 1,
    strict: bool = True,
    cache: Optional[ElasticReferenceCache] = None,
    control=None,
    source_direction: str = "vertical",
    damped_solver: str = "auto",
) -> ModalResult:
    """Calculate trapped P-SV modes with independent and combined mesh checks.

    Parameters
    ----------
    damped_solver : {"auto", "dense", "sparse", "reduced"}, optional
        Default "auto" screens preliminary damped trials using conditioning,
        coupling and spectral separation at each frequency. Explicit "reduced"
        requests it for all damped trials. In sparse mode, preliminary trials
        use local corrections. Every accepted band ends with a dense combined
        refinement. See diagnostics["accuracy"]["bands"][i]["solve_history"]
        for the solver, discarded roots and fallbacks at each trial.
    source_direction : {'vertical', 'radial'}, optional
        Unit point force normal to the surface (default) or inline along +x.
        Changes excitation coefficients and predominant picks only. These
        P-SV modes exclude SH and full finite-offset interference.
    profile : SeabedProfile
        Isotropic layered solids, with optional inviscid water; depth z is
        positive downward from the seabed/free surface.
    frequencies : array_like, shape (nf,)
        Positive finite frequencies f in Hz. Omega=2*pi*f is angular frequency
        in rad/s. Input order and repeated frequencies are preserved.
    accuracy : AccuracyOptions, optional
        Default: AccuracyOptions().
        Targets for speed, attenuation and coefficients, plus work limits.
        Agreement supports empirical convergence, not completeness or soil-
        parameter certainty.
    mesh : MeshOptions or None, optional
        Default: None.
        Initial mesh before refinement; None chooses band-dependent defaults.
        This is not a fixed final mesh.
    amplitudes : bool, optional
        Default: True.
        True computes all supported sensor coefficients in the shared solve;
        False skips target eigenvectors/coefficient comparisons.
    damping : float, optional
        Default: 0.0.
        Nonnegative dimensionless fallback D for materials without explicit
        dp/ds. Per-material P/S ratios override it. Modal solvers default to 0;
        synthesis requires explicit ratios or a scalar for unspecified solids.
        Use zero for elastic material.
    n_jobs : int, optional
        Default: 1.
        Positive number of frequency worker threads. Use one BLAS thread per
        worker to avoid excessive threading.
    strict : bool, optional
        Default: True.
        True raises on unresolved numerical failures; False returns explicit
        failed slots/diagnostics. A returned partial result is not a passed
        accuracy check.
    cache : ElasticReferenceCache or None, optional
        Default: None.
        Reusable in-memory elastic references, with compatibility checks.
    control : RunControl or None, optional
        Default: None.
        Optional progress, cancellation and cooperative time limit; None adds no
        external control.

    Returns
    -------
    ModalResult
        Mode arrays and diagnostics.accuracy. With strict=True, failed checks raise AccuracyError carrying the latest unverified approximation.

    Notes
    -----
    Calculate trapped modes and require empirical discretization agreement.

    Independent solid, water and half-space checks plus a combined refinement
    must pass. Solid and water trials also increase the minimum number of
    elements across each finite layer to challenge single-element models.
    Failure raises AccuracyError with an unverified approximation when available.
    With strict=False the approximation carries explicit flags.
    Agreement is evidence of convergence, not proof of mode completeness.
    Empty mode sets cannot certify physical absence. Physics remains isotropic
    elastic/viscoelastic layered solids, optional lossless water, and trapped
    elastic modes continued into damping; no leaky modes or poroelasticity.

    Frequencies are grouped into bands whose max/min is at most
    accuracy.frequency_band_ratio (default 2; None disables grouping). Each
    band has its own mesh; output preserves input order and duplicates.
    max_solver_calls is a GLOBAL budget across all bands and retries. A supplied
    ElasticReferenceCache reuses elastic work in subsequent damping-only runs.
    RunControl adds progress, cooperative cancellation and a global deadline.
    An interruption carries completed bands and the latest approximation where
    available; unresolved frequencies remain NaN and unverified.
    """
    from .tlm import _check_psv_source

    _check_psv_source(source_direction)
    if damped_solver not in ("auto", "dense", "sparse", "reduced"):
        raise ValueError("damped_solver must be auto, dense, sparse or reduced")
    f = _check_frequencies(frequencies)
    if (
        mesh is not None
        and mesh.design_frequency_hz is not None
        and f.max() > mesh.design_frequency_hz
    ):
        raise ValueError("design_frequency_hz must cover every requested frequency")
    if not isinstance(accuracy, AccuracyOptions):
        raise TypeError("accuracy must be AccuracyOptions")
    damping = _damping_ratio(damping)
    strict = _boolean(strict, "strict")
    amplitudes = _boolean(amplitudes, "amplitudes")
    if (
        isinstance(n_jobs, (bool, np.bool_))
        or not isinstance(n_jobs, (int, np.integer))
        or n_jobs < 1
    ):
        raise ValueError("n_jobs must be a positive integer")
    if cache is not None and not isinstance(cache, ElasticReferenceCache):
        raise TypeError("cache must be ElasticReferenceCache or None")
    reference_cache = cache if cache is not None else ElasticReferenceCache()
    bands = _frequency_bands(f, accuracy.frequency_band_ratio)
    parts = []
    work = [0]
    try:
        for i, band in enumerate(bands):
            checkpoint("band_started", band=i, bands=len(bands), frequencies=band.tolist())
            try:
                result = _compute_band(
                    profile,
                    band,
                    accuracy=accuracy,
                    mesh=mesh,
                    amplitudes=amplitudes,
                    source_direction=source_direction,
                    damping=damping,
                    n_jobs=n_jobs,
                    strict=False,
                    reference_cache=reference_cache,
                    work=work,
                    damped_solver=damped_solver,
                )
            except AccuracyError as error:
                if error.result is not None:
                    parts.append((band, error.result))
                merged = _merge_bands(
                    profile,
                    f,
                    parts,
                    accuracy,
                    amplitudes,
                    damping,
                    mesh,
                    n_jobs,
                    work,
                    reference_cache,
                    reason_override=str(error),
                    damped_solver=damped_solver,
                    strict=strict,
                )
                if not strict and merged is not None:
                    return merged
                raise AccuracyError(str(error), merged) from error
            except CalculationInterrupted as error:
                if error.result is not None:
                    parts.append((band, error.result))
                raise
            parts.append((band, result))
            checkpoint(
                "band_finished",
                band=i,
                bands=len(bands),
                converged=result.diagnostics["accuracy"]["converged"],
            )
            if not result.diagnostics["accuracy"]["converged"] and strict:
                merged = _merge_bands(
                    profile,
                    f,
                    parts,
                    accuracy,
                    amplitudes,
                    damping,
                    mesh,
                    n_jobs,
                    work,
                    reference_cache,
                    damped_solver=damped_solver,
                    strict=strict,
                )
                raise AccuracyError(
                    "Automatic accuracy was not established: "
                    + merged.diagnostics["accuracy"]["reason"],
                    merged,
                )
    except CalculationInterrupted as error:
        error.result = _merge_bands(
            profile,
            f,
            parts,
            accuracy,
            amplitudes,
            damping,
            mesh,
            n_jobs,
            work,
            reference_cache,
            interrupted=error,
            damped_solver=damped_solver,
            strict=strict,
        )
        raise
    merged = _merge_bands(
        profile,
        f,
        parts,
        accuracy,
        amplitudes,
        damping,
        mesh,
        n_jobs,
        work,
        reference_cache,
        damped_solver=damped_solver,
        strict=strict,
    )
    if strict and not merged.diagnostics["accuracy"]["converged"]:
        raise AccuracyError(
            "Automatic accuracy was not established: " + merged.diagnostics["accuracy"]["reason"],
            merged,
        )
    return merged
