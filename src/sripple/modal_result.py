# SPDX-License-Identifier: GPL-3.0-or-later
"""Modal result storage, diagnostics and receiver observables."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from numbers import Real
from typing import Optional

import numpy as np

from .profile import SeabedProfile, _positive_scalar, _real_scalar, complex_moduli


def _positive_gauge_length(length):
    """Validate one inline gauge length in metres. None is handled by the caller."""
    if isinstance(length, (bool, np.bool_)) or not isinstance(length, Real):
        raise ValueError("gauge_length must be a positive finite scalar in metres")
    try:
        value = float(length)
    except OverflowError as error:
        raise ValueError("gauge_length is outside the supported range") from error
    if not np.isfinite(value) or value <= 0:
        raise ValueError("gauge_length must be a positive finite scalar in metres")
    return value


@dataclass
class ModalResult:
    """Modal dispersion and solid-surface amplitudes on a frequency grid.

    ``velocity[i, m]`` is the phase velocity (m/s) of mode column m at
    ``frequency[i]`` (NaN where fewer modes exist). Column m is the m-th slowest
    *elastic* mode at that frequency; with damping, column m holds that mode's
    viscoelastic continuation, so damped velocities are not necessarily sorted
    (high-loss branches can cross). A column is a per-frequency rank, not a
    branch identity across frequencies. ``tracking_ok[i, m]`` is False where a
    damped continuation could not be resolved (the slot is then NaN, not
    removed). ``amplitude[s][i, m]`` is
    the Hankel-coefficient amplitude for sensor ``s`` (see module docstring)
    for the chosen surface point force. Sensors: ``uz`` vertical and
    ``ux`` outward radial displacement, ``p`` seabed pressure (NaN without water),
    ``exx`` ideal point inline strain (k * ux; see ``sensor_amplitude`` for a
    finite DAS gauge length).
    """

    frequency: np.ndarray
    velocity: np.ndarray
    amplitude: dict[str, np.ndarray]
    profile: SeabedProfile
    n_dof: int = 0
    attenuation: Optional[np.ndarray] = None  #: alpha = Im k (Np/m); zeros for an elastic profile
    tracking_ok: Optional[np.ndarray] = (
        None  #: False only where an elastic mode's damped continuation failed
    )
    elastic_rank: Optional[np.ndarray] = (
        None  #: elastic velocity rank of each slot (NaN where empty)
    )
    diagnostics: Optional[dict] = None  #: per-frequency solver diagnostics (see compute_modes)
    run_metadata: dict = field(default_factory=dict)

    @property
    def source_direction(self):
        """Force used for excitation coefficients. Archives before 0.4.5 used vertical."""
        return (self.run_metadata or {}).get("settings", {}).get("source_direction", "vertical")

    def sorted_by_velocity(self) -> "ModalResult":
        """Copy with the columns of every output permuted, per frequency, into
        ascending damped phase velocity (empty slots last). ``elastic_rank``
        keeps each slot's elastic rank, so the permutation can be undone."""
        nf, nm = self.velocity.shape
        key = np.where(np.isfinite(self.velocity), self.velocity, np.inf)
        perm = np.argsort(key, axis=1, kind="stable")
        take = lambda a: None if a is None else np.take_along_axis(a, perm, axis=1)
        rank = (
            self.elastic_rank
            if self.elastic_rank is not None
            else np.broadcast_to(np.arange(nm, dtype=float), (nf, nm))
        )
        diagnostics = copy.deepcopy(self.diagnostics)
        if diagnostics and "branch_tracking" in diagnostics:
            tracked = diagnostics["branch_tracking"]
            tracked["branch_id"] = take(tracked["branch_id"])
        return ModalResult(
            self.frequency.copy(),
            take(self.velocity),
            {s: take(a) for s, a in self.amplitude.items()},
            self.profile,
            self.n_dof,
            take(self.attenuation),
            take(self.tracking_ok),
            take(np.asarray(rank)),
            diagnostics,
            copy.deepcopy(self.run_metadata),
        )

    def save(self, path, *, overwrite=False):
        """Save numeric arrays and full run records without pickle."""
        from .result_io import save_result

        save_result(self, path, overwrite=overwrite)

    def predominant_confidence(
        self, sensor="uz", gauge_length=None, relative_tolerance=None, exclude=None
    ):
        """Numerical separation of the two strongest computed coefficients.

        This is not a probability or physical-parameter uncertainty. The
        assumed symmetric amplitude bounds must not overlap for a reliable
        winner. The winner and runner-up indices are columns in the
        current ordering, as in predominant(). Automatic results supply
        their amplitude target. Low-level results require an explicit
        relative_tolerance. Failed tracking or
        unchecked automatic frequencies cannot produce a reliable winner.
        """
        accuracy = (self.diagnostics or {}).get("accuracy")
        if relative_tolerance is None:
            if gauge_length is not None:
                raise ValueError(
                    "Supply relative_tolerance for finite-gauge amplitudes; automatic checks cover point sensors"
                )
            if not accuracy or not accuracy.get("amplitudes_checked", False):
                raise ValueError(
                    "Supply relative_tolerance for results without automatic amplitude checks"
                )
            relative_tolerance = accuracy["tolerances"]["amplitude_rtol"]
        relative_tolerance = _real_scalar(relative_tolerance, "relative_tolerance")
        if not 0 <= relative_tolerance < 1:
            raise ValueError("relative_tolerance must be finite and in [0,1)")
        a = self.sensor_amplitude(sensor, gauge_length)
        nf = len(self.frequency)
        excluded = (
            np.zeros(self.velocity.shape, bool) if exclude is None else self._exclusion(exclude)
        )
        velocity = np.full(nf, np.nan)
        winner = np.full(nf, np.nan)
        runner = np.full(nf, np.nan)
        ratio = np.full(nf, np.nan)
        near_tie = np.zeros(nf, bool)
        reliable = np.zeros(nf, bool)
        for i in range(nf):
            valid = np.flatnonzero(
                np.isfinite(a[i]) & (a[i] > 0) & np.isfinite(self.velocity[i]) & ~excluded[i]
            )
            if not len(valid):
                continue
            order = valid[np.argsort(-a[i, valid], kind="stable")]
            j = order[0]
            winner[i] = j
            velocity[i] = self.velocity[i, j]
            if len(order) > 1:
                runner[i] = order[1]
                ratio[i] = a[i, order[1]] / a[i, j]
                near_tie[i] = ratio[i] >= (1 - relative_tolerance) / (1 + relative_tolerance)
            tracked = self.tracking_ok is None or self.tracking_ok[i].all()
            checked = accuracy is None or bool(accuracy["frequency_converged"][i])
            reliable[i] = tracked and checked and not near_tie[i]
        return {
            "velocity": velocity,
            "mode_index": winner,
            "runner_up_index": runner,
            "runner_up_ratio": ratio,
            "near_tie": near_tie,
            "reliable": reliable,
            "relative_tolerance": float(relative_tolerance),
            "interpretation": "numerical amplitude separation among computed modes",
        }

    def _exclusion(self, mask) -> np.ndarray:
        m = np.asarray(mask)
        if m.dtype != bool or m.shape != self.velocity.shape:
            raise ValueError("exclude must be a boolean array shaped like velocity")
        return m

    @property
    def cutoff_gap(self) -> np.ndarray:
        """1 - velocity / halfspace.vs per slot (NaN where empty). Small or
        negative values mark modes close to or beyond the half-space shear
        cutoff, where the PMDL discretization error is largest."""
        if self.profile.frequency_dependent:
            speeds = self._halfspace_reference_speeds()
            return 1.0 - self.velocity / speeds[:, None]
        return 1.0 - self.velocity / self.profile.halfspace.vs

    @property
    def above_cutoff(self) -> np.ndarray:
        """True where a mode's (damped) phase velocity is at or above the
        elastic half-space Vs. A warning metric, not a validity test: damped
        modes can legitimately travel faster than the elastic Vs (for example
        the exact Rayleigh pole of a homogeneous half-space with Dp = Ds =
        0.35, Vs = 200 m/s, has phase speed 216.05 m/s and is reproduced to
        about 1e-9). Use ``halfspace_decay_ratio`` and ``convergence_check``
        to judge such modes."""
        with np.errstate(invalid="ignore"):
            cutoff = (
                self._halfspace_reference_speeds()[:, None]
                if self.profile.frequency_dependent
                else self.profile.halfspace.vs
            )
            return np.isfinite(self.velocity) & (self.velocity >= cutoff)

    def _halfspace_reference_speeds(self):
        settings = (self.run_metadata or {}).get("settings", {})
        damping = float(settings.get("damping", 0.0) or 0.0)
        return np.array(
            [self.profile.at_frequency(fi, damping).halfspace.vs for fi in self.frequency]
        )

    @property
    def halfspace_decay_ratio(self) -> np.ndarray:
        """Re(nu_s) / |nu_s| per slot, with nu_s = sqrt(k^2 - w^2 rho / mu*)
        the vertical shear wavenumber of the half-space (Re >= 0 branch) and
        mu* from ``profile.complex_moduli``. 1 means a purely decaying
        (evanescent) shear field below the seabed stack, 0 a purely
        propagating one. It describes decay relative to vertical oscillation, not an absolute
        decay length or proof of trapping.
        In the 0.1.10 calibration (25 slots within 2% of the half-space Vs or
        above it, six profiles, default mesh vs a 0.0625 m reference), every
        slot with a relative attenuation error above 1e-4 had a ratio of 0.59
        or less, and slots above 0.65 had errors of 3.5e-5 or less; between
        those values accurate and less accurate slots overlap. A heuristic
        screen from a small calibration, not a guarantee."""
        settings = (
            (self.run_metadata or {}).get("settings", {})
            if isinstance(self.run_metadata, dict)
            else {}
        )
        damping = float(settings.get("damping", 0.0) or 0.0)
        hs = self.profile.halfspace
        if self.profile.frequency_dependent:
            mu = np.array(
                [
                    complex_moduli(self.profile.at_frequency(fi, damping).halfspace, damping)[1]
                    for fi in self.frequency
                ]
            )[:, None]
        else:
            _, mu = complex_moduli(hs, damping)
        w = 2 * np.pi * self.frequency[:, None]
        k = self.complex_wavenumber
        with np.errstate(invalid="ignore", divide="ignore"):
            nu = np.sqrt(
                k * k
                - w * w * hs.density / (mu if self.profile.frequency_dependent else complex(mu))
                + 0j
            )
            nu = np.where(nu.real < 0, -nu, nu)
            out = nu.real / np.abs(nu)
        return np.where(np.isfinite(self.velocity), out, np.nan)

    def weakly_decaying(self, threshold: float = 0.65) -> np.ndarray:
        """True where ``halfspace_decay_ratio`` is below ``threshold``
        (default 0.65, see that property for its calibration). Flagged modes
        should be confirmed with ``convergence_check`` or excluded."""
        threshold = _positive_scalar(threshold, "threshold")
        if threshold > 1:
            raise ValueError("threshold must be in (0, 1]")
        r = self.halfspace_decay_ratio
        with np.errstate(invalid="ignore"):
            return np.isfinite(r) & (r < threshold)

    def near_cutoff(self, band: float = 0.01) -> np.ndarray:
        """True where 0 < cutoff_gap <= band (modes admitted from 0.1.8 on
        that the 0.1.7 search band, vmax = halfspace.vs - 1 m/s, could
        exclude), plus all ``above_cutoff`` slots. A diagnostic for comparing
        with 0.1.7 results, not an accuracy test."""
        band = _positive_scalar(band, "band")
        g = self.cutoff_gap
        with np.errstate(invalid="ignore"):
            return np.isfinite(g) & (g <= band)

    @property
    def complex_wavenumber(self) -> np.ndarray:
        """k = k_r + i alpha (1/m)."""
        att = np.zeros_like(self.velocity) if self.attenuation is None else self.attenuation
        return self.wavenumber + 1j * att

    @property
    def modal_damping(self) -> np.ndarray:
        """Modal damping ratio D_R = alpha / k_r (dimensionless), with k_r the
        real wavenumber w / velocity."""
        att = np.zeros_like(self.velocity) if self.attenuation is None else self.attenuation
        return att / self.wavenumber

    @property
    def wavenumber(self) -> np.ndarray:
        return 2 * np.pi * self.frequency[:, None] / self.velocity

    def sensor_amplitude(
        self, sensor: str = "uz", gauge_length: Optional[float] = None
    ) -> np.ndarray:
        """Return the magnitude of each sensor's modal Hankel coefficient.
        
        Parameters
        ----------
        sensor : {'uz', 'ux', 'p', 'exx'}, default 'uz'
            Vertical/radial displacement, seabed water pressure or inline strain.
            Coefficients use result.source_direction; dry pressure is NaN.
        gauge_length : float or None, optional
            Positive inline DAS gauge length L in metres, for exx only.
            None is point strain. Finite L multiplies the point coefficient by
            abs(sin(k*L/2)/(k*L/2)), including complex k for damping.
        
        Returns
        -------
        ndarray, shape (n_frequency,n_mode)
            Nonnegative coefficient magnitudes; empty/unresolved slots are NaN.
            These are not complete recorded amplitudes: cylindrical spreading
            and exp(-alpha*r) have not been applied. The ratio between modes of
            one sensor is the intended selection measure.
        
        Notes
        -----
        No interrogator pulse, coupling or arbitrary incidence angle is modelled.
        """
        if sensor not in self.amplitude:
            raise KeyError(f"sensor must be one of {list(self.amplitude)}")
        a = self.amplitude[sensor]
        if gauge_length is not None:
            if sensor != "exx":
                raise ValueError("gauge_length applies to the DAS sensor 'exx' only")
            gauge_length = _positive_gauge_length(gauge_length)
            # Hubbard et al. (2022), Eq. 11. Convert cycles/m to radians/m.
            # complex k: near a gauge notch the damped factor stays finite (inline plane-wave average)
            k = self.complex_wavenumber
            finite = np.isfinite(k)
            factor = np.full(k.shape, np.nan, dtype=float)
            factor[finite] = np.abs(np.sinc(k[finite] * gauge_length / (2 * np.pi)))
            a = a * factor
        return a

    def predominant(
        self,
        sensor: str = "uz",
        gauge_length: Optional[float] = None,
        exclude: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select the largest coefficient among computed modes of one sensor.
        
        Parameters
        ----------
        sensor : {'uz', 'ux', 'p', 'exx'}, default 'uz'
            Component used for ranking; see sensor_amplitude.
        gauge_length : float or None, optional
            Positive DAS length L in metres for exx only; None is point strain.
        exclude : bool ndarray or None, optional
            Same shape as velocity; True excludes that slot from selection.
            None includes all usable coefficients.
        
        Returns
        -------
        velocity : ndarray, shape (n_frequency,)
            Phase speed of the selected rank, m/s; NaN with no usable coefficient.
        mode_index : ndarray, shape (n_frequency,)
            Zero-based column in this result, NaN when absent. In the
            original ordering the column equals the local elastic rank.
            After sorted_by_velocity(), read elastic_rank[i, int(mode_index[i])]
            for a finite pick to recover the original rank.
        
        Notes
        -----
        Largest coefficient does not guarantee the strongest recorded arrival
        at every offset: attenuation, spreading and interference also matter.
        Near ties can switch selection under small numerical changes; inspect
        predominant_confidence when accuracy information is available.
        """
        amp = self.sensor_amplitude(sensor, gauge_length)
        if amp.shape[1] == 0:
            return np.full(len(self.frequency), np.nan), np.full(len(self.frequency), np.nan)
        a = np.where(np.isfinite(amp), amp, -np.inf)
        if exclude is not None:
            a = np.where(self._exclusion(exclude), -np.inf, a)
        # Bhaumik & Cox (2026), Eqs. 7-8 (METHODS.md), rank the dry vertical
        # response. SRipple applies the maximum to the chosen sensor coefficient.
        idx = np.argmax(a, axis=1)
        none = ~np.isfinite(a).any(axis=1)
        v = self.velocity[np.arange(len(idx)), idx]
        v[none] = np.nan
        idx = idx.astype(float)
        idx[none] = np.nan
        return v, idx

    def normalized_amplitude(
        self, sensor: str = "uz", gauge_length: Optional[float] = None
    ) -> np.ndarray:
        """Amplitudes divided by the per-frequency maximum."""
        a = self.sensor_amplitude(sensor, gauge_length)
        if a.shape[1] == 0:
            return a.copy()
        with np.errstate(invalid="ignore"):
            mx = np.max(np.where(np.isfinite(a), a, -np.inf), axis=1, keepdims=True)
        return a / np.where(np.isfinite(mx), mx, np.nan)
