# SPDX-License-Identifier: GPL-3.0-or-later
"""Seabed profile definitions (SI units throughout: m, m/s, kg/m^3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = ["DAMPING_MODELS", "Layer", "HalfSpace", "Water", "SeabedProfile", "complex_moduli", "complex_speeds",
           "dp_from_bulk_shear"]


DAMPING_MODELS = ("hysteretic", "kjartansson", "kelvin_voigt")


def _validate_model(model):
    if not isinstance(model, str) or model not in DAMPING_MODELS:
        raise ValueError("damping_model must be 'hysteretic', 'kjartansson' or 'kelvin_voigt'.")


def _check_damping(obj, name: str) -> None:
    """Per-material damping ratios.

    If only one of dp, ds is given, the other takes the same value (a
    convenience; equal ratios are always passive because vp > vs sqrt(4/3)).
    Both must be finite and lie in [0, 0.5). Passivity: with the hysteretic
    moduli M* = M (1 - 2 i dp) and mu* = mu (1 - 2 i ds), the bulk modulus
    K* = M* - 4 mu* / 3 dissipates energy under every strain field only if
    vp^2 dp - (4/3) vs^2 ds >= 0, i.e. dp >= (4/3) (vs/vp)^2 ds. This is
    nearly always satisfied in marine sediments (vp/vs >> 2) but can bind on
    land (vp/vs near 2)."""
    dp, ds = obj.dp, obj.ds
    if dp is None and ds is None:
        return
    if dp is None:
        dp = ds
    if ds is None:
        ds = dp
    # A Kelvin-Voigt loss ratio at a high evaluation frequency can exceed
    # the input bound, which applies only to the reference-frequency ratio.
    resolved = isinstance(obj, (_ResolvedLayer, _ResolvedHalfSpace))
    for v, lab in ((dp, "dp"), (ds, "ds")):
        if not (np.isfinite(float(v)) and 0 <= float(v) and (resolved or float(v) < .5)):
            raise ValueError(f"{name}: {lab}={v} must be finite and satisfy 0 <= {lab} < 0.5.")
    dp, ds = float(dp), float(ds)
    object.__setattr__(obj, "dp", dp)
    object.__setattr__(obj, "ds", ds)
    if isinstance(obj, (_PhaseLayer, _PhaseHalfSpace)):
        # Phase speeds do not determine the storage moduli without Q and f.
        # at_frequency constructs ordinary materials and enforces both bulk tests.
        return
    bulk = obj.vp ** 2 * dp - (4.0 / 3.0) * obj.vs ** 2 * ds
    if bulk < -1e-12 * obj.vp ** 2 * max(dp, ds, 1e-300):
        raise ValueError(f"{name}: dp={dp} and ds={ds} give negative bulk-modulus loss (not passive); "
                         f"need dp >= (4/3)(vs/vp)^2 ds = {(4.0 / 3.0) * (obj.vs / obj.vp) ** 2 * ds:.6g}.")


def complex_moduli(m, damping: float = 0.0):
    """Single material resolver shared by the exact and thin-layer solvers.

    Returns (M*, mu*) = (lambda* + 2 mu*, mu*) of a Layer or HalfSpace in the
    exp(-i w t) convention. Resolve a frequency-dependent profile first.
    A scalar supplies both missing ratios using the same modulus law as
    explicitly supplied values. Explicit zero always wins.
    """
    if isinstance(m, (_PhaseLayer, _PhaseHalfSpace, _KelvinLayer, _KelvinHalfSpace)):
        raise ValueError("Call profile.at_frequency(f) before computing material moduli.")
    if isinstance(damping, (bool, np.bool_)) or not np.isfinite(damping) or not 0 <= damping < .5:
        raise ValueError("damping must be a finite ratio in [0, 0.5).")
    dp, ds = (damping, damping) if m.ds is None else (m.dp, m.ds)
    P, S = m.density * m.vp**2, m.density * m.vs**2
    if dp == 0 and ds == 0:
        return P, S
    # Storage-modulus convention, Q^-1 = 2D. See DAMPING_MODELS.md.
    return P * (1 - 2j * dp), S * (1 - 2j * ds)


def complex_speeds(m, damping: float = 0.0):
    """(vp*, vs*) = sqrt(M*/rho), sqrt(mu*/rho) from ``complex_moduli``, on
    the root with positive real part (Im <= 0 for a lossy material)."""
    M, mu = complex_moduli(m, damping)
    if np.iscomplexobj(M) or np.iscomplexobj(mu):
        return np.sqrt(complex(M) / m.density), np.sqrt(complex(mu) / m.density)
    return m.vp, m.vs


def dp_from_bulk_shear(vp: float, vs: float, dk: float, ds: float) -> float:
    """P-wave damping ratio of the hysteretic law from bulk (dk) and shear
    (ds) damping ratios: dp = (K dk + (4/3) mu ds) / M, with K = M - 4 mu / 3.
    Non-negative dk and ds give a passive material by construction."""
    vals = (vp, vs, dk, ds)
    if not all(np.isfinite(float(v)) for v in vals):
        raise ValueError("vp, vs, dk and ds must be finite")
    if vp <= 0 or vs <= 0:
        raise ValueError("vp and vs must be positive")
    if dk < 0 or ds < 0:
        raise ValueError("dk and ds must be >= 0")
    M = vp * vp; mu = vs * vs; K = M - 4.0 * mu / 3.0
    if K <= 0:
        raise ValueError("vp must exceed vs * sqrt(4/3)")
    return (K * dk + (4.0 / 3.0) * mu * ds) / M


def _check_elastic(vs: float, vp: float, density: float, name: str) -> None:
    if not all(np.isfinite(float(v)) for v in (vs, vp, density)):
        raise ValueError(f"{name}: vs, vp and density must be finite.")
    if vs <= 0 or vp <= 0 or density <= 0:
        raise ValueError(f"{name}: vs, vp and density must be positive.")
    # Poisson's ratio > -1 requires vp > vs * sqrt(4/3); physical sediments have vp >> vs.
    if vp <= vs * np.sqrt(4.0 / 3.0):
        raise ValueError(f"{name}: vp={vp} must exceed vs*sqrt(4/3)={vs*np.sqrt(4/3):.1f}.")


@dataclass(frozen=True)
class Layer:
    """Homogeneous isotropic solid layer of finite thickness.
    
    Parameters
    ----------
    thickness : float
        Positive thickness h in metres.
    vs, vp : float
        Positive S/P wave speeds in m/s; vp must exceed sqrt(4/3)*vs.
    density : float
        Positive mass density rho in kg/m^3.
    dp, ds : float or None, optional
        Finite dimensionless P/S damping ratios in [0, .5); .02 means 2%.
        If just one is supplied, the other takes that value. Both None use
        the solver's scalar fallback. Explicit zero suppresses fallback loss.
    
    Notes
    -----
    For hysteretic damping these are constant loss ratios. For Kelvin-Voigt
    they are specified at the reference frequency. Both use storage speeds.
    Kjartansson uses phase speeds at the reference frequency.
    Passive bulk loss requires dp >= (4/3)*(vs/vp)**2*ds; incompatible inputs
    raise ValueError.
    """

    thickness: float
    vs: float
    vp: float
    density: float
    dp: Optional[float] = None
    ds: Optional[float] = None

    def __post_init__(self) -> None:
        if not (np.isfinite(float(self.thickness)) and self.thickness > 0):
            raise ValueError("Layer thickness must be positive and finite.")
        _check_elastic(self.vs, self.vp, self.density, "Layer")
        _check_damping(self, "Layer")


@dataclass(frozen=True)
class HalfSpace:
    """Infinite isotropic solid beneath the last finite layer.
    
    Parameters
    ----------
    vs, vp : float
        S/P wave speeds in m/s, positive with vp > sqrt(4/3)*vs.
    density : float
        Positive mass density, kg/m^3.
    dp, ds : float or None, optional
        Finite P/S damping ratios in [0, .5), .02=2%. One supplied ratio sets both; both None
        use the solver fallback. There is no thickness for the half-space.
    Passive bulk loss requires dp >= (4/3)*(vs/vp)**2*ds.
    """

    vs: float
    vp: float
    density: float
    dp: Optional[float] = None
    ds: Optional[float] = None

    def __post_init__(self) -> None:
        _check_elastic(self.vs, self.vp, self.density, "HalfSpace")
        _check_damping(self, "HalfSpace")


class _PhaseLayer(Layer):
    """Unresolved reference phase speeds for an individual causal layer."""


class _PhaseHalfSpace(HalfSpace):
    """Unresolved reference phase speeds for the causal half-space."""


class _KelvinLayer(Layer):
    """Storage speeds and loss ratios at the reference frequency."""


class _KelvinHalfSpace(HalfSpace):
    """Storage speeds and loss ratios at the reference frequency."""


class _ResolvedLayer(Layer):
    """Internal Kelvin-Voigt equivalent at one frequency."""


class _ResolvedHalfSpace(HalfSpace):
    """Internal Kelvin-Voigt equivalent at one frequency."""


def _material_types(model):
    _validate_model(model)
    if model == "kjartansson":
        return _PhaseLayer, _PhaseHalfSpace
    if model == "kelvin_voigt":
        return _KelvinLayer, _KelvinHalfSpace
    return Layer, HalfSpace


@dataclass(frozen=True)
class Water:
    """Lossless inviscid water with a pressure-free upper surface.
    
    Parameters
    ----------
    depth : float
        Positive water depth in metres above the seabed.
    sound_speed : float, optional
        Positive acoustic speed, m/s; default 1500.
    density : float, optional
        Positive water density, kg/m^3; default 1000.
    
    Notes
    -----
    Water supports pressure and normal motion, not shear traction.
    """

    depth: float
    sound_speed: float = 1500.0
    density: float = 1000.0

    def __post_init__(self) -> None:
        vals = (self.depth, self.sound_speed, self.density)
        if not all(np.isfinite(float(v)) for v in vals) or min(vals) <= 0:
            raise ValueError("Water depth, sound speed and density must be positive and finite.")


@dataclass(frozen=True)
class SeabedProfile:
    """One-dimensional isotropic layered solid, optionally beneath water.
    
    Parameters
    ----------
    layers : sequence of Layer
        Finite solid layers, top to bottom. An empty tuple/list is a homogeneous
        half-space. Each layer may have its own P/S damping ratios.
    halfspace : HalfSpace
        Infinite underlying solid.
    water : Water or None, optional
        None means a free surface (Rayleigh case); Water adds acoustic loading
        for Scholte/P-SV waves. Inviscid water does not load the SH/Love system.
    
    damping_model : {'hysteretic', 'kjartansson', 'kelvin_voigt'}, optional
        Hysteretic (default) uses fixed complex moduli. Kjartansson uses
        constant Q and reference phase speeds. Kelvin-Voigt uses constant
        viscosity and storage speeds. See DAMPING_MODELS.md.
    reference_frequency_hz : float or None, optional
        Positive reference in Hz for Kjartansson and Kelvin-Voigt.
        Hysteretic damping has no reference frequency.

    Notes
    -----
    The model is laterally uniform. Anisotropy, poroelasticity and arbitrary
    buried sources/receivers are outside the notebook calculations.
    """

    layers: tuple[Layer, ...]
    halfspace: HalfSpace
    water: Optional[Water] = None
    damping_model: str = "hysteretic"
    reference_frequency_hz: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        model = self.damping_model
        layer_cls, half_cls = _material_types(model)
        def convert(material, cls):
            if type(material) is cls:
                return material
            if model == "hysteretic" and isinstance(material, (_ResolvedLayer, _ResolvedHalfSpace)):
                return material
            if isinstance(material, (Layer, HalfSpace)):
                return cls(**vars(material))
            return material
        object.__setattr__(self, "layers", tuple(convert(m, layer_cls) for m in self.layers))
        object.__setattr__(self, "halfspace", convert(self.halfspace, half_cls))
        ref = self.reference_frequency_hz
        if ref is not None:
            if isinstance(ref, (bool, np.bool_)) or not np.isfinite(float(ref)) or float(ref) <= 0:
                raise ValueError("reference_frequency_hz must be positive and finite")
            object.__setattr__(self, "reference_frequency_hz", float(ref))
        if model == "hysteretic":
            object.__setattr__(self, "reference_frequency_hz", None)
        elif ref is None:
            raise ValueError(f"{model} damping requires reference_frequency_hz")

    @property
    def frequency_dependent(self) -> bool:
        """True when the complex moduli need a positive evaluation frequency."""
        return self.damping_model != "hysteretic"

    def at_frequency(self, frequency_hz: float, damping: float = 0.0) -> "SeabedProfile":
        """Resolve frequency-dependent materials for one positive frequency.

        Parameters
        ----------
        frequency_hz : float
            Positive frequency f in Hz. Required for the causal law.
        damping : float, optional
            Scalar loss ratio for materials without dp/ds; explicit ratios win.
            For Kelvin-Voigt this ratio applies at the reference frequency.

        Returns
        -------
        SeabedProfile
            The hysteretic input itself, or a single-frequency equivalent profile
            whose complex moduli equal the causal moduli at f. The returned
            speeds are storage-modulus parameters, not reference phase speeds.

        Notes
        -----
        Kelvin-Voigt: D(f)=D_ref*f/f_ref. Storage speeds stay constant.
        A real spring modulus G and a constant viscosity eta=2*G*D_ref/omega_ref
        give G*(omega)=G-i*omega*eta in this convention.

        Kjartansson (1979), doi:10.1029/JB084iB09p04737. For either P or S,
        gamma=atan(2D)/pi, c(f)=c_ref*(f/f_ref)**gamma, and
        M*(f)=rho*c_ref**2*cos(pi*gamma/2)**2
              *(f/f_ref)**(2*gamma)*exp(-i*pi*gamma), using exp(-i*omega*t).
        Thus the supplied vp/vs are phase speeds at f_ref, and Q=1/(2D) is
        the modulus loss/storage quality factor. Zero damping is elastic.
        Nonpositive storage bulk modulus or negative bulk loss at a requested
        frequency is rejected by the ordinary material validators. Independent
        P/S exponents must be physically admissible throughout the run band.
        The ideal power law is evaluated only at positive frequencies.
        """
        if not self.frequency_dependent:
            return self
        if (isinstance(frequency_hz, (bool, np.bool_)) or not isinstance(frequency_hz, (int, float, np.integer, np.floating))
                or not np.isfinite(frequency_hz) or frequency_hz <= 0):
            raise ValueError("frequency_hz must be positive and finite")
        if isinstance(damping, (bool, np.bool_)) or not np.isfinite(damping) or not 0 <= damping < .5:
            raise ValueError("Scalar damping must satisfy 0 <= damping < .5")
        log_ratio = np.log(float(frequency_hz)) - np.log(self.reference_frequency_hz)
        def material(m):
            dp, ds = (damping, damping) if m.ds is None else (m.dp, m.ds)
            if self.damping_model == "kelvin_voigt":
                # Kelvin-Voigt shear law, Eq. (1), PMCID PMC4503392.
                # Use the same constitutive law for P and S. The Fourier
                # convention exp(-i*omega*t) reverses the loss sign.
                ratio = float(frequency_hz) / self.reference_frequency_hz
                if not np.isfinite(ratio) or ratio <= 0:
                    raise ValueError("Frequency ratio is outside floating-point range.")
                values = {"vs": m.vs, "vp": m.vp, "density": m.density, "dp": dp*ratio, "ds": ds*ratio}
                if isinstance(m, Layer):
                    return _ResolvedLayer(thickness=m.thickness, **values)
                return _ResolvedHalfSpace(**values)
            def storage_speed(speed, loss):
                # Kjartansson (1979), Eqs. 18, 21-26 (METHODS.md), Q^-1 = 2*loss.
                # Convert reference phase speed to sqrt(Re(M*)/rho) at f.
                # complex_moduli then supplies the loss for exp(-i*w*t).
                gamma = np.arctan(2 * loss) / np.pi
                with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                    return float(speed * np.cos(np.pi*gamma/2) * np.sqrt(np.cos(np.pi*gamma))
                                 * np.exp(gamma*log_ratio))
            values = {"vs": storage_speed(m.vs, ds), "vp": storage_speed(m.vp, dp),
                          "density": m.density, "dp": float(dp), "ds": float(ds)}
            if isinstance(m, Layer):
                return Layer(thickness=m.thickness, **values)
            return HalfSpace(**values)
        try:
            return SeabedProfile(tuple(material(m) for m in self.layers), material(self.halfspace), self.water)
        except ValueError as error:
            raise ValueError(f"Causal material law is invalid at {frequency_hz:g} Hz: {error}") from error

    def convert_damping_model(self, model, reference_frequency_hz, *, damping=None):
        """Return a new profile with matching complex P and S moduli at one frequency.

        For a Kjartansson target this becomes the phase-speed reference.
        Kelvin-Voigt uses the loss ratios there and the storage speeds.
        A hysteretic target uses storage speeds and constant loss ratios.
        Supply damping explicitly when a material uses the scalar fallback.
        Matching at one frequency does not imply matching across a band.
        """
        _validate_model(model)
        def scalar(x):
            return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and np.isfinite(x)
        if not scalar(reference_frequency_hz) or reference_frequency_hz <= 0:
            raise ValueError("reference_frequency_hz must be positive and finite")
        if damping is None:
            if any(m.ds is None for m in (*self.layers, self.halfspace)):
                raise ValueError("Specify damping explicitly for materials using scalar fallback")
            damping = 0.
        if not scalar(damping) or not 0 <= damping < .5:
            raise ValueError("damping must be a real scalar in [0, 0.5)")
        base = self.at_frequency(reference_frequency_hz, float(damping))
        layer_cls, half_cls = _material_types(model)
        def convert(m):
            def parameter(modulus):
                storage = float(np.real(modulus))
                if not np.isfinite(storage) or storage <= 0:
                    raise ValueError("Conversion requires positive finite storage moduli")
                loss = -float(np.imag(modulus)) / (2 * storage)
                if not 0 <= loss < .5:
                    raise ValueError("Equivalent modulus damping is outside [0, 0.5)")
                speed = np.sqrt(storage / m.density)
                if model == "kjartansson":
                    speed = 1. / np.real(np.sqrt(m.density / complex(modulus)))
                return float(speed), loss
            P, S = complex_moduli(m, float(damping))
            vp, dp = parameter(P)
            vs, ds = parameter(S)
            values = {"vp": vp, "vs": vs, "density": m.density, "dp": dp, "ds": ds}
            if isinstance(m, Layer):
                return layer_cls(thickness=m.thickness, **values)
            return half_cls(**values)
        result = SeabedProfile(tuple(map(convert, base.layers)), convert(base.halfspace),
                               base.water, model, reference_frequency_hz if model != "hysteretic" else None)
        result.at_frequency(reference_frequency_hz)
        return result

    # ------------------------------------------------------------------ helpers
    @classmethod
    def from_arrays(
        cls,
        thickness: Sequence[float],
        vs: Sequence[float],
        vp: Sequence[float],
        density: Sequence[float],
        water_depth: Optional[float] = None,
        water_sound_speed: float = 1500.0,
        water_density: float = 1000.0,
        dp: Optional[Sequence[float]] = None,
        ds: Optional[Sequence[float]] = None,
        *, damping_model: str = "hysteretic", reference_frequency_hz: Optional[float] = None,
    ) -> "SeabedProfile":
        """Build a layered profile from top-to-bottom arrays.
        
        Parameters
        ----------
        thickness : sequence of float, shape (n_layers,)
            Positive finite layer thicknesses in metres; [] gives no finite layers.
        vs, vp : sequence of float, shape (n_layers+1,)
            S/P speeds in m/s; last entry belongs to the infinite half-space.
        density : sequence of float, shape (n_layers+1,)
            Mass densities in kg/m^3, with half-space last.
        water_depth : float or None, optional
            Positive water depth in metres; None means no water.
        water_sound_speed : float, optional
            Water acoustic speed in m/s, default 1500.
        water_density : float, optional
            Water density in kg/m^3, default 1000.
        dp, ds : sequence of float or None, optional
            P/S damping ratios, each with n_layers+1 entries; .02 means 2%.
            If only one array is given, each material uses it for both wave types.
            Both None leave scalar fallback damping to the solver.
        
        damping_model : {'hysteretic', 'kjartansson', 'kelvin_voigt'}, optional
            Default hysteretic. Kelvin-Voigt and hysteretic use storage speeds.
            Kjartansson uses phase speeds at the reference frequency.
        reference_frequency_hz : float or None, optional
            Required for Kelvin-Voigt and Kjartansson. For Kelvin-Voigt
            the loss ratios apply at this frequency.

        Returns
        -------
        SeabedProfile
            Immutable model. For Kjartansson, use this factory to supply phase
            speeds and unequal P/S losses. Bulk passivity is checked using the
            resolved storage moduli at each requested frequency.
        """
        n = len(thickness)
        if not (len(vs) == len(vp) == len(density) == n + 1):
            raise ValueError("vs, vp and density need len(thickness) + 1 entries.")
        for arr, lab in ((dp, "dp"), (ds, "ds")):
            if arr is not None and len(arr) != n + 1:
                raise ValueError(f"{lab} needs len(thickness) + 1 entries.")
        dp_ = [None] * (n + 1) if dp is None else [float(v) for v in dp]
        ds_ = [None] * (n + 1) if ds is None else [float(v) for v in ds]
        layer_cls, half_cls = _material_types(damping_model)
        layers = tuple(layer_cls(float(h), float(s), float(p), float(r), a, b)
                       for h, s, p, r, a, b in zip(thickness, vs[:-1], vp[:-1], density[:-1], dp_[:-1], ds_[:-1]))
        hs = half_cls(float(vs[-1]), float(vp[-1]), float(density[-1]), dp_[-1], ds_[-1])
        water = None if water_depth is None else Water(float(water_depth), water_sound_speed, water_density)
        return cls(layers, hs, water, damping_model, reference_frequency_hz)

    @property
    def has_layer_damping(self) -> bool:
        """True if any layer or the half-space carries its own dp/ds."""
        return any(m.ds is not None for m in self.layers + (self.halfspace,))

    def max_damping(self, default: float = 0.0) -> float:
        """Largest damping ratio over all materials and both wave types;
        materials without their own dp/ds use ``default``."""
        vals = []
        for m in self.layers + (self.halfspace,):
            vals += [default, default] if m.ds is None else [m.dp, m.ds]
        return float(max(vals))

    def min_damping(self, default: float = 0.0) -> float:
        """Smallest damping ratio over all materials and both wave types;
        materials without their own dp/ds use ``default``."""
        vals = []
        for m in self.layers + (self.halfspace,):
            vals += [default, default] if m.ds is None else [m.dp, m.ds]
        return float(min(vals))

    def elastic(self) -> "SeabedProfile":
        """Copy of the profile with all per-material damping removed."""
        layers = tuple(Layer(l.thickness, l.vs, l.vp, l.density) for l in self.layers)
        hs = HalfSpace(self.halfspace.vs, self.halfspace.vp, self.halfspace.density)
        return SeabedProfile(layers, hs, self.water)

    @property
    def vs_min(self) -> float:
        return min([l.vs for l in self.layers] + [self.halfspace.vs])

    def depth_profile(self, max_depth: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """Step-plot arrays (depth below seabed, Vs) for plotting."""
        z, v, top = [], [], 0.0
        for l in self.layers:
            z += [top, top + l.thickness]; v += [l.vs, l.vs]; top += l.thickness
        zb = max_depth if max_depth is not None else max(1.5 * top, 1.0)
        z += [top, zb]; v += [self.halfspace.vs, self.halfspace.vs]
        return np.array(z), np.array(v)
