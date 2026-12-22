# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional matplotlib helpers."""

from __future__ import annotations

import numpy as np

from .tlm import ModalResult

__all__ = [
    "plot_modes",
    "plot_profile",
    "plot_mode_shapes",
    "plot_displacement",
    "plot_continuum_comparison",
]


def _rank_curves(result, data):
    """Arrange an untracked display by frequency and original elastic rank."""
    _, rows = np.unique(result.frequency, return_index=True)
    if result.elastic_rank is None:
        return data[rows]
    # A sorted view can put elastic rank 4 in column 3, or omit a rank
    # altogether. Preserve gaps in the displayed curve for that rank.
    ranks = result.elastic_rank[rows]
    grid = np.full(ranks.shape, np.nan)
    i, j = np.where(np.isfinite(ranks))
    grid[i, ranks[i, j].astype(int)] = data[rows[i], j]
    return grid


def _isolated_samples(values):
    """Mark any single finite sample which has no line segment to display."""
    valid = np.isfinite(values)
    return np.flatnonzero(valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]).tolist()


def _lines(result):
    if (result.diagnostics or {}).get("branch_tracking"):
        from .tracking import branch_curves

        for j, f, v, a, _ in branch_curves(result):
            yield j, f, v, a, f"B{j}"
    else:
        f = np.unique(result.frequency)
        v = _rank_curves(result, result.velocity)
        a = None if result.attenuation is None else _rank_curves(result, result.attenuation)
        for j in range(v.shape[1]):
            yield j, f, v[:, j], None if a is None else a[:, j], f"M{j}"


def plot_modes(
    result: ModalResult,
    sensor: str = "uz",
    ax=None,
    max_modes: int = 6,
    mode_color: str = "0.6",
    pred_color: str = "#1f4e79",
    label_modes: bool = True,
):
    """Plot theoretical P-SV speeds and the sensor coefficient winner.
    
    Parameters
    ----------
    result : ModalResult
        Successful P-SV modal result. Columns are local elastic speed ranks M0,
        M1, ... at each frequency, not tracked identities across frequencies.
    sensor : {'uz', 'ux', 'p', 'exx'}, optional
        Default: 'uz'.
        uz: vertical displacement; ux: radial horizontal displacement; p: water
        pressure at the seabed; exx: inline strain dux/dx (DAS). Pressure
        requires water. Modal coefficients refer to the selected vertical or inline force.
    ax : Axes or None, optional
        Default: None.
        Target axes; None uses current axes.
    max_modes : int, optional
        Default: 6.
        Largest number of theoretical mode columns plotted.
    mode_color : matplotlib colour, optional
        Default: '0.6'.
        Theoretical mode line colour.
    pred_color : matplotlib colour, optional
        Default: '#1f4e79'.
        Selected-mode marker colour.
    label_modes : bool, optional
        Default: True.
        True labels tracked segments B0, B1, ... or local ranks M0, M1, ... .
    
    Returns
    -------
    matplotlib.axes.Axes
        Plot axes, with speed in m/s and frequency in Hz.
    
    Notes
    -----
    Theoretical modes (lines) and the predominant mode for ``sensor`` (dots).
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    f = result.frequency
    for m, x, speed, _, name in _lines(result):
        if m >= max_modes:
            break
        ax.plot(x, speed, color=mode_color, lw=1.0, marker=".", markevery=_isolated_samples(speed))
        if label_modes:
            last = np.where(np.isfinite(speed))[0]
            if len(last):
                ax.annotate(
                    name, (x[last[-1]], speed[last[-1]]), xytext=(3, 0),
                    textcoords="offset points", fontsize=8, va="center",
                )
    v, _ = result.predominant(sensor)
    ax.plot(
        f,
        v,
        "o",
        ms=3.5,
        color=pred_color,
        mec="white",
        mew=0.4,
        label=f"Predominant ({sensor}, {result.source_direction} force)",
    )
    if label_modes:
        ax.margins(x=0.10)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase velocity (m/s)")
    return ax


def plot_profile(profile, ax=None, max_depth=None, **kw):
    """Plot solid shear-wave speed against depth.
    
    Parameters
    ----------
    profile : SeabedProfile
        Isotropic horizontal solid layers and their underlying half-space, with
        optional lossless water. Solid depth z is positive downward from the
        seabed/free surface.
    ax : Axes or None, optional
        Default: None.
        Target axes; None uses current axes.
    max_depth : float or None, optional
        Default: None.
        Largest displayed depth in metres below seabed, extending below all
        finite layers. None chooses automatically; the physical half-space
        remains infinite.
    
    **kw : dict, optional
        Forwarded to Axes.plot, e.g. color="C0", linewidth=2 or linestyle="--".
    
    Returns
    -------
    matplotlib.axes.Axes
        Vs in m/s; depth below seabed in metres.
    
    Notes
    -----
    Step plot of Vs versus depth below the seabed.
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    z, v = profile.depth_profile(max_depth)
    ax.plot(v, z, **kw)
    ax.set_ylim(z.max(), 0)
    ax.set_xlabel("Vs (m/s)")
    ax.set_ylabel("Depth below solid surface (m)")
    return ax


def _mode_colour(index):
    import matplotlib.pyplot as plt

    colours = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("tab20").colors[1::2])
    return colours[index % len(colours)]


def plot_mode_shapes(shapes):
    """Plot vertical and radial relative mode shapes against depth.
    
    Parameters
    ----------
    shapes : iterable of ModeShape
        One or more relative eigenfunctions for the same frequency and model;
        each mode is normalized separately.
    
    Returns
    -------
    matplotlib.figure.Figure
        Two components with one common scale per mode.
    
    Notes
    -----
    Relative physical solid displacements versus depth, each mode normalized separately.
    """
    import matplotlib.pyplot as plt

    from .continuum import ModeShape

    shapes = list(shapes)
    if not shapes or not all(isinstance(shape, ModeShape) for shape in shapes):
        raise ValueError("Supply one or more ModeShape objects")
    if any(
        shape.frequency != shapes[0].frequency or shape.profile != shapes[0].profile
        for shape in shapes
    ):
        raise ValueError("Mode shapes must share one frequency and profile")
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharey=True)
    for shape in shapes:
        for ax, values in zip(axes, (shape.uz, shape.ux)):
            ax.plot(
                np.abs(values),
                shape.depth,
                color=_mode_colour(shape.mode_index),
                lw=1.8,
                label="M" + str(shape.mode_index),
            )
    boundaries = np.cumsum([layer.thickness for layer in shapes[0].profile.layers])
    for ax, title in zip(axes, ("Vertical displacement |uz|", "Horizontal displacement |ux|")):
        for depth in boundaries:
            ax.axhline(depth, color=".7", lw=0.8, ls=":")
        ax.set(
            xlabel="Relative displacement",
            title=title,
            ylim=(max(shape.depth[-1] for shape in shapes), 0),
            xlim=(0, 1.05),
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Depth below solid surface (m)")
    fig.suptitle(
        f"Continuum mode shapes at {shapes[0].frequency:g} Hz\nEach mode normalized separately; ux and uz share its scale",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def plot_displacement(shape, *, wavelengths=2.0, phase_degrees=0.0, samples=161):
    """Display one relative modal plane-wave displacement snapshot.
    
    Parameters
    ----------
    shape : ModeShape
        Accepted relative P-SV mode shape, not a force-calibrated field.
    wavelengths : float, optional
        Default: 2.0.
        Positive horizontal span in wavelengths lambda=2*pi/Re(k).
    phase_degrees : float, optional
        Default: 0.0.
        Snapshot phase in degrees; 360 degrees is one period.
    samples : int, optional
        Default: 161.
        Horizontal samples >=3, not depth samples.
    
    Returns
    -------
    tuple
        Figure, x (m), real ux and uz arrays shaped (n_depth,n_x). Includes attenuation; excludes absolute force and cylindrical spreading.
    
    Notes
    -----
    Two components of one relative single-mode plane-wave displacement snapshot.
    """
    import matplotlib.pyplot as plt

    from .continuum import displacement_snapshot

    if not np.isfinite(wavelengths) or wavelengths <= 0:
        raise ValueError("wavelengths must be positive and finite")
    if isinstance(samples, (bool, np.bool_)) or int(samples) != samples or samples < 3:
        raise ValueError("samples must be an integer >= 3")
    wavelength = 2 * np.pi / shape.wavenumber.real
    x = np.linspace(0, wavelengths * wavelength, int(samples))
    ux, uz = displacement_snapshot(shape, x, phase_radians=np.deg2rad(phase_degrees))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, values, title in zip(
        axes, (uz, ux), ("Vertical displacement uz", "Horizontal displacement ux")
    ):
        image = ax.pcolormesh(
            x, shape.depth, values, shading="auto", cmap="RdBu_r", vmin=-1, vmax=1
        )
        ax.set(xlabel="Distance from phase origin (m)", title=title, ylim=(shape.depth[-1], 0))
        for depth in np.cumsum([layer.thickness for layer in shape.profile.layers]):
            ax.axhline(depth, color=".4", ls=":", lw=0.7)
    axes[0].set_ylabel("Depth below solid surface (m)")
    fig.suptitle(
        f"M{shape.mode_index}, {shape.frequency:g} Hz, phase {phase_degrees:g} degrees\nRelative single-mode displacement; spatial attenuation included",
        fontsize=11,
    )
    fig.colorbar(
        image,
        ax=list(axes),
        label="Relative displacement (one common scale)",
        fraction=0.035,
        pad=0.03,
    )
    fig.subplots_adjust(top=0.79, bottom=0.13, left=0.07, right=0.85, wspace=0.15)
    return fig, x, ux, uz


def plot_continuum_comparison(modal, reference, sensor="uz", gauge_length=None):
    """Compare P-SV mesh results with accepted continuum roots.
    
    Parameters
    ----------
    modal : ModalResult
        P-SV modes supplying model and complex-wavenumber seeds. Continuum
        checks refine these seeds; they do not discover missing modes.
    reference : ContinuumResult
        Independent roots with exactly the same model, frequency grid and seed
        shape.
    sensor : {'uz', 'ux', 'p', 'exx'}, optional
        Default: 'uz'.
        uz: vertical displacement; ux: radial horizontal displacement; p: water
        pressure at the seabed; exx: inline strain dux/dx (DAS). Pressure
        requires water. Modal coefficients refer to the selected vertical or inline force.
    gauge_length : float or None, optional
        Default: None.
        Positive DAS length L in metres for exx only; None means point strain.
    
    Returns
    -------
    matplotlib.figure.Figure
        Phase velocity and attenuation panels using the same sensor-selected rank.
    
    Notes
    -----
    Compare TLM and accepted continuum roots for identical mode seeds.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if modal.profile != reference.profile or not np.array_equal(
        modal.frequency, reference.frequency
    ):
        raise ValueError("Comparison requires the same model and frequency rows")
    if modal.velocity.shape != reference.velocity.shape:
        raise ValueError("Mode arrays must have the same shape")
    damping = (modal.run_metadata or {}).get("settings", {}).get("damping", 0.0)
    if damping != reference.damping and any(
        m.ds is None for m in (*modal.profile.layers, modal.profile.halfspace)
    ):
        raise ValueError("Damping differs. Regenerate the reference with verify_modes(modal).")
    if not np.array_equal(modal.complex_wavenumber, reference.seed_wavenumber, equal_nan=True):
        raise ValueError(
            "Mode seeds or their order differ. Use verify_modes(modal) after sorting."
        )
    tracking = (modal.diagnostics or {}).get("branch_tracking")
    nm = min(24, tracking["branch_count"]) if tracking else modal.velocity.shape[1]
    rows = int(np.ceil((nm + 2) / 6))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3 + 0.3 * rows))
    if tracking:
        ii, jj = np.where(tracking["branch_id"] >= 0)
        ids = tracking["branch_id"][ii, jj]
    else:
        checked_curves = [
            _rank_curves(modal, field) for field in (reference.velocity, reference.attenuation)
        ]
    for j, x, v, a, name in _lines(modal):
        for panel, (ax, base, checked) in enumerate(
            zip(axes, (v, a), (reference.velocity, reference.attenuation))
        ):
            ax.plot(
                x, base, color=_mode_colour(j), lw=1.2, label=name if j < nm else "_extra",
                marker=".", markevery=_isolated_samples(base),
            )
            if tracking:
                sel = ids == j
                ax.plot(
                    reference.frequency[ii[sel]],
                    checked[ii[sel], jj[sel]],
                    ".",
                    color=_mode_colour(j),
                    ms=4,
                )
            else:
                ax.plot(x, checked_curves[panel][:, j], ".", color=_mode_colour(j), ms=4)
    if sensor in modal.amplitude:
        _, rank = modal.predominant(sensor, gauge_length)
        valid = np.isfinite(rank)
        selected = np.flatnonzero(valid)
        columns = rank[valid].astype(int)
        for ax, values in zip(axes, (modal.velocity, modal.attenuation)):
            line = np.full(len(modal.frequency), np.nan)
            line[valid] = values[selected, columns]
            f, order = np.unique(modal.frequency, return_index=True)
            ax.plot(
                f,
                line[order],
                "o" if tracking else "o--",
                ms=4,
                color="black",
                markerfacecolor="white",
                label="SRipple predominant selection",
            )
    axes[0].set(ylabel="Phase speed (m/s)", title="Phase velocity: same damped profile and water")
    axes[1].set(ylabel="Attenuation (Np/m)", title="Attenuation: same damped profile and water")
    for ax in axes:
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=".3", marker=".", ls="None", label="Continuum roots"))
    labels.append("Continuum roots")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        fontsize=8,
        title="Coloured lines: SRipple; dots: continuum boundary matching",
        title_fontsize=9,
    )
    requested = np.isfinite(reference.seed_wavenumber)
    fig.suptitle(
        f"Local continuum verification: {int(reference.accepted.sum())}/{int(requested.sum())} roots accepted\nSeeds from SRipple; no independent completeness or predominant-amplitude check",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, (0.3 * rows + 0.4) / fig.get_figheight(), 1, 0.92))
    return fig


def plot_love_modes(
    result,
    *,
    frequency_limits=None,
    velocity_limits=None,
    attenuation_limits=None,
    frequency_scale="linear",
    attenuation_scale="linear",
    velocity_scale="linear",
):
    """Plot Love speed, attenuation and relative transverse coefficients.
    
    Parameters
    ----------
    result : LoveModeResult
        Verified trapped Love modes. Resolved exclusions have no accepted curve.
        Accepted roots whose local rank is ambiguous (branch_status 'unranked')
        are drawn on their stored rank and marked with a black cross.
    frequency_limits : pair of float or None, optional
        Default: None.
        Displayed (f_min, f_max) in Hz; None uses the calculated range. Bounds
        must increase and be positive for log scaling.
    velocity_limits : pair of float or None, optional
        Default: None.
        Displayed phase-speed bounds in m/s; None uses automatic bounds.
        Positive bounds are needed for log scaling.
    attenuation_limits : pair of float or None, optional
        Default: None.
        Displayed spatial-attenuation bounds in Np/m; None uses automatic
        bounds. Positive bounds are needed for log scaling.
    frequency_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Frequency-axis scale; log requires positive frequencies.
    attenuation_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Attenuation-axis scale. Log shows positive values only; linear displays
        elastic zero attenuation.
    velocity_scale : {'linear', 'log'}, optional
        Default: 'linear'.
        Phase-speed-axis scale; log requires positive values and bounds.
    
    Returns
    -------
    matplotlib.figure.Figure
        Three panels using the same coefficient winner on both line panels.
    
    Notes
    -----
    Checked Love curves and Love-only coefficient ranking; colours match panels.
    """
    import matplotlib.pyplot as plt

    from .love import LoveModeResult

    if not isinstance(result, LoveModeResult):
        raise TypeError("Supply a LoveModeResult")
    if not result.diagnostics.get("accuracy", {}).get("converged", False):
        raise ValueError(
            "Love results did not pass all requested checks; inspect messages before plotting"
        )
    if (
        frequency_scale not in ("linear", "log")
        or attenuation_scale not in ("linear", "log")
        or velocity_scale not in ("linear", "log")
    ):
        raise ValueError("Scales must be linear or log")
    f, index = np.unique(result.frequency, return_index=True)
    v = result.velocity[index]
    a = result.attenuation[index]
    amplitude = result.amplitude["ut"][index]
    if attenuation_scale == "log" and np.isfinite(v).any() and not np.any(a > 0):
        raise ValueError(
            "No positive Love attenuation to display. Choose attenuation_scale='linear' "
            "to show elastic zero attenuation."
        )
    count = v.shape[1]
    legend_rows = max(1, int(np.ceil((count + 1) / 6)))
    height = 4.0 + 0.2 * (legend_rows - 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, height))
    for j in range(count):
        if not np.isfinite(v[:, j]).any():
            continue
        color = _mode_colour(j)
        axes[0].plot(f, v[:, j], "o-", ms=2.5, color=color, lw=1.3, label="L" + str(j))
        axes[1].plot(f, a[:, j], "o-", ms=2.5, color=color, lw=1.3)
    status = getattr(result, "branch_status", None)
    if status is not None:
        ambiguous = np.asarray(status)[index].astype(str) == "unranked"
        if ambiguous.any():
            fi, ji = np.nonzero(ambiguous)
            axes[0].plot(
                f[fi], v[fi, ji], "kx", ms=7, mew=1.3, ls="none", label="Rank ambiguous (unranked)"
            )
            axes[1].plot(f[fi], a[fi, ji], "kx", ms=7, mew=1.3, ls="none")
    pred, rank = result.predominant()
    pred = pred[index]
    rank = rank[index]
    chosen = np.full(len(f), np.nan)
    ok = np.isfinite(rank)
    chosen[ok] = a[np.flatnonzero(ok), rank[ok].astype(int)]
    for ax, y in zip(axes[:2], (pred, chosen)):
        ax.plot(f, y, "ko--", ms=3, lw=0.8, label="Largest Love coefficient")
        ax.set(xlabel="Frequency (Hz)", xscale=frequency_scale)
        ax.grid(alpha=0.2)
        if frequency_limits is not None:
            ax.set_xlim(frequency_limits)
    axes[0].set(ylabel="Phase speed (m/s)", title="Love-wave phase velocity", yscale=velocity_scale)
    axes[1].set(
        ylabel="Attenuation (Np/m)",
        title="Attenuation of the same Love modes",
        yscale=attenuation_scale,
    )
    if velocity_limits is not None:
        axes[0].set_ylim(velocity_limits)
    if attenuation_limits is not None:
        axes[1].set_ylim(attenuation_limits)
    if count and np.isfinite(v).any():
        maximum = np.nanmax(np.where(np.isfinite(amplitude), amplitude, 0.0), axis=1, keepdims=True)
        relative = np.divide(
            amplitude, maximum, out=np.full_like(amplitude, np.nan),
            where=(maximum > 0) & result.accepted[index],
        )
        if len(f) == 1:
            axes[2].barh(
                np.arange(count), relative[0], color=[_mode_colour(j) for j in range(count)]
            )
            axes[2].set(
                xlabel="Fraction of largest Love coefficient",
                ylabel="Local elastic Love rank",
                title=f"Love coefficients at {f[0]:g} Hz",
                yticks=np.arange(count),
            )
        else:
            if frequency_scale == "log":
                mid = np.sqrt(f[:-1] * f[1:])
                edges = np.r_[f[0] ** 2 / mid[0], mid, f[-1] ** 2 / mid[-1]]
            else:
                mid = (f[:-1] + f[1:]) / 2
                edges = np.r_[f[0] - (mid[0] - f[0]), mid, f[-1] + (f[-1] - mid[-1])]
            image = axes[2].pcolormesh(
                edges,
                np.arange(count + 1) - 0.5,
                relative.T,
                cmap="viridis",
                vmin=0,
                vmax=1,
                shading="flat",
            )
            axes[2].set(
                xlabel="Frequency (Hz)",
                ylabel="Local elastic Love rank",
                title="Relative Love modal coefficient",
                xscale=frequency_scale,
                yticks=np.arange(0, count, max(1, int(np.ceil(count / 10)))),
            )
            if frequency_limits is None:
                # Small margins keep the first and last markers fully visible.
                if frequency_scale == "log":
                    factor = (f[-1] / f[0]) ** 0.02
                    frequency_limits = (f[0] / factor, f[-1] * factor)
                else:
                    pad = 0.02 * (f[-1] - f[0])
                    frequency_limits = (max(0.0, f[0] - pad), f[-1] + pad)
            for ax in axes:
                ax.set_xlim(frequency_limits)
            fig.colorbar(image, ax=axes[2], label="Fraction of largest Love coefficient")
    else:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No trapped Love modes accepted in this model / band",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9,
            )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(handles)), fontsize=8)
    fig.suptitle(
        "SH/Love roots checked; coefficient ranking describes Love contributions only", fontsize=10
    )
    fig.tight_layout(rect=(0, (0.2 * legend_rows + 0.1) / height, 1, 0.94))
    return fig


def plot_love_shapes(shapes):
    """Plot relative transverse displacement and traction profiles.
    
    Parameters
    ----------
    shapes : iterable of LoveModeShape
        One or more accepted SH/Love eigenfunctions.
    
    Returns
    -------
    matplotlib.figure.Figure
        Relative SH depth profiles; source strength is excluded.
    
    Notes
    -----
    Relative transverse Love displacement versus solid depth.
    """
    import matplotlib.pyplot as plt

    from .love import LoveModeShape

    shapes = list(shapes)
    if not shapes or not all(isinstance(s, LoveModeShape) for s in shapes):
        raise ValueError("Supply LoveModeShape objects")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for shape in shapes:
        color = _mode_colour(shape.mode_index)
        label = f"L{shape.mode_index}, {shape.frequency_hz:g} Hz"
        axes[0].plot(abs(shape.ut), shape.depth, color=color, label=label)
        axes[1].plot(shape.ut.real, shape.depth, color=color, label=label)
    axes[0].set(
        xlabel="Relative transverse magnitude",
        ylabel="Depth below solid surface (m)",
        title="Love-mode magnitude",
    )
    axes[1].set(xlabel="Relative transverse displacement", title="Phase-aligned real displacement")
    for ax in axes:
        if not ax.yaxis_inverted():
            ax.invert_yaxis()
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Each mode normalized over the plotted depth; water has no SH displacement", fontsize=10
    )
    fig.tight_layout()
    return fig


__all__ += ["plot_love_modes", "plot_love_shapes"]
