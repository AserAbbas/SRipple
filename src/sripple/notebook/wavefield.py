# SPDX-License-Identifier: GPL-3.0-or-later
"""Notebook controls and plots for vertical ground or seabed motion."""

import csv
from functools import partial
from html import escape
from pathlib import Path
from time import monotonic

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import sripple as pm

from . import helpers as ui
from .session import grid


class Loading:
    """Use one live output per cell. Counts always refer to the named stage."""

    def __init__(self, title, enabled=True):
        self.title, self.enabled = title, enabled
        self.handle = None
        self.last = -1.0
        self.detail = ""
        self.failed = False

    def __enter__(self):
        self.start = monotonic()
        if self.enabled:
            self.draw()
        return self

    def __exit__(self, kind, error, tb):
        if self.enabled:
            end = (
                "Interrupted"
                if kind is KeyboardInterrupt
                else ("Stopped" if kind else "Check warnings" if self.failed else "Finished")
            )
            self.draw(end=end)
        return False

    def draw(self, count=None, end=None):
        if not self.enabled:
            return
        now = monotonic()
        self.last = now
        elapsed = now - self.start
        duration = (
            f"{elapsed:.1f} s"
            if elapsed < 60
            else f"{int(elapsed // 60)} min {int(elapsed % 60):02d} s"
        )
        color = "#A34419" if end and end != "Finished" else "#087569"
        label = self.title
        if end:
            message = end + " · " + duration
            bar = (
                ""
                if end != "Finished"
                else '<span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:#087569"></span> '
            )
        else:
            if self.detail:
                label += " · " + self.detail
            message = (
                "Working"
                if count is None
                else f"{count[0]} / {count[1]}  ({100 * count[0] // count[1]}%)"
            )
            attrs = "" if count is None else f' value="{count[0]}" max="{count[1]}"'
            bar = (
                f'<progress aria-label="{escape(label)}"{attrs} '
                'style="display:block;width:100%;height:9px;accent-color:#087569;margin:6px 0 0"></progress>'
            )
        content = (
            f'<div class="sripple-progress" style="padding:6px 11px;margin:3px 0 7px;background:#f1f6f8;'
            f'border-left:3px solid {color};font:13px/1.45 system-ui,sans-serif;color:#17364b">'
            f'<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">'
            f'<strong>{escape(label)}</strong><span style="color:{color};font-variant-numeric:tabular-nums">'
            f"{bar if end else ''}{escape(message)}</span></div>{'' if end else bar}</div>"
        )
        try:
            if self.handle is None:
                self.handle = display(HTML(content), display_id=True)
                if self.handle is None:
                    self.enabled = False
            else:
                self.handle.update(HTML(content))
        except (AttributeError, RuntimeError, OSError):
            # A text-only client should still be able to run the calculation.
            self.enabled = False

    def stage(self, label, n=None, total=None):
        if not self.enabled:
            return
        self.detail = label
        count = None if n is None or not total else (int(n), int(total))
        if count and n not in (0, 1, total) and monotonic() - self.last < 0.15:
            return
        self.draw(count)


ink, blue, orange, green, violet, grey = (
    "#153249",
    "#1464a0",
    "#c24b1d",
    "#008171",
    "#795398",
    "#607484",
)


def _water_panel(ax, water, key, limit):
    """Show actual depth above the bed, never a shear speed for water."""
    depth = water.depth
    ax.set_ylim(limit, -depth)
    ax.axhspan(-depth, 0, color="#c9eafb", zorder=-2)
    ax.axhline(0, color="#467183", lw=1)
    value = {"vp": water.sound_speed, "density": water.density}.get(key)
    if value is not None:
        ax.plot([value, value], [-depth, 0], color="#08618b", lw=2)
    if depth / (depth + limit) >= 0.10:
        label = f"{value:g}" if value else ("Water" if key == "vs" else "—")
        # Keep labels on the more open side of the fluid property line.
        pos = 0.72 if value is not None and value < 0.55 * ax.get_xlim()[1] else 0.35
        ax.text(
            pos,
            -depth / 2,
            label,
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            color="#0e4764",
            weight="bold",
            fontsize=9,
        )


def property_panels(profile, PROFILE_MAX_DEPTH_M, SHOW_DENSITY_PANEL):
    # Guides and annotations use the actual material values after any conversion.
    fig = ui.plot_profile_panels(
        profile, max_depth=PROFILE_MAX_DEPTH_M, include_density=SHOW_DENSITY_PANEL
    )
    materials = (*profile.layers, profile.halfspace)
    levels = np.r_[
        0.0,
        np.cumsum([layer.thickness for layer in profile.layers]),
        fig.axes[0].get_ylim()[0],
    ]
    fig.set_size_inches(13 if SHOW_DENSITY_PANEL else 11.5, 3.9)
    water = f"{profile.water.depth:g} m water" if profile.water else "Dry surface"
    law = ui._law_label(profile)
    if (
        profile.frequency_dependent
        and profile.max_damping(1.0) > 0
        and profile.reference_frequency_hz is not None
    ):
        law += f"  ·  Reference {profile.reference_frequency_hz:g} Hz"
    fig.suptitle(
        f"{water}    ·    {law}    ·    Shaded half-space",
        fontsize=11.5,
        color="#153249",
        weight="bold",
        y=0.98,
    )
    for ax, k, unit in zip(
        fig.axes,
        ["vs", "vp", "ds", "dp", "density"],
        ["Vs (m/s)", "Vp (m/s)", "Ds (%)", "Dp (%)", "Density (kg/m³)"],
    ):
        ax.set_xlabel(unit)
        values = [getattr(m, k) * (100 if k in ("ds", "dp") else 1) for m in materials]
        fluid = (
            {"vp": profile.water.sound_speed, "density": profile.water.density}.get(k, 0.0)
            if profile.water
            else 0.0
        )
        span = max(max(values), fluid, 1.0)
        ax.set_xlim(-0.035 * span, 1.24 * span)
        if profile.water:
            _water_panel(ax, profile.water, k, levels[-1])
        ax.tick_params(labelsize=9)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        for v, top, bottom in zip(values, levels[:-1], levels[1:]):
            if (bottom - top) / (
                levels[-1] + (profile.water.depth if profile.water else 0)
            ) < 0.102:
                continue
            right = v > 0.62 * ax.get_xlim()[1]
            ax.annotate(
                f"{v:.4g}",
                (v, (top + bottom) / 2),
                xytext=(-7 if right else 7, 0),
                textcoords="offset points",
                ha="right" if right else "left",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=ax.lines[0].get_color(),
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                    "pad": 1.5,
                },
            )
    fig.tight_layout(rect=(0, 0, 1, 0.99), w_pad=1.4)
    return fig


def _water_settings(depth, speed, density):
    if depth is None:
        return {}
    for value, label in (
        (depth, "WATER_DEPTH_M"),
        (speed, "WATER_SOUND_SPEED_M_S"),
        (density, "WATER_DENSITY_KG_M3"),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"{label} must be a positive, finite number. Set WATER_DEPTH_M = None for land."
            )
    return {
        "water_depth": float(depth),
        "water_sound_speed": float(speed),
        "water_density": float(density),
    }


def make_model(
    rows,
    CONTOUR,
    DAMPING_MODEL,
    REFERENCE_FREQUENCY_HZ,
    *,
    water_depth=None,
    water_speed=1500.0,
    water_density=1000.0,
):
    if (
        not isinstance(rows, (list, tuple, np.ndarray))
        or (isinstance(rows, np.ndarray) and rows.ndim != 2)
        or not len(rows)
        or any(
            not isinstance(row, (list, tuple, np.ndarray))
            or (isinstance(row, np.ndarray) and row.ndim != 1)
            or len(row) != 6
            for row in rows
        )
    ):
        raise ValueError("Enter six values per row, with a half-space last.")
    if any(isinstance(v, (bool, np.bool_)) for row in rows for v in row):
        raise ValueError("SOIL needs numeric properties. Do not enter True or False.")
    if any(
        not isinstance(v, (int, float, np.integer, np.floating))
        for row in rows
        for v in row
        if v is not None
    ):
        raise ValueError(
            "SOIL needs real numbers without unit labels. Enter 1.25 for 1.25% damping."
        )
    if rows[-1][0] is not None or any(row[0] is None for row in rows[:-1]):
        raise ValueError("Use None for the thickness of the last row only.")
    try:
        h = np.asarray([row[0] for row in rows[:-1]], float)
        vs, vp, rho, ds, dp = np.asarray([row[1:] for row in rows], float).T
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "SOIL needs numeric thickness, Vs, Vp, density, Ds (%) and Dp (%). Use None only for half-space thickness."
        ) from exc
    if not all(np.isfinite(x).all() for x in (h, vs, vp, rho, ds, dp)):
        raise ValueError("SOIL values must be finite. Only the half-space thickness can be None.")
    if np.any((ds < 0) | (dp < 0) | (ds >= 50) | (dp >= 50)):
        raise ValueError("SOIL damping must be in [0, 50) percent. Enter 1.25 for 1.25%.")
    if CONTOUR not in ("inclined", "vertical", "elastic"):
        raise ValueError("Choose inclined, vertical or elastic.")
    if CONTOUR == "elastic" and (ds.any() or dp.any()):
        raise ValueError("For the elastic contour set both damping columns to zero in every row.")
    model = pm.SeabedProfile.from_arrays(
        h,
        vs,
        vp,
        rho,
        ds=ds / 100,
        dp=dp / 100,
        damping_model=DAMPING_MODEL,
        reference_frequency_hz=REFERENCE_FREQUENCY_HZ,
        **_water_settings(water_depth, water_speed, water_density),
    )
    return model, h, (vs, vp, rho, ds, dp)


def style(ax):
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#dce5eb", lw=0.7)
    ax.tick_params(colors=ink, labelsize=9)
    ax.set_axisbelow(True)


def survey(
    FREQUENCIES_HZ,
    OFFSETS_M,
    SOIL,
    CONTOUR,
    DAMPING_MODEL,
    REFERENCE_FREQUENCY_HZ,
    *,
    progress,
    max_depth=None,
    show_density=True,
    water_depth=None,
    water_speed=1500.0,
    water_density=1000.0,
):
    freq = grid(FREQUENCIES_HZ, "Frequencies")
    offset = grid(OFFSETS_M, "Offsets")
    soil, _, _ = make_model(
        SOIL,
        CONTOUR,
        DAMPING_MODEL,
        REFERENCE_FREQUENCY_HZ,
        water_depth=water_depth,
        water_speed=water_speed,
        water_density=water_density,
    )
    fig = property_panels(soil, max_depth, show_density)
    plt.show()
    progress.stage("Receiver positions", 1, 2)
    survey, ax = plt.subplots(figsize=(11.5, 1.9), constrained_layout=True)
    gap = np.diff(offset)
    spacing = (
        f"{gap[0]:g} m spacing"
        if len(gap) and np.allclose(gap, gap[0])
        else "irregular spacing"
        if len(gap)
        else "one receiver"
    )
    ax.hlines(0, 0, offset[-1], color="#9caebb", lw=1.2, zorder=1)
    ax.scatter(offset, np.zeros_like(offset), marker="v", color=blue, s=42, zorder=3)
    ax.scatter([0], [0], marker="*", s=165, color=orange, zorder=4)
    ax.set(
        xlim=(-0.04 * offset[-1], 1.04 * offset[-1]),
        ylim=(-1, 1),
        yticks=[],
        xlabel="Source–receiver distance (m)",
        title=(
            f"{len(offset)} receivers    ·    {offset[0]:g} to {offset[-1]:g} m    ·    {spacing}"
            if len(offset) > 1
            else f"One receiver at {offset[0]:g} m"
        )
        + (
            f"    ·    {freq[0]:g} to {freq[-1]:g} Hz"
            if len(freq) > 1
            else f"    ·    {freq[0]:g} Hz"
        ),
    )
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e1e8ec", lw=0.65)
    plt.show()
    print(f"Receivers: {len(offset)}    ·    Frequencies: {len(freq)}    ·    Contour: {CONTOUR}")
    return soil, freq, offset, fig, survey


def table(SHOW_OUTPUT_TABLES, headers, rows):
    if not SHOW_OUTPUT_TABLES:
        return

    def tr(row, tag):
        return (
            "<tr>"
            + "".join(
                f'<{tag} style="padding:5px 12px;text-align:right">{escape(str(v))}</{tag}>'
                for v in row
            )
            + "</tr>"
        )

    display(
        HTML(
            '<div style="overflow-x:auto"><table><thead>'
            + tr(headers, "th")
            + "</thead><tbody>"
            + "".join(tr(row, "td") for row in rows)
            + "</tbody></table></div>"
        )
    )


def decompose(freq, soil, offset, CONTOUR, *, progress, show_tables=True):
    """Call the package solver at each frequency and retain diagnostics for rejected pairs."""
    # The guided poles and the P/SV branch integrals use the conventions in
    # decomposition.py and METHODS.md. Direct and reconstructed data are complex m/N.
    # Solve one frequency at a time so a difficult row does not hide the other results.
    if CONTOUR not in ("inclined", "vertical", "elastic"):
        raise ValueError("Choose inclined, vertical or elastic for CONTOUR.")
    if CONTOUR == "elastic" and soil.max_damping(0.0) > 0:
        raise ValueError(
            'For the elastic contour set DAMPING_MODE = "elastic" and rerun from Step 1, '
            'or choose "inclined" to keep material damping.'
        )
    results = {}
    issues = {}
    for i, f in enumerate(freq):
        progress.stage(f"Solving {f:g} Hz", i, len(freq))
        try:
            results[f] = pm.decompose_wavefield(
                soil,
                float(f),
                offset,
                contour=CONTOUR,
                rtol=1e-4,
                strict=False,
                retry=True,
            )
        except pm.DecompositionError as exc:
            issues[f] = str(exc)
    progress.stage("Frequencies processed", len(freq), len(freq))

    rows = []
    for f in freq:
        if f in issues:
            print(f"{f:g} Hz skipped — {issues[f]}")
            continue
        o = results[f]
        good = o.receiver_accepted[0]
        rows.append(
            [
                f"{f:g}",
                len(o.wavenumbers[0]),
                f"{good.sum()} / {len(offset)}",
                int(o.retried.sum()),
                f"{o.closure_error[0]:.2e}",
                f"{o.quadrature_error[0]:.2e}",
            ]
        )
        if o.crossed_guided_indices and o.crossed_guided_indices[0]:
            print(
                f"{f:g} Hz — Other poles includes a subtraction for guided "
                f"mode indices {o.crossed_guided_indices[0]} already in the branch integrals."
            )
        if not good.all():
            print(f"{f:g} Hz excluded offsets (m)", offset[~good])
    table(
        show_tables,
        [
            "Hz",
            "Modes",
            "Passed",
            "Retried",
            "Max. relative residual",
            "Max. integration change",
        ],
        rows,
    )
    if not any(o.receiver_accepted.any() for o in results.values()):
        raise RuntimeError(
            "No reliable results. Check the model and try a narrower offset or frequency range."
        )
    passed = sum(int(np.sum(o.receiver_accepted)) for o in results.values())
    count = len(freq) * len(offset)
    progress.failed = passed < count
    ui.notice(
        f"{passed} of {count} frequency–receiver pairs accepted. "
        + (
            f"Largest relative residual {max(float(o.closure_error[0]) for o in results.values()):.2e}."
            if passed == count
            else "Review the missing samples before interpreting the plots."
        ),
        "success" if passed == count else "warning",
    )
    return results, issues


def _family(o):
    return "Scholte" if o.scholte_modes is not None else "Rayleigh"


def components(o, body_waves="separate"):
    """Group only the two complex cut integrals, keeping the contour fixed."""
    if body_waves not in ("separate", "combined"):
        raise ValueError('Choose "separate" or "combined" for BODY_WAVES.')
    parts = {_family(o): o.guided[0]}
    if o.p is None:
        parts["Body integrals"] = o.branch_sum[0]
    elif body_waves == "combined":
        # Add complex displacements before taking the magnitude. Other
        # poles (including crossed-mode corrections) remain a separate term.
        parts["P + SV"] = o.p[0] + o.sv[0]
    else:
        parts.update({"P": o.p[0], "SV": o.sv[0]})
    parts["Other poles"] = o.additional_poles[0]
    return parts


colors = {
    "Direct": ink,
    "Rayleigh": blue,
    "Scholte": blue,
    "P": orange,
    "SV": green,
    "Other poles": violet,
    "Body integrals": green,
    "P + SV": green,
}


def valid_ratio(z, good):
    # Relative values are unreliable near zeros of the reference field.
    peak = np.max(np.abs(z[good]), initial=0.0)
    return good & (np.abs(z) > max(1.0e-10 * peak, 1.0e-300))


def omission(total, part, good):
    use = valid_ratio(total, good)
    delta = np.full(len(total), np.nan)
    # Compare magnitudes after subtracting the complex displacement component.
    delta[use] = 100 * (abs(total[use] - part[use]) / abs(total[use]) - 1)
    return delta


def line(ax, x, y, name, color, direct=False):
    if np.isfinite(y).any():
        ax.plot(
            x,
            y,
            label=name,
            color=color,
            lw=2.4 if direct else 1.65,
            ls="--" if direct else "-",
            marker={"P": "s", "SV": "^", "Other poles": "D", "P + SV": "^"}.get(
                name.replace("Omit ", ""), "o"
            ),
            ms=4.0,
            alpha=0.95,
        )


def _amplitude(ax, x, z, good, name, color, *, AMPLITUDE_SCALE):
    y = np.where(good & ((abs(z) > 0) | (AMPLITUDE_SCALE == "linear")), abs(z) * 1e9, np.nan)
    line(ax, x, y, name, color, name == "Direct")


def projected(ax, parts, total, good, j, r, f):
    # Signed projection of each complex term along the sum. Algebraic diagnostic,
    # not an energy fraction. Reject an unstable denominator near a response zero.
    ax.set_title(f"(d)  What adds to or opposes motion at {r:g} m?", loc="left", pad=25)
    if not valid_ratio(total, good)[j]:
        ax.text(
            0.5,
            0.5,
            "No reliable projection at this receiver",
            transform=ax.transAxes,
            ha="center",
        )
        return
    keys = [k for k, z in parts.items() if np.any(abs(z[good]) > 0)]
    values = np.asarray([100 * (parts[k][j] / total[j]).real for k in keys])
    if not len(keys):
        return
    y = np.arange(len(keys))
    low = min(0.0, np.min(values))
    high = max(100.0, np.max(values))
    width = high - low
    ax.set_xlim(low - (0.24 if low < 0 else 0.02) * width, high + 0.25 * width)
    ax.barh(y, values, color=[colors[k] for k in keys], height=0.49, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(keys)
    ax.set_ylim(len(keys) - 0.45, -0.55)
    ax.axvline(0, color=grey, lw=1.0)
    ax.axvline(100, color=grey, lw=0.9, ls=":")
    ax.set_xlabel("Signed contribution to the total (%)")
    for i, v in enumerate(values):
        ax.annotate(
            f"{v:+.2f}%",
            (v, i),
            xytext=(5 if v >= 0 else -5, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=9,
            weight="bold",
            color=ink,
        )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e0e9ee", lw=0.65)


def _plot_spectrum(spectrum, freq, results, j, parts, amplitude, body_waves="separate"):
    """Missing frequencies and rejected pairs remain gaps on the plotted line."""
    for key in [*parts, "Direct"]:
        trace = np.full(len(freq), np.nan + 0j)
        for i, fi in enumerate(freq):
            row = results.get(fi)
            if row is None or not row.receiver_accepted[0, j]:
                continue
            if key == "Direct":
                trace[i] = row.total[0, j]
            else:
                term = components(row, body_waves).get(key)
                if term is not None:
                    trace[i] = term[j]
        amplitude(spectrum, freq, trace, np.isfinite(trace), key, colors[key])


def _plot_modes(modes, f, r, offset, modal, good, o, amplitude):
    modes.set_title(f"(d)  {_family(o)} modes at {f:g} Hz", loc="left", pad=25)
    modes.set_xlabel("Source–receiver distance (m)")
    modes.axvline(r, color=grey, ls=":", lw=1)
    for i, z in enumerate(modal[:6]):
        amplitude(modes, offset, z, good, f"M{i}", plt.get_cmap("tab10")(i))
    if len(modal) > 6:
        amplitude(modes, offset, modal[6:].sum(0), good, "M6 and higher", grey)
    if len(modal) > 1:
        amplitude(modes, offset, o.guided[0], good, "All modes", ink)
    if modes.lines[1:]:
        modes.legend(loc="best", ncol=2, fontsize=8)
    else:
        modes.text(
            0.5,
            0.5,
            "No resolved guided mode",
            transform=modes.transAxes,
            ha="center",
        )


def _panel_layout(show_details):
    if not isinstance(show_details, (bool, np.bool_)):
        raise ValueError("Set SHOW_DETAILS to True or False without quotes.")
    if show_details:
        fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.9))
        fig.subplots_adjust(
            top=0.83, bottom=0.085, left=0.122, right=0.97, wspace=0.375, hspace=0.55
        )
    else:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.95))
        fig.subplots_adjust(top=0.70, bottom=0.15, left=0.077, right=0.965, wspace=0.26)
    return fig, list(axes.flat)


def _finish_panels(fig, amplitude_axes, AMPLITUDE_SCALE):
    left, spectrum = amplitude_axes[:2]
    for ax in amplitude_axes:
        if AMPLITUDE_SCALE == "linear":
            ax.set_ylim(bottom=0)
        elif ax.get_ylim()[1] / ax.get_ylim()[0] < 120:
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
    handles = {}
    for ax in (left, spectrum):
        h, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels, h))
        if not h:
            ax.text(0.5, 0.5, "No accepted data", transform=ax.transAxes, ha="center")
    fig.legend(
        handles.values(),
        ["Full motion" if k == "Direct" else k for k in handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.954 if len(fig.axes) == 4 else 0.93),
        ncol=max(1, len(handles)),
        frameon=False,
        fontsize=10,
    )


def _omitted_amplitudes(ax, parts, total, good, j, r):
    """Compare before and after at the same receiver, retaining relative phase."""
    ax.set_title(f"(c)  What remains without each term at {r:g} m?", loc="left", pad=25)
    if not good[j]:
        ax.text(0.5, 0.5, "Receiver excluded", ha="center", transform=ax.transAxes)
        return
    keys = [k for k, z in parts.items() if np.any(abs(z[good]) > 0)]
    labels = ["All terms"] + ["Without " + k.replace("P + SV", "P and SV") for k in keys]
    values = np.array([abs(total[j])] + [abs(total[j] - parts[k][j]) for k in keys]) * 1e9
    pos = np.arange(len(labels))
    ax.barh(pos, values, height=0.53, color=[ink] + [colors[k] for k in keys], zorder=2)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_xlim(0, 1.62 * max(values, default=0.0) or 1.0)
    ax.set_xlabel("Remaining amplitude (nm/N)")
    ax.axvline(values[0], color=ink, lw=1, ls=":", zorder=2.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e0e9ee", lw=0.65)
    for i, value in enumerate(values):
        label = f"{value:.3g}"
        if i:
            change = omission(total, parts[keys[i - 1]], good)[j]
            if np.isfinite(change):
                label += f"  ({change:+.1f}%)" if abs(change) < 1.0e4 else f"  ({change:+.1e}%)"
        ax.annotate(
            label,
            (value, i),
            xytext=(5, 0),
            textcoords="offset points",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            color=ink,
            weight="bold",
            fontsize=8.6,
            va="center",
        )


def _distance_changes(ax, parts, offset, total, good, r, f):
    ax.set_title(f"(c)  Effect of removing one term at {f:g} Hz", loc="left", pad=25)
    ax.set_ylabel("Change from full amplitude (%)")
    ax.set_xlabel("Distance from source (m)")
    ax.axhline(0, color=grey, lw=1.0)
    ax.axvline(r, color=grey, ls=":", lw=1)
    for key, z in parts.items():
        if np.any(abs(z[good]) > 0):
            line(ax, offset, omission(total, z, good), "Omit " + key, colors[key])
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", ncol=2, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No reliable change", ha="center", transform=ax.transAxes)


def _focus(ax, x, name, unit, y, scale):
    ax.axvline(x, color=grey, lw=1.0, ls=":", zorder=1)
    ax.text(
        x,
        1.015,
        f" {name} {x:g} {unit} ",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=ink,
        bbox={"facecolor": "#e2f1ee", "edgecolor": "none", "pad": 1.7},
    )
    if np.isfinite(y) and (y > 0 or scale == "linear"):
        ax.scatter([x], [y], facecolor="white", edgecolor=ink, s=53, lw=1.8, zorder=5)


def figure_panels(
    o,
    f,
    r,
    j,
    offset,
    freq,
    results,
    parts,
    total,
    direct,
    good,
    modal,
    detail,
    AMPLITUDE_SCALE,
    body_waves="separate",
    removal_view="receiver",
    show_details=False,
):
    amplitude = partial(_amplitude, AMPLITUDE_SCALE=AMPLITUDE_SCALE)
    if show_details and detail not in ("auto", "projection", "modes"):
        raise ValueError('DETAIL_PANEL must be "auto", "projection" or "modes".')
    if AMPLITUDE_SCALE not in ("log", "linear"):
        raise ValueError('AMPLITUDE_SCALE must be "log" or "linear".')
    if show_details and removal_view not in ("receiver", "distance"):
        raise ValueError('REMOVAL_VIEW must be "receiver" or "distance".')
    bars = detail == "projection" or (detail == "auto" and len(modal) <= 1)
    fig, axes = _panel_layout(show_details)
    left, spectrum = axes[:2]
    amplitude_axes = axes[:2]
    if show_details and not bars:
        amplitude_axes.append(axes[3])
    location = (
        f"Seabed under {o.water_depth_m:g} m of water" if o.water_depth_m else "Ground surface"
    )
    selected = abs(direct[j]) * 1e9 if good[j] else np.nan
    value = f"{selected:.4g} nm/N" if np.isfinite(selected) else "Excluded"
    fig.suptitle(
        f"{location}    ·    Vertical motion at {r:g} m and {f:g} Hz    ·    {value}",
        y=0.985,
        color=ink,
        weight="bold",
        fontsize=14,
    )
    for ax in axes:
        style(ax)
        ax.title.set_color(ink)
    left.set_title(f"(a)  How does motion vary with distance at {f:g} Hz?", loc="left", pad=25)
    spectrum.set_title(f"(b)  Which frequencies are strongest at {r:g} m?", loc="left", pad=25)
    left.set_xlabel("Distance from source (m)")
    spectrum.set_xlabel("Frequency (Hz)")
    for ax in amplitude_axes:
        ax.set_yscale(AMPLITUDE_SCALE)
        ax.set_ylabel("Amplitude (nm/N)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.4g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    for key, z in parts.items():
        if np.any(abs(z[good]) > 0):
            amplitude(left, offset, z, good, key, colors[key])
    amplitude(left, offset, direct, good, "Direct", ink)
    _plot_spectrum(spectrum, freq, results, j, parts, amplitude, body_waves)
    _focus(left, r, "Offset", "m", selected, AMPLITUDE_SCALE)
    _focus(spectrum, f, "Selected", "Hz", selected, AMPLITUDE_SCALE)
    if show_details:
        changes, modes = axes[2:]
        if removal_view == "distance":
            _distance_changes(changes, parts, offset, total, good, r, f)
        else:
            _omitted_amplitudes(changes, parts, total, good, j, r)
        if bars:
            projected(modes, parts, total, good, j, r, f)
        else:
            _plot_modes(modes, f, r, offset, modal, good, o, amplitude)
    _finish_panels(fig, amplitude_axes, AMPLITUDE_SCALE)
    return fig


def explore(
    hz,
    metres,
    freq,
    offset,
    results,
    *,
    detail="auto",
    scale="log",
    show_tables=True,
    body_waves="separate",
    removal_view="receiver",
    show_details=False,
):
    if any(
        isinstance(x, bool)
        or not isinstance(x, (int, float, np.integer, np.floating))
        or not np.isfinite(x)
        or x <= 0
        for x in (hz, metres)
    ):
        raise ValueError("VIEW_HZ and VIEW_OFFSET_M must be positive numbers without unit labels.")
    f = freq[np.argmin(abs(freq - hz))]
    j = int(np.argmin(abs(offset - metres)))
    r = offset[j]
    fig = None
    if f not in results:
        ui.notice(
            f"The calculation at {f:g} Hz failed. Set VIEW_HZ to a frequency that passed Step 3.",
            "warning",
        )
        return fig
    o = results[f]
    good = o.receiver_accepted[0]
    if not good.any():
        print(f"No offsets passed at {f:g} Hz. Choose another frequency.")
        return fig
    parts = components(o, body_waves)
    total = o.reconstructed[0]
    direct = o.total[0]
    print(f"Selected {f:g} Hz and {r:g} m")
    modal = o.guided_modes[0]
    fig = figure_panels(
        o,
        f,
        r,
        j,
        offset,
        freq,
        results,
        parts,
        total,
        direct,
        good,
        modal,
        detail,
        scale,
        body_waves,
        removal_view,
        show_details=show_details,
    )
    plt.show()
    if not good[j]:
        print("This receiver did not pass. Select another offset for the local breakdown.")
        return fig
    print(f"At {r:g} m the full amplitude is {abs(direct[j]) * 1e9:.5g} nm/N.")
    if not valid_ratio(total, good)[j]:
        print("The reconstructed signal is too close to zero for a reliable relative breakdown.")
        return fig
    rows = []
    for name, z in parts.items():
        if not np.any(abs(z[good]) > 0):
            continue
        q = z[j] / total[j]
        angle = f"{np.angle(q, deg=True):+.1f}°" if abs(q) > 1.0e-12 else "—"
        rows.append(
            [
                name,
                f"{abs(z[j]) * 1e9:.5g}",
                angle,
                f"{100 * q.real:+.2f}%",
                f"{omission(total, z, good)[j]:+.2f}%",
            ]
        )
    table(
        show_tables,
        [
            "Contribution",
            "Amplitude (nm/N)",
            "Phase vs sum",
            "Signed contribution",
            "Amplitude change if removed",
        ],
        rows,
    )
    print(
        f"Reconstructed amplitude {abs(total[j]) * 1e9:.5g} nm/N   •   relative residual {o.receiver_closure_error[0, j]:.2e}"
    )
    rows = []
    for i, (k, z) in enumerate(zip(o.wavenumbers[0], modal)):
        rows.append(
            [
                f"M{i}",
                f"{2 * np.pi * f / k.real:.2f}",
                f"{2 * np.pi / k.real:.3f}",
                f"{k.imag:.6g}",
                f"{abs(z[j]) * 1e9:.5g}",
            ]
        )
    table(
        show_tables,
        [
            f"{_family(o)} mode",
            "Phase speed (m/s)",
            "Wavelength (m)",
            "Attenuation (Np/m)",
            "Amplitude (nm/N)",
        ],
        rows,
    )
    return fig


def export_csv(path, freq, results, CONTOUR, soil, issues, offset, *, body_waves="separate"):
    water = soil.water
    fluid = [] if water is None else [water.depth, water.sound_speed, water.density]
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "Hz",
                "offset_m",
                "contour",
                "damping_law",
                "accepted",
                "closure",
                "quadrature",
                "term",
                "real_m_per_N",
                "imag_m_per_N",
                "amplitude_nm_per_N",
                "status",
                *(["water_depth_m", "water_speed_m_s", "water_density_kg_m3"] if fluid else []),
            ]
        )
        for f in freq:
            if f not in results:
                out.writerow(
                    [
                        f,
                        "",
                        CONTOUR,
                        soil.damping_model,
                        False,
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        issues[f],
                        *fluid,
                    ]
                )
                continue
            o = results[f]
            terms = components(o, body_waves)
            terms.update(
                {
                    "Reconstructed": o.reconstructed[0],
                    "Direct": o.total[0],
                    "Residual": o.residual[0],
                }
            )
            terms.update({f"M{i}": row for i, row in enumerate(o.guided_modes[0])})
            for j, r in enumerate(offset):
                valid = o.receiver_accepted[0, j]
                for label, z in terms.items():
                    vals = [z[j].real, z[j].imag, abs(z[j]) * 1e9] if valid else ["", "", ""]
                    out.writerow(
                        [
                            f,
                            r,
                            o.contour,
                            soil.damping_model,
                            valid,
                            o.receiver_closure_error[0, j],
                            o.receiver_quadrature_error[0, j],
                            label,
                            *vals,
                            "ok" if valid else "excluded",
                            *fluid,
                        ]
                    )


# Reject Windows device aliases even when users prepare a run on another OS.
_DEVICE_NAMES = {"CON", "NUL", "PRN", "AUX"} | {
    f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)
}


def save(
    EXPORT,
    CSV_NAME,
    output_parent,
    profile_figure,
    survey_figure,
    wave_figure,
    freq,
    results,
    CONTOUR,
    soil,
    issues,
    offset,
    progress,
    *,
    save_settings=None,
    body_waves="separate",
):
    if not isinstance(EXPORT, bool):
        raise ValueError("Use True or False for EXPORT.")
    if EXPORT:
        if wave_figure is None:
            raise ValueError("Select a frequency with accepted data in Step 4 before saving.")
        if (
            not isinstance(CSV_NAME, str)
            or any(char in CSV_NAME for char in ("/", "\\", ":"))
            or any(ord(ch) < 32 or ch in '<>"|?*' for ch in CSV_NAME)
            or CSV_NAME.split(".")[0].rstrip().upper() in _DEVICE_NAMES
            or Path(CSV_NAME).name != CSV_NAME
            or Path(CSV_NAME).suffix.lower() != ".csv"
        ):
            raise ValueError(
                "CSV_NAME needs a plain filename ending in .csv. Choose the folder in OUTPUT_FOLDER."
            )
        run_folder = ui.new_run_folder("wavefield", output_parent=output_parent)
        marker = run_folder / "INCOMPLETE.txt"
        marker.write_text(
            "Export did not finish. Rerun Step 5 before using these files.",
            encoding="utf-8",
        )
        images = [
            (profile_figure, "profile.png"),
            (survey_figure, "survey.png"),
            (wave_figure, "components.png"),
        ]
        progress.stage("Writing CSV", 0, 4)
        export_csv(
            run_folder / CSV_NAME,
            freq,
            results,
            CONTOUR,
            soil,
            issues,
            offset,
            body_waves=body_waves,
        )
        for index, (figure, filename) in enumerate(images, start=1):
            progress.stage("Saving " + filename, index, 4)
            ui.save_figure(figure, run_folder, filename)
        if save_settings is not None:
            save_settings(run_folder)
        marker.unlink()
        print("Results folder", run_folder.resolve())
        return run_folder
    return None
