"""Notebook workflows. Arguments are the executed controls and the previous step's products."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

import sripple as pm

from . import helpers as ui
from . import simulation as sim
from .session import summary
from .wavefield import Loading, property_panels


def simulation_profile(
    LAYERS,
    HALFSPACE,
    WATER_DEPTH_M,
    WATER_SOUND_SPEED_M_S,
    WATER_DENSITY_KG_M3,
    DAMPING_MODE,
    UNIFORM_DAMPING,
    DAMPING_MODEL,
    REFERENCE_FREQUENCY_HZ,
    CONVERT_TO_MODEL,
    PROFILE_MAX_DEPTH_M,
    SHOW_DENSITY_PANEL,
):
    profile = None
    profile = ui.make_profile(
        LAYERS,
        HALFSPACE,
        water_depth_m=WATER_DEPTH_M,
        water_sound_speed_m_s=WATER_SOUND_SPEED_M_S,
        water_density_kg_m3=WATER_DENSITY_KG_M3,
        damping_mode=DAMPING_MODE,
        uniform_damping=UNIFORM_DAMPING,
        damping_model=DAMPING_MODEL,
        reference_frequency_hz=REFERENCE_FREQUENCY_HZ,
    )
    if CONVERT_TO_MODEL is not None:
        profile = profile.convert_damping_model(CONVERT_TO_MODEL, REFERENCE_FREQUENCY_HZ)
    from .._waveform_checks import synthesis_damping

    synthesis_damping(profile, None)
    summary(profile, DAMPING_MODE)
    profile_figure = property_panels(profile, PROFILE_MAX_DEPTH_M, SHOW_DENSITY_PANEL)
    plt.show()
    return profile, profile_figure


def _survey_distances(figure, profile, checked):
    offsets = np.unique(np.concatenate([g["offset_m"] for g in checked]))
    # Keep the same geometry as the simulation, with the distances
    # used on the decomposition plots shown beside the physical x axis.
    x = np.unique(np.concatenate([g["x_m"] for g in checked]))
    gap = np.diff(x)
    spacing = (
        f"   ·   {gap[0]:g} m spacing"
        if len(gap) and np.allclose(gap, gap[0])
        else "   ·   Irregular spacing"
        if len(gap)
        else ""
    )
    extent = (
        f"Offsets {offsets[0]:g}–{offsets[-1]:g} m"
        if len(offsets) > 1
        else f"Offset {offsets[0]:g} m"
    )
    ax = figure.axes[0]
    ax.set_title(f"{ax.get_title()}   ·   {extent}{spacing}", y=1.0, pad=30)
    if not profile.water and not profile.layers:
        figure.set_figheight(3.1)


def geometry(
    profile,
    RECEIVER_GROUPS,
    SOURCE_X_M,
    SOURCE_DIRECTION,
    SHOW_IDENTICAL_RECEIVER_ROWS=False,
    SOURCE_DEPTH_M=0.0,
    *,
    show_distances=False,
):
    receiver_setup = None
    receiver_setup = sim.receiver_groups(
        profile,
        RECEIVER_GROUPS,
        SOURCE_X_M,
        source_depth_m=SOURCE_DEPTH_M,
        source_direction=SOURCE_DIRECTION,
    )
    geometry_figure = sim.plot_geometry(
        profile,
        RECEIVER_GROUPS,
        SOURCE_X_M,
        source_depth_m=SOURCE_DEPTH_M,
        source_direction=SOURCE_DIRECTION,
        show_identical_rows=SHOW_IDENTICAL_RECEIVER_ROWS,
    )
    if show_distances:
        _survey_distances(geometry_figure, profile, receiver_setup)
    plt.show()
    ui.table(
        "Receiver groups",
        ["Label", "Type", "Count", "Units", "Gauge (m)"],
        [
            [g["label"], g["type"], len(g["x_m"]), g["unit"], g["gauge_length_m"]]
            for g in receiver_setup
        ],
    )
    for spec, group in zip(RECEIVER_GROUPS, receiver_setup):
        if not np.array_equal(spec["x_m"], group["x_m"]):
            ui.notice(
                f"{group['label']} sorted by increasing receiver x. Check channel order before comparing records.",
                "warning",
            )
        if (
            np.ptp(group["x_m"]) == 0
            and np.size(spec.get("depth_m")) > 1
            and not np.array_equal(spec["depth_m"], group["depth_m"])
        ):
            ui.notice("Vertical string sorted by increasing depth. Check channel order.", "warning")
        r = group["offset_m"]
        print(
            f"{group['label']}   |   {len(r)} channels   |   z {group['depth_m'].min():g} to {group['depth_m'].max():g} m   |   horizontal offsets {min(r):g}–{max(r):g} m   |   {group['unit']}"
        )
    return receiver_setup, geometry_figure


def decomposition_geometry(profile, groups, source_x_m, direction, source_depth_m):
    """Use the simulation survey drawing and solve once per distinct radius."""
    if direction != "vertical" or source_depth_m != 0:
        raise ValueError(
            "Wavefield Decomposition needs SOURCE_DIRECTION = 'vertical' and SOURCE_DEPTH_M = 0. "
            "Use Synthetic Simulation for other sources."
        )
    for group in groups:
        if isinstance(group, dict) and (
            group.get("type") != "vertical_displacement"
            or np.any(np.asarray(group.get("depth_m", 0.0)) != 0)
        ):
            raise ValueError(
                "Use vertical_displacement with depth_m = 0 for every receiver. "
                "Use Synthetic Simulation for other sensors."
            )
    checked, figure = geometry(
        profile, groups, source_x_m, direction, SOURCE_DEPTH_M=source_depth_m, show_distances=True
    )
    radii = np.concatenate([g["offset_m"] for g in checked])
    offsets = np.unique(radii)
    if len(offsets) < len(radii):
        print(
            f"{len(radii)} receivers share {len(offsets)} distinct offsets. "
            "One vertical response is calculated per offset."
        )
    return offsets, figure


def force(
    SOURCE_KIND,
    RECORD_DURATION_S,
    SAMPLE_INTERVAL_S,
    MAX_FREQUENCY_HZ,
    PEAK_FORCE_N,
    SOURCE_CENTER_S,
    SOURCE_FREQUENCY_HZ,
    SOURCE_DURATION_S,
    CHIRP_START_HZ,
    CHIRP_END_HZ,
    ORMSBY_CORNERS_HZ,
    BAND_TAPER_FRACTION,
    SOURCE_AMPLITUDE_FLOOR,
    custom_source,
    CUSTOM_SOURCE_IS_PERIODIC,
    SOURCE_DIRECTION,
    profile,
    RECEIVER_GROUPS,
    SOURCE_X_M,
    SOURCE_DEPTH_M=0.0,
):
    source = None
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"^Insufficient frequency range[.]", category=UserWarning
        )
        source = pm.prepare_source(
            SOURCE_KIND,
            record_duration=RECORD_DURATION_S,
            sample_interval=SAMPLE_INTERVAL_S,
            max_frequency=MAX_FREQUENCY_HZ,
            peak_force=PEAK_FORCE_N,
            center_time=SOURCE_CENTER_S,
            frequency=SOURCE_FREQUENCY_HZ,
            duration=SOURCE_DURATION_S,
            chirp_start=CHIRP_START_HZ,
            chirp_end=CHIRP_END_HZ,
            ormsby_corners=ORMSBY_CORNERS_HZ,
            taper_fraction=BAND_TAPER_FRACTION,
            amplitude_floor=SOURCE_AMPLITUDE_FLOOR,
            custom=custom_source,
            custom_periodic=CUSTOM_SOURCE_IS_PERIODIC,
        )
    source_figure = sim.plot_source(source, source_direction=SOURCE_DIRECTION)
    plt.show()
    sampling_messages = sim.sampling_notes(
        profile,
        RECEIVER_GROUPS,
        source,
        SOURCE_X_M,
        source_depth_m=SOURCE_DEPTH_M,
        source_direction=SOURCE_DIRECTION,
    )
    ui.table(
        "Source used",
        ["Property", "Value"],
        [[k, v] for k, v in source.metadata.items() if k != "parameters"],
    )
    print(
        f"{len(source.time)} samples   |   Nyquist {0.5 / source.dt:g} Hz   |   peak force {np.max(abs(source.force)):.4g} N"
    )
    return source, source_figure, sampling_messages


def _modal_frequencies(active, minimum, stride):
    """Select only requested source frequencies before starting the waveform solve."""
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError(
            "MODAL_FREQUENCY_STRIDE must be a positive integer. Use 1 to calculate every active frequency."
        )
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, (int, float, np.integer, np.floating))
        or not 0 <= minimum < np.inf
    ):
        raise ValueError(
            f"MODAL_MIN_FREQUENCY_HZ must be a finite, nonnegative number. "
            f"Received {minimum!r}. Use 0 to start at the first active frequency."
        )
    if not len(active):
        raise ValueError(
            "No active source frequencies. Check the source spectrum before requesting modes."
        )
    selected = active[active >= minimum][::stride]
    if not len(selected):
        raise ValueError(
            f"MODAL_MIN_FREQUENCY_HZ is {minimum:g} Hz. The highest active source "
            f"frequency is {active[-1]:g} Hz. Lower the minimum or set RUN_MODAL_REFERENCE = False."
        )
    return selected


def _modal_solver_summary(result):
    """Count preliminary solves separately from the final check for each band."""
    trials = [
        row
        for band in result.diagnostics["accuracy"]["bands"]
        for row in band["solve_history"][:-1]
    ]
    total = sum(len(row["solver_used"]) for row in trials)
    reduced = sum(np.count_nonzero(row["solver_used"] == "reduced") for row in trials)
    retried = sum(np.count_nonzero(row["reduced_fallback_reason"]) for row in trials)
    return (
        f"Preliminary mode solves across all meshes: {reduced}/{total} used the reduced system. "
        f"Full-system fallbacks: {retried}. Final checks used the full system."
    )


def simulate(
    RUN_MODAL_REFERENCE,
    MODAL_FREQUENCY_STRIDE,
    profile,
    RECEIVER_GROUPS,
    source,
    SOURCE_X_M,
    SOURCE_DIRECTION,
    INTEGRATION_RTOL,
    MAX_REFINEMENTS,
    MAX_WAVENUMBER_SAMPLES,
    MAX_STAGE_SECONDS,
    response_cache,
    RUN_TIGHTER_CHECK,
    MODAL_MIN_FREQUENCY_HZ,
    RUN_DRY_COMPARISON,
    SOURCE_DEPTH_M=0.0,
):
    if RUN_DRY_COMPARISON and SOURCE_DEPTH_M < 0:
        raise ValueError("A suspended source requires water. Set RUN_DRY_COMPARISON = False.")
    if RUN_MODAL_REFERENCE and (
        SOURCE_DEPTH_M != 0 or any(np.any(g.get("depth_m", 0.0)) for g in RECEIVER_GROUPS)
    ):
        raise ValueError(
            "Modal reference amplitudes apply at the surface. Set RUN_MODAL_REFERENCE = False for depth runs."
        )
    if RUN_MODAL_REFERENCE:
        modal_frequencies = _modal_frequencies(
            source.active_frequencies, MODAL_MIN_FREQUENCY_HZ, MODAL_FREQUENCY_STRIDE
        )
    modal_figure = None
    simulation_result = None
    modal_reference = None
    dry_result = None
    progress = ui._Progress("Synthetic receiver responses")

    def report_progress(event):
        if event["phase"] == "synthetic_frequency_finished":
            prefix = (
                f"Group set {event['domain_index'] + 1}/{event['domain_count']} | "
                if event.get("domain_count", 1) > 1 else ""
            )
            status = "reused" if event.get("reused") else "solved"
            progress.text(
                f"{prefix}frequency {event['index'] + 1}/{event['count']} | {event['frequency']:g} Hz {status}"
            )

    try:
        simulation_result = sim.run_simulation(
            profile,
            RECEIVER_GROUPS,
            source,
            source_x_m=SOURCE_X_M,
            source_depth_m=SOURCE_DEPTH_M,
            source_direction=SOURCE_DIRECTION,
            rtol=INTEGRATION_RTOL,
            max_refine=MAX_REFINEMENTS,
            max_samples=MAX_WAVENUMBER_SAMPLES,
            max_seconds=MAX_STAGE_SECONDS,
            cache=response_cache,
            progress=report_progress,
        )
    except BaseException:
        progress.done("stopped; no new result accepted")
        raise
    progress.done(
        f"{simulation_result['solved_frequencies']} frequencies solved; "
        f"{simulation_result['reused_frequencies']} fully reused. "
        f"{simulation_result['solved_integrations']} integrations and "
        f"{simulation_result['reused_integrations']} cache hits in {simulation_result['elapsed_seconds']:.2f} s"
    )

    # Inspect the most expensive frequency. All stages and frequencies are exported.
    integration_summary = sim.integration_summary(simulation_result, count=1)
    for row in integration_summary:
        print(
            "{frequency_hz:g} Hz | {intervals} integration samples | {stage} | {component} at {offset_m:g} m | "
            "{refinements} refinements | last change {relative_change:.3g}".format(**row)
        )

    # INTERNAL optional verification / comparisons; edit switches in the first cell.
    if simulation_result is None:
        raise RuntimeError("Run the simulation successfully first.")
    modal_reference = None
    dry_result = None
    if RUN_TIGHTER_CHECK:
        with Loading("Repeating selected frequencies with tighter tolerances"):
            tighter_report = sim.tighter_check(
                simulation_result, max_seconds=MAX_STAGE_SECONDS, max_samples=MAX_WAVENUMBER_SAMPLES
            )
        ui.table(
            "Extra tighter integration",
            ["Group", "Largest relative change"],
            [[k, f"{v:.3g}"] for k, v in tighter_report["relative_changes"].items()],
        )
        ui.notice("Extra tighter-integration comparison passed.", "success")
    if RUN_MODAL_REFERENCE:
        if len(modal_frequencies) == 1:
            print(f"Mode calculation at {modal_frequencies[0]:g} Hz only.")
        else:
            print(
                f"Mode calculation: {len(modal_frequencies)} active frequencies "
                f"from {modal_frequencies[0]:g} to {modal_frequencies[-1]:g} Hz."
            )
        if simulation_result["source_direction"] == "transverse":
            modal_reference = ui.run_love_modes(
                simulation_result["profile"], modal_frequencies, max_seconds=MAX_STAGE_SECONDS
            )
            from sripple.plotting import plot_love_modes

            modal_figure = plot_love_modes(modal_reference)
        else:
            modal_reference = ui.run_modes(
                simulation_result["profile"],
                modal_frequencies,
                source_direction=simulation_result["source_direction"],
                accuracy_checks=True,
                max_seconds=MAX_STAGE_SECONDS,
            )
            print(_modal_solver_summary(modal_reference))
            from sripple import RunControl, track_branches

            modal_reference = track_branches(
                modal_reference, control=RunControl(max_seconds=MAX_STAGE_SECONDS)
            )
            reference_sensor = simulation_result["groups"][0]
            modal_figure = ui.plot_modal_results(
                modal_reference, reference_sensor["component"], reference_sensor["gauge_length_m"]
            )
        plt.show()
    if RUN_DRY_COMPARISON:
        dry_groups = [
            {
                "label": g["label"],
                "type": g["type"],
                "x_m": g["x_m"],
                "depth_m": g["depth_m"],
                "gauge_length_m": g["gauge_length_m"],
            }
            for g in simulation_result["groups"]
            if g["component"] != "p"
        ]
        if dry_groups:
            wet_profile = simulation_result["profile"]
            dry_profile = replace(wet_profile, water=None)
            with Loading("Running the dry comparison"):
                dry_result = sim.run_simulation(
                    dry_profile,
                    dry_groups,
                    simulation_result["source"],
                    source_x_m=simulation_result["source_x_m"],
                    source_depth_m=SOURCE_DEPTH_M,
                    source_direction=simulation_result["source_direction"],
                    rtol=INTEGRATION_RTOL,
                    max_refine=MAX_REFINEMENTS,
                    max_samples=MAX_WAVENUMBER_SAMPLES,
                    max_seconds=MAX_STAGE_SECONDS,
                    cache=response_cache,
                )
            ui.notice(
                "Dry comparison complete. Pressure groups are excluded because they require water."
            )
        else:
            ui.notice(
                "Dry comparison skipped: all selected receivers measure water pressure.", "warning"
            )
    return simulation_result, dry_result, modal_reference, modal_figure, integration_summary


def records(
    simulation_result,
    TIME_LIMITS_S,
    POSITION_LIMITS_M,
    WATERFALL_NORMALIZATION,
    MAX_DISPLAYED_TRACES,
    dry_result,
):
    if simulation_result is None:
        raise RuntimeError("Run the simulation successfully first.")
    waterfall_figures, dry_figures = [], []
    for group in simulation_result["groups"]:
        fig = sim.plot_waterfall(
            group,
            time_limits=TIME_LIMITS_S,
            position_limits=POSITION_LIMITS_M,
            normalization=WATERFALL_NORMALIZATION,
            max_traces=MAX_DISPLAYED_TRACES,
        )
        waterfall_figures.append(fig)
        plt.show()
    if dry_result is not None:
        for group in dry_result["groups"]:
            fig = sim.plot_waterfall(
                group,
                time_limits=TIME_LIMITS_S,
                position_limits=POSITION_LIMITS_M,
                normalization=WATERFALL_NORMALIZATION,
                max_traces=MAX_DISPLAYED_TRACES,
            )
            dry_figures.append(fig)
            fig.suptitle("Dry comparison - " + group["label"])
            plt.show()
    return waterfall_figures, dry_figures


def images(
    SHOW_DISPERSION_IMAGES,
    simulation_result,
    IMAGE_VELOCITY_MIN_M_S,
    IMAGE_VELOCITY_MAX_M_S,
    IMAGE_VELOCITY_STEP_M_S,
    modal_reference,
    IMAGE_MIN_APERTURE_WAVELENGTHS,
    IMAGE_STEERING="cylindrical",
    IMAGE_WEIGHTING="none",
    IMAGE_NORMALIZE_TRACES=True,
):
    dispersion_outputs = []
    if SHOW_DISPERSION_IMAGES:
        for group in simulation_result["groups"]:
            output = sim.plot_dispersion(
                group,
                simulation_result["frequency_hz"],
                velocity_min=IMAGE_VELOCITY_MIN_M_S,
                velocity_max=IMAGE_VELOCITY_MAX_M_S,
                velocity_step=IMAGE_VELOCITY_STEP_M_S,
                modal=modal_reference,
                min_aperture_wavelengths=IMAGE_MIN_APERTURE_WAVELENGTHS,
                steering=IMAGE_STEERING,
                weighting=IMAGE_WEIGHTING,
                normalize_traces=IMAGE_NORMALIZE_TRACES,
            )
            dispersion_outputs.append(output)
            if output is not None:
                plt.show()
    return dispersion_outputs


def save_simulation(
    simulation_result,
    WAVEFORM_FORMATS,
    WAVEFORM_GROUPS,
    profile_figure,
    geometry_figure,
    source_figure,
    waterfall_figures,
    dispersion_outputs,
    modal_reference,
    modal_figure,
    dry_result,
    dry_figures,
    *,
    output_parent,
    save_settings=None,
):
    if simulation_result is None:
        raise RuntimeError("No successful simulation to save.")
    run_folder = ui.new_run_folder("synthetic_simulation", output_parent=output_parent)
    marker = run_folder / "INCOMPLETE.txt"
    marker.write_text(
        "Export did not finish. Rerun Step 7 before using these files.", encoding="utf-8"
    )
    with Loading("Saving simulation") as progress:
        progress.stage("Writing receiver records")
        export_metadata = sim.export_simulation(
            simulation_result,
            run_folder,
            waveform_formats=WAVEFORM_FORMATS,
            waveform_groups=WAVEFORM_GROUPS,
        )
        progress.stage("Saving figures")
        for name, fig in [
            ("profile.png", profile_figure),
            ("geometry.png", geometry_figure),
            ("source.png", source_figure),
        ]:
            ui.save_figure(fig, run_folder, name)
        for i, fig in enumerate(waterfall_figures):
            ui.save_figure(fig, run_folder, f"waterfall_group_{i}.png")
        for i, output in enumerate(dispersion_outputs):
            if output is not None:
                ui.save_figure(output[0], run_folder, f"dispersion_group_{i}.png")
                np.savez_compressed(run_folder / f"dispersion_group_{i}.npz", **output[1])
        if modal_reference is not None:
            progress.stage("Saving the modal reference")
            if simulation_result["source_direction"] == "transverse":
                ui.export_love(modal_reference, run_folder)
            else:
                ui.export_modes(modal_reference, run_folder)
            ui.save_figure(modal_figure, run_folder, "modal_reference.png")
        if dry_result is not None:
            progress.stage("Saving the dry comparison")
            dry_folder = run_folder / "dry_comparison"
            dry_folder.mkdir()
            for i, fig in enumerate(dry_figures):
                ui.save_figure(fig, dry_folder, f"waterfall_group_{i}.png")
            sim.export_simulation(dry_result, dry_folder)
            if WAVEFORM_FORMATS and export_metadata.get("waveform_export", {}).get("groups"):
                labels = {g["label"] for g in export_metadata["waveform_export"]["groups"]}
                dry_ids = [i for i, g in enumerate(dry_result["groups"]) if g["label"] in labels]
                if dry_ids:
                    sim.save_waveforms(dry_result, dry_folder, WAVEFORM_FORMATS, dry_ids)
        if save_settings is not None:
            progress.stage("Saving notebook settings")
            save_settings(run_folder)
        marker.unlink()
    ui.notice("Native simulation verified in " + str(run_folder), "success")
    return run_folder, export_metadata
