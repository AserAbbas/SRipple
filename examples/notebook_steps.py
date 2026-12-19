"""Notebook workflows. Arguments are the executed controls and the previous step's products."""
from dataclasses import replace
from pathlib import Path
import csv
import html
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, HTML
import sripple as pm
import notebook_helpers as ui
import simulation_helpers as sim
from notebook_session import grid, summary


PROFILE_NAMES = ("custom", "water_reversal", "dry_reversal", "dry_halfspace", "dry_layer")


def profile_inputs(name, layers, halfspace, water_depth_m):
    """Select fresh example inputs, keeping the editable custom values intact.

    The paired reversal models use the original Synthetic Simulation solids.
    The half-space and single layer follow the material parameters exercised
    in test_continuum.py and test_love_transverse.py, with 2% P and S loss.
    Speeds are interpreted according to the damping law selected in Step 1.
    """
    if not isinstance(name, str) or name not in PROFILE_NAMES:
        raise ValueError(f"PROFILE_NAME = {name!r}. Choose one of {', '.join(PROFILE_NAMES)}. "
                         "Use 'custom' to apply your own layers, half-space and water depth.")
    if name == "custom":
        return layers, halfspace, water_depth_m
    if name in ("water_reversal", "dry_reversal"):
        return [
            dict(thickness=6., vs=250., vp=1600., density=1900., dp=.005, ds=.03),
            dict(thickness=8., vs=130., vp=1520., density=1700., dp=.006, ds=.04),
        ], dict(vs=350., vp=1750., density=1950., dp=.003, ds=.015), (
            10. if name == "water_reversal" else None)
    soft = dict(vs=200., vp=400., density=1800., dp=.02, ds=.02)
    if name == "dry_halfspace":
        return [], soft, None
    return [dict(thickness=10., **soft)], dict(vs=400., vp=800., density=2000.,
                                               dp=.02, ds=.02), None


def simulation_profile(
    LAYERS, HALFSPACE, WATER_DEPTH_M, WATER_SOUND_SPEED_M_S, WATER_DENSITY_KG_M3, DAMPING_MODE,
    UNIFORM_DAMPING, DAMPING_MODEL, REFERENCE_FREQUENCY_HZ, CONVERT_TO_MODEL,
    PROFILE_MAX_DEPTH_M, SHOW_DENSITY_PANEL):
    profile = None
    profile = ui.make_profile(LAYERS, HALFSPACE, water_depth_m=WATER_DEPTH_M,
        water_sound_speed_m_s=WATER_SOUND_SPEED_M_S, water_density_kg_m3=WATER_DENSITY_KG_M3,
        damping_mode=DAMPING_MODE, uniform_damping=UNIFORM_DAMPING,
        damping_model=DAMPING_MODEL, reference_frequency_hz=REFERENCE_FREQUENCY_HZ)
    if CONVERT_TO_MODEL is not None:
        profile = profile.convert_damping_model(CONVERT_TO_MODEL, REFERENCE_FREQUENCY_HZ)
    if profile.min_damping(0.) <= 0:
        raise ValueError("Synthetic integration requires positive damping in every solid. Set dp and ds above zero or use uniform damping.")
    summary(profile, DAMPING_MODE)
    profile_figure = ui.plot_profile_panels(profile, PROFILE_MAX_DEPTH_M, include_density=SHOW_DENSITY_PANEL)
    plt.show()
    return profile, profile_figure


def geometry(profile, RECEIVER_GROUPS, SOURCE_X_M, SOURCE_DIRECTION):
    receiver_setup = None
    receiver_setup = sim.receiver_groups(profile, RECEIVER_GROUPS, SOURCE_X_M, source_direction=SOURCE_DIRECTION)
    geometry_figure = sim.plot_geometry(profile, RECEIVER_GROUPS, SOURCE_X_M, source_direction=SOURCE_DIRECTION)
    plt.show()
    ui.table("Receiver groups", ["Label", "Type", "Count", "Units", "Gauge (m)"],
        [[g["label"], g["type"], len(g["x_m"]), g["unit"], g["gauge_length_m"]] for g in receiver_setup])
    for spec, group in zip(RECEIVER_GROUPS, receiver_setup):
        if not np.array_equal(spec['x_m'],group['x_m']):
            ui.notice(f"{group['label']} sorted by increasing receiver x. Check channel order before comparing records.", 'warning')
        r=group['offset_m']
        print(f"{group['label']}   |   {len(r)} channels   |   offsets {min(r):g}–{max(r):g} m   |   {group['unit']}")
    return receiver_setup, geometry_figure


def force(
    SOURCE_KIND, RECORD_DURATION_S, SAMPLE_INTERVAL_S, MAX_FREQUENCY_HZ, PEAK_FORCE_N,
    SOURCE_CENTER_S, SOURCE_FREQUENCY_HZ, SOURCE_DURATION_S, CHIRP_START_HZ, CHIRP_END_HZ,
    ORMSBY_CORNERS_HZ, BAND_TAPER_FRACTION, SOURCE_AMPLITUDE_FLOOR, custom_source,
    CUSTOM_SOURCE_IS_PERIODIC, SOURCE_DIRECTION, profile, RECEIVER_GROUPS, SOURCE_X_M):
    source = None
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"^Insufficient frequency range[.]", category=UserWarning)
        source = pm.prepare_source(SOURCE_KIND, record_duration=RECORD_DURATION_S,
            sample_interval=SAMPLE_INTERVAL_S, max_frequency=MAX_FREQUENCY_HZ, peak_force=PEAK_FORCE_N,
            center_time=SOURCE_CENTER_S, frequency=SOURCE_FREQUENCY_HZ, duration=SOURCE_DURATION_S,
            chirp_start=CHIRP_START_HZ, chirp_end=CHIRP_END_HZ, ormsby_corners=ORMSBY_CORNERS_HZ,
            taper_fraction=BAND_TAPER_FRACTION, amplitude_floor=SOURCE_AMPLITUDE_FLOOR,
            custom=custom_source, custom_periodic=CUSTOM_SOURCE_IS_PERIODIC)
    source_figure = sim.plot_source(source, source_direction=SOURCE_DIRECTION)
    plt.show()
    sampling_messages = sim.sampling_notes(profile, RECEIVER_GROUPS, source, SOURCE_X_M, source_direction=SOURCE_DIRECTION)
    ui.table("Source used", ["Property", "Value"], [[k, v] for k, v in source.metadata.items() if k != "parameters"])
    print(f'{len(source.time)} samples   |   Nyquist {0.5/source.dt:g} Hz   |   peak force {np.max(abs(source.force)):.4g} N')
    return source, source_figure, sampling_messages


def simulate(
    RUN_MODAL_REFERENCE, MODAL_FREQUENCY_STRIDE, profile, RECEIVER_GROUPS, source, SOURCE_X_M,
    SOURCE_DIRECTION, INTEGRATION_RTOL, MAX_REFINEMENTS, MAX_WAVENUMBER_SAMPLES,
    MAX_STAGE_SECONDS, response_cache, RUN_TIGHTER_CHECK, MODAL_MIN_FREQUENCY_HZ,
    RUN_DRY_COMPARISON):
    if RUN_MODAL_REFERENCE and (isinstance(MODAL_FREQUENCY_STRIDE,bool) or not isinstance(MODAL_FREQUENCY_STRIDE,(int,np.integer)) or MODAL_FREQUENCY_STRIDE<1):
        raise ValueError('MODAL_FREQUENCY_STRIDE must be a positive integer. Use 1 to calculate every active frequency.')
    modal_figure = None
    simulation_result = None
    modal_reference = None
    dry_result = None
    run_folder = None
    dispersion_outputs = []
    progress = ui._Progress("Synthetic receiver responses")
    def report_progress(event):
        if event["phase"] == "synthetic_frequency_finished":
            progress.text(f'{event["index"] + 1}/{event["count"]} new frequencies; {event["frequency"]:g} Hz')
    try:
        simulation_result = sim.run_simulation(profile, RECEIVER_GROUPS, source,
            source_x_m=SOURCE_X_M, source_direction=SOURCE_DIRECTION, rtol=INTEGRATION_RTOL, max_refine=MAX_REFINEMENTS,
            max_samples=MAX_WAVENUMBER_SAMPLES, max_seconds=MAX_STAGE_SECONDS,
            cache=response_cache, progress=report_progress)
    except BaseException:
        progress.done("stopped; no new result accepted")
        raise
    progress.done(f'{simulation_result["solved_frequencies"]} frequencies solved; '
        f'{simulation_result["reused_frequencies"]} reused; {simulation_result["elapsed_seconds"]:.2f} s')

    # Inspect the most expensive frequency. All stages and frequencies are exported.
    integration_summary = sim.integration_summary(simulation_result, count=1)
    for row in integration_summary:
        print("{frequency_hz:g} Hz | {intervals} intervals | {stage} | {component} at {offset_m:g} m | "
              "{refinements} refinements | last change {relative_change:.3g}".format(**row))

    # INTERNAL optional verification / comparisons; edit switches in the first cell.
    if simulation_result is None:
        raise RuntimeError("Run the simulation successfully first.")
    modal_reference = None
    dry_result = None
    if RUN_TIGHTER_CHECK:
        tighter_report = sim.tighter_check(simulation_result, max_seconds=MAX_STAGE_SECONDS,
            max_samples=MAX_WAVENUMBER_SAMPLES)
        ui.table("Extra tighter integration", ["Group", "Largest relative change"],
            [[k, f"{v:.3g}"] for k, v in tighter_report["relative_changes"].items()])
        ui.notice("Extra tighter-integration comparison passed.", "success")
    if RUN_MODAL_REFERENCE:
        active_frequencies = simulation_result["frequency_hz"]
        modal_frequencies = active_frequencies[active_frequencies >= MODAL_MIN_FREQUENCY_HZ][::MODAL_FREQUENCY_STRIDE]
        if len(modal_frequencies) == 0:
            modal_frequencies = active_frequencies[[np.argmax(abs(simulation_result["source"].spectrum[simulation_result["source"].active]))]]
        if simulation_result["source_direction"] == "transverse":
            modal_reference = ui.run_love_modes(simulation_result["profile"], modal_frequencies,
                max_seconds=MAX_STAGE_SECONDS)
            from sripple.plotting import plot_love_modes
            modal_figure = plot_love_modes(modal_reference)
        else:
            modal_reference = ui.run_modes(simulation_result["profile"], modal_frequencies, source_direction=simulation_result["source_direction"],
                accuracy_checks=True, max_seconds=MAX_STAGE_SECONDS)
            from sripple import track_branches, RunControl
            modal_reference = track_branches(modal_reference, control=RunControl(max_seconds=MAX_STAGE_SECONDS))
            reference_sensor = simulation_result["groups"][0]
            modal_figure = ui.plot_modal_results(modal_reference, reference_sensor["component"], reference_sensor["gauge_length_m"])
        plt.show()
    if RUN_DRY_COMPARISON:
        dry_groups = [dict(label=g["label"], type=g["type"], x_m=g["x_m"], gauge_length_m=g["gauge_length_m"])
            for g in simulation_result["groups"] if g["component"] != "p"]
        if dry_groups:
            wet_profile = simulation_result["profile"]
            dry_profile = replace(wet_profile, water=None)
            dry_result = sim.run_simulation(dry_profile, dry_groups, simulation_result["source"], source_x_m=simulation_result["source_x_m"], source_direction=simulation_result["source_direction"],
                rtol=INTEGRATION_RTOL, max_refine=MAX_REFINEMENTS, max_samples=MAX_WAVENUMBER_SAMPLES,
                max_seconds=MAX_STAGE_SECONDS, cache=response_cache)
            ui.notice("Dry comparison complete. Pressure groups are excluded because they require water.")
        else:
            ui.notice("Dry comparison skipped: all selected receivers measure water pressure.", "warning")
    return simulation_result, dry_result, modal_reference, modal_figure, integration_summary


def records(
    simulation_result, TIME_LIMITS_S, POSITION_LIMITS_M, WATERFALL_NORMALIZATION,
    MAX_DISPLAYED_TRACES, dry_result):
    if simulation_result is None:
        raise RuntimeError("Run the simulation successfully first.")
    waterfall_figures, dry_figures = [], []
    for group in simulation_result["groups"]:
        fig = sim.plot_waterfall(group, time_limits=TIME_LIMITS_S, position_limits=POSITION_LIMITS_M,
            normalization=WATERFALL_NORMALIZATION, max_traces=MAX_DISPLAYED_TRACES)
        waterfall_figures.append(fig)
        plt.show()
    if dry_result is not None:
        for group in dry_result["groups"]:
            fig = sim.plot_waterfall(group, time_limits=TIME_LIMITS_S,
                position_limits=POSITION_LIMITS_M, normalization=WATERFALL_NORMALIZATION,
                max_traces=MAX_DISPLAYED_TRACES)
            dry_figures.append(fig)
            fig.suptitle("Dry comparison - " + group["label"])
            plt.show()
    return waterfall_figures, dry_figures


def images(
    SHOW_DISPERSION_IMAGES, simulation_result, IMAGE_VELOCITY_MIN_M_S, IMAGE_VELOCITY_MAX_M_S,
    IMAGE_VELOCITY_STEP_M_S, modal_reference, IMAGE_MIN_APERTURE_WAVELENGTHS):
    dispersion_outputs = []
    if SHOW_DISPERSION_IMAGES:
        for group in simulation_result["groups"]:
            output = sim.plot_dispersion(group, simulation_result["frequency_hz"],
                velocity_min=IMAGE_VELOCITY_MIN_M_S, velocity_max=IMAGE_VELOCITY_MAX_M_S,
                velocity_step=IMAGE_VELOCITY_STEP_M_S, modal=modal_reference,
                min_aperture_wavelengths=IMAGE_MIN_APERTURE_WAVELENGTHS)
            dispersion_outputs.append(output)
            if output is not None:
                plt.show()
    return dispersion_outputs


def save_simulation(
    simulation_result, WAVEFORM_FORMATS, WAVEFORM_GROUPS, profile_figure,
    geometry_figure, source_figure, waterfall_figures, dispersion_outputs, modal_reference,
    modal_figure, dry_result, dry_figures, *, output_parent):
    if simulation_result is None:
        raise RuntimeError("No successful simulation to save.")
    run_folder = ui.new_run_folder("synthetic_simulation", output_parent=output_parent)
    export_metadata = sim.export_simulation(simulation_result, run_folder,
        waveform_formats=WAVEFORM_FORMATS, waveform_groups=WAVEFORM_GROUPS)
    for name, fig in [('profile.png',profile_figure),('geometry.png',geometry_figure),('source.png',source_figure)]:
        ui.save_figure(fig,run_folder,name)
    for i, fig in enumerate(waterfall_figures):
        ui.save_figure(fig,run_folder,f"waterfall_group_{i}.png")
    for i, output in enumerate(dispersion_outputs):
        if output is not None:
            ui.save_figure(output[0], run_folder, f"dispersion_group_{i}.png")
            np.savez_compressed(run_folder / f"dispersion_group_{i}.npz", **output[1])
    if modal_reference is not None:
        if simulation_result["source_direction"] == "transverse":
            ui.export_love(modal_reference, run_folder)
        else:
            ui.export_modes(modal_reference, run_folder)
        ui.save_figure(modal_figure, run_folder, "modal_reference.png")
    if dry_result is not None:
        dry_folder = run_folder / "dry_comparison"
        dry_folder.mkdir()
        for i, fig in enumerate(dry_figures):
            ui.save_figure(fig,dry_folder,f"waterfall_group_{i}.png")
        sim.export_simulation(dry_result, dry_folder)
        if WAVEFORM_FORMATS and export_metadata.get("waveform_export", {}).get("groups"):
            labels = {g["label"] for g in export_metadata["waveform_export"]["groups"]}
            dry_ids = [i for i, g in enumerate(dry_result["groups"]) if g["label"] in labels]
            if dry_ids:
                sim.save_waveforms(dry_result, dry_folder, WAVEFORM_FORMATS, dry_ids)
    ui.notice("Native simulation verified in " + str(run_folder), "success")
    return run_folder, export_metadata
