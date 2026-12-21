"""Marine separation checks. Compare the sum and its constituent terms separately."""

import csv
from dataclasses import replace

import numpy as np
import pytest

import sripple as sr
from sripple import decomposition as dc
from sripple.notebook import wavefield as ui


def model(depth=10.0, law="hysteretic"):
    return sr.SeabedProfile(
        (),
        sr.HalfSpace(350.0, 1750.0, 1950.0, 0.003, 0.015),
        sr.Water(depth),
        damping_model=law,
        reference_frequency_hz=None if law == "hysteretic" else 20.0,
    )


@pytest.mark.parametrize("law", ["hysteretic", "kelvin_voigt", "kjartansson"])
def test_independent_synthesis_and_mode_selection(law):
    soil = model(law=law)
    r = [40.0, 5.0, 5.0, 80.0]
    out = sr.decompose_wavefield(soil, [20.0, 10.0, 20.0], r)
    ref = sr.synthetic_sensor_records(
        soil, [20.0, 10.0, 20.0], r, components="uz", rtol=1e-6
    )
    assert out.receiver_accepted.all() and out.rayleigh is None
    assert out.water_depth_m == 10.0
    np.testing.assert_allclose(out.total, ref["uz"], rtol=3e-6)
    np.testing.assert_allclose(out.reconstructed, out.total, rtol=1e-4)
    np.testing.assert_array_equal(out.scholte, out.guided)
    np.testing.assert_array_equal(out.scholte[0], out.scholte[-1])
    np.testing.assert_array_equal(out.scholte[:, 1], out.scholte[:, 2])
    view = out.compare_wavefields(n_modes=1)
    np.testing.assert_allclose(view.scholte + view.omitted_scholte, out.scholte)
    np.testing.assert_allclose(
        view.guided_plus_branches + out.additional_poles, out.total, rtol=1e-4
    )
    assert np.max(abs(out.additional_poles / out.total)) > 0.01


def test_cut_adjacent_pole_and_water_resonances():
    soil = replace(
        model(30.0, "kjartansson"),
        layers=(
            sr.Layer(6.0, 250.0, 1600.0, 1900.0, 0.005, 0.03),
            sr.Layer(8.0, 130.0, 1520.0, 1700.0, 0.006, 0.04),
        ),
    )
    r = [5.0, 20.0, 40.0, 80.0]
    out = sr.decompose_wavefield(soil, 20.0, r, retry=False)
    assert out.receiver_accepted.all() and not out.retried.any()
    np.testing.assert_allclose(out.reconstructed, out.total, rtol=1e-4)
    view = out.compare_wavefields(1)
    np.testing.assert_array_equal(view.guided, out.fundamental)
    assert np.any(abs(view.omitted_scholte) > 0)


def test_water_sonic_limit_and_cavity_zero():
    wet = model(30.0)
    w = 2 * np.pi * 20
    kw = w / wet.water.sound_speed
    k = np.array([kw, np.sqrt(kw**2 - (np.pi / 60) ** 2), 1.0e3])
    C, P, _ = dc._fluid_pair(wet.water, w, k)
    assert np.isfinite(P).all()
    assert P[0] / C[0] == pytest.approx(wet.water.density * w * w * 30.0)
    g = dc._response(wet, w, k[:2], 0.0)
    assert np.isfinite(g).all() and abs(g[1]) < 1e-10 * abs(g[0])


def test_paths_and_dry_limit():
    wet = model().elastic()
    r = [5.0, 20.0, 80.0]
    a, b, c = [
        sr.decompose_wavefield(wet, 20.0, r, contour=path)
        for path in ("inclined", "vertical", "elastic")
    ]
    assert c.p is None and c.sv is None
    for other in (b, c):
        np.testing.assert_allclose(a.guided, other.guided, rtol=1e-6)
        np.testing.assert_allclose(a.reconstructed, other.reconstructed, rtol=1e-4)
    dry = sr.decompose_wavefield(replace(wet, water=None), 20.0, r)
    thin = sr.decompose_wavefield(replace(wet, water=sr.Water(1.0e-6)), 20.0, r)
    np.testing.assert_allclose(dry.total, thin.total, rtol=3e-6)
    assert dry.scholte is None


def test_dong_2021_table_1():
    # Only the fundamental is compared to Fig. 3. The text gives rounded
    # high-frequency values of 432 m/s with water and 475 m/s on land.
    m = sr.SeabedProfile(
        (sr.Layer(70.0, 500.0, 1800.0, 1500.0), sr.Layer(50.0, 800.0, 2400.0, 1900.0)),
        sr.HalfSpace(1200.0, 2800.0, 2300.0),
        sr.Water(100.0),
    )
    speeds = 2 * np.pi * 5 / dc._modes(m, 5.0, 0.0).real
    assert len(speeds) == 3
    assert speeds[0] == pytest.approx(438.5, abs=2.0)
    # Separate check of the higher modes using the published layer table.
    from disba import PhaseDispersion

    layers = np.array(
        [
            [100.0, 1500.0, 0.0, 1000.0],
            [70.0, 1800.0, 500.0, 1500.0],
            [50.0, 2400.0, 800.0, 1900.0],
            [0.0, 2800.0, 1200.0, 2300.0],
        ]
    )
    other = PhaseDispersion(*(layers.T / 1000.0), algorithm="dunkin", dc=0.0001)
    for rank, speed in enumerate(speeds):
        v = other(np.array([0.2]), mode=rank, wave="rayleigh").velocity[0] * 1000.0
        assert speed == pytest.approx(v, abs=0.005)
    assert 2 * np.pi * 20 / dc._modes(m, 20.0, 0.0)[0].real == pytest.approx(
        432.0, abs=1.0
    )


@pytest.mark.parametrize("value", [False, 0.0, -3.0, np.inf, "3"])
def test_water_control_error(value):
    with pytest.raises(ValueError, match="WATER_DEPTH_M"):
        ui.make_model(
            [(None, 200.0, 400.0, 1800.0, 1.0, 1.0)],
            "inclined",
            "hysteretic",
            20.0,
            water_depth=value,
        )


def test_csv_labels(tmp_path):
    soil = model()
    output = sr.decompose_wavefield(soil, 20.0, 5.0)
    file = tmp_path / "seabed.csv"
    ui.export_csv(file, [20], {20: output}, "inclined", soil, {}, [5.0])
    with file.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {t["term"] for t in rows} >= {"Scholte", "P", "SV", "Other poles", "Direct"}
    assert all(float(t["water_depth_m"]) == 10.0 for t in rows)


@pytest.mark.parametrize("layered", [False, True])
def test_seabed_residue_state_space(layered):
    # Independently evaluate the complex residue by a small circular contour
    # around each root of the first-order displacement/traction formulation.
    import _state_space_reference as state
    from scipy.special import hankel1

    p = model()
    if layered:
        p = replace(p, layers=(sr.Layer(4.0, 200.0, 1100.0, 1700.0, 0.007, 0.02),))
    r = np.array([5.0, 20.0, 40.0])
    for f in (10.0, 20.0, 30.0):
        w = 2 * np.pi * f
        for k in dc._modes(p, f, 0.0):
            pole = state.continuum_root(p, k, w)
            offsets = pole * 1.0e-5 * np.exp(2j * np.pi * np.arange(24) / 24.0)
            res = np.mean(
                [state.green(p, pole + delta, w) * delta for delta in offsets]
            )
            truth = 0.5j * pole * res * hankel1(0, pole * r)
            actual = dc._rayleigh(p, w, np.array([k]), r, 0.0)[0]
            np.testing.assert_allclose(actual, truth, rtol=1e-7)
