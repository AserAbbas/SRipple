"""Regression checks for direct progress and very long wavelengths."""

import numpy as np
import pytest
from scipy.special import hankel1, hankel2

import sripple as sr
from sripple.control import using_control
from sripple.depth import _angular


def _profile(loss=0.02, law="hysteretic"):
    return sr.SeabedProfile(
        (),
        sr.HalfSpace(250.0, 750.0, 1800.0, loss, loss),
        damping_model=law,
        reference_frequency_hz=20.0,
    )


@pytest.mark.parametrize(
    "law,loss,r,options",
    [
        ("hysteretic", 0.02, 5.0, {}),
        ("hysteretic", 0.02, 5.0, {"n_k": 2048, "v_floor": 30.0}),
        ("kjartansson", 0.02, 5.0, {}),
        ("kelvin_voigt", 0.02, 5.0, {}),
        ("hysteretic", 0.02, 0.1, {}),
        ("hysteretic", 0.000001, 5.0, {}),
        ("hysteretic", 0.0, 5.0, {}),
    ],
)
def test_progress_for_direct_vertical_calls(law, loss, r, options):
    events = []
    f = [10.0, 20.0, 10.0]
    data = sr.synthetic_vertical_records(
        _profile(loss, law),
        f,
        [r, 20.0],
        control=sr.RunControl(progress=events.append),
        **options,
    )
    np.testing.assert_array_equal(data[0], data[2])
    assert [
        (e["phase"], e["frequency"], e["index"], e["count"])
        for e in events
        if e["phase"].startswith("synthetic_frequency_")
    ] == [
        ("synthetic_frequency_" + phase, hz, i, len(f))
        for i, hz in enumerate(f)
        for phase in ("started", "finished")
    ]
    assert sum(e["phase"] == "calculation_started" for e in events) == 1
    assert sum(e["phase"] == "calculation_finished" for e in events) == 1


def test_cancel_and_reuse_inherited_control_scope():
    events = []

    def progress(event):
        events.append(event["phase"])
        if event["phase"] == "synthetic_integral_chunk":
            raise sr.CalculationCancelled("stop during integration")

    with using_control(sr.RunControl(progress=progress)):
        with pytest.raises(sr.CalculationCancelled):
            sr.synthetic_sensor_records(_profile(), [10.0], [5.0], components="uz")
    assert "synthetic_frequency_finished" not in events
    recovered = []
    with using_control(sr.RunControl(progress=recovered.append)):
        sr.synthetic_vertical_records(_profile(), [10.0], [5.0])
    assert [
        e["index"] for e in recovered if e["phase"] == "synthetic_frequency_finished"
    ] == [0]


@pytest.mark.parametrize("path,sign,h", [(1, 1, hankel1), (2, -1, hankel2)])
def test_small_rotated_hankel_projection(path, sign, h):
    # DLMF 10.6 recurrence: H1/x = (H0+H2)/2 and its derivative
    # is -H2/x = -(H1+H3)/4. This avoids the production ratios.
    q = np.array([1.0 + sign * 0.4j])
    r = np.array([1.0e-8, 1.0e-5, 8.0e-4, 1.1e-3])
    x = q[:, None] * r
    b0, b1, b2, b3 = (h(n, x) for n in range(4))
    ratio = (b0 + b2) / 2
    derivative = -(b1 + b3) / 4
    field = (np.array([2.0 + 1j]), None, np.array([0.5 - 1j]), None)
    gx, _, sh, _ = field
    ux, exx = _angular(q, r, path, field, ("ux", "exx"), "radial")
    (ut,) = _angular(q, r, path, field, ("ut",), "transverse")
    expected = (
        gx * (b0 - ratio) + sh * ratio,
        q * (-gx * b1 + (sh - gx) * derivative),
        gx * ratio + sh * (b0 - ratio),
    )
    np.testing.assert_allclose([ux, exx, ut], expected, rtol=2e-12, atol=0.0)


def test_thin_stack_uses_affordable_path():
    profile = sr.SeabedProfile(
        (
            sr.Layer(0.05, 150.0, 450.0, 1700.0, 0.02, 0.02),
            sr.Layer(0.05, 260.0, 730.0, 1800.0, 0.02, 0.02),
        ),
        sr.HalfSpace(400.0, 1000.0, 1900.0, 0.02, 0.02),
    )
    data, info = sr.synthetic_sensor_records(
        profile,
        [0.05, 0.2, 1.0],
        [1.0, 5.0, 20.0],
        components=("uz", "ux"),
        rtol=1.0e-6,
        return_info=True,
    )
    assert all(row["step_converged"] and row["range_converged"] for row in info)
    assert all(row["n_k"] < 100_000 for row in info)
    assert all(np.isfinite(value).all() for value in data.values())
    # Independently integrated displacement per N at 0.05 Hz.
    # Reproduce with verification/thin_layer_reference.py.
    expected = [
        [
            3.11308219224e-10 + 1.27555734513e-11j,
            6.22100797947e-11 + 2.79162455819e-12j,
            1.55356477674e-11 + 9.24548126905e-13j,
        ],
        [
            -5.34980040322e-11 - 2.13997485369e-12j,
            -1.01428067814e-11 - 4.05975035188e-13j,
            -2.50335724115e-12 - 1.01151751850e-13j,
        ],
    ]
    np.testing.assert_allclose(
        [data["uz"][0], data["ux"][0]], expected, rtol=1e-6, atol=0.0
    )
