# SPDX-License-Identifier: GPL-3.0-or-later
"""Check frequency-specific depth refinement and repeated measurements."""

from itertools import groupby

import numpy as np

import sripple as sr


def test_repeated_buried_gauge_refines_at_the_requested_frequency():
    profile = sr.SeabedProfile(
        (sr.Layer(5., 160., 340., 1750., .02, .02),),
        sr.HalfSpace(320., 660., 1950., .02, .02),
        damping_model="kjartansson",
        reference_frequency_hz=20.,
    )
    calls = []

    def gauge(fields, frequency):
        calls.append(float(frequency))
        return {"strain": np.diff(fields["ux"]) / 2.}

    def run(frequencies):
        return sr.synthetic_sensor_records(
            profile, frequencies, [3., 5.], receiver_depth_m=3.,
            source_depth_m=1., components=["ux"], observables=gauge, return_info=True,
        )

    result, records = run([18., 10., 18.])
    assert [key for key, _ in groupby(calls)] == [18., 10.]
    assert [item["frequency"] for item in records] == [18., 10., 18.]
    for index, f in enumerate([18., 10.]):
        single, report = run([f])
        np.testing.assert_array_equal(result["ux"][index], single["ux"][0])
        assert records[index] == report[0]
        for driver in ("spacing", "range"):
            assert records[index]["convergence_drivers"][driver][0]["observable"] == "strain"
    np.testing.assert_array_equal(result["ux"][0], result["ux"][2])
    assert records[0] == records[2]
    assert records[0]["convergence_drivers"] is not records[2]["convergence_drivers"]
