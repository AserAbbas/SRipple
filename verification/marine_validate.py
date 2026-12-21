import csv
import sys
from pathlib import Path

import numpy as np

import sripple as sr
from sripple.decomposition import _modes


def model(index, depth, law):
    h = sr.HalfSpace(350.0, 1750.0, 1950.0, 0.003, 0.015)
    layers = (
        (
            sr.Layer(6.0, 250.0, 1600.0, 1900.0, 0.005, 0.03),
            sr.Layer(8.0, 130.0, 1520.0, 1700.0, 0.006, 0.04),
        )
        if index
        else ()
    )
    return sr.SeabedProfile(
        layers,
        h,
        sr.Water(depth),
        damping_model=law,
        reference_frequency_hz=None if law == "hysteretic" else 20.0,
    )


def dong(index, wet=True):
    a = (
        [(70.0, 500.0, 1800.0, 1500.0), (50.0, 800.0, 2400.0, 1900.0)],
        [
            (10.0, 600.0, 1800.0, 1500.0),
            (20.0, 500.0, 2400.0, 1900.0),
            (30.0, 800.0, 2400.0, 1900.0),
        ],
    )[index - 1]
    return sr.SeabedProfile(
        tuple(sr.Layer(*row) for row in a),
        sr.HalfSpace(1200.0, 2800.0, 2300.0),
        sr.Water([100.0, 20.0][index - 1]) if wet else None,
    )


# Paper coordinates transcribed from Figure 3 on page 7 of Dong et al.
# (2021), https://doi.org/10.3390/jmse9080840. Left and right frame
# positions correspond to 300 and 1400 m/s. Red circles span about 24 m/s.
CENTERS = {
    5: [204.75, 278.92, 320.33],
    10: [203.75, 227.67, 261.92, 296.67, 333.08],
    20: [203.75, 217.17, 223.75, 237.08, 255.83, 270.83, 308.58, 329.67],
}


def dunkin(soil):
    """Independent disba implementation of the elastic dispersion equation."""
    from disba import PhaseDispersion

    rows = [[soil.water.depth, soil.water.sound_speed, 0.0, soil.water.density]]
    rows.extend([l.thickness, l.vp, l.vs, l.density] for l in soil.layers)
    h = soil.halfspace
    rows.append([0.0, h.vp, h.vs, h.density])
    return PhaseDispersion(*(np.array(rows).T / 1000.0), algorithm="dunkin", dc=0.0001)


def compare_paper(path):
    with (path / "dong_modes.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "model",
                "water_m",
                "Hz",
                "rank",
                "speed_m_s",
                "Fig3_approx_m_s",
                "difference_m_s",
                "disba_m_s",
                "difference_disba_m_s",
            ]
        )
        for j in (1, 2):
            for wet in (True, False):
                p = dong(j, wet)
                check = dunkin(p) if wet else None
                for f in (5, 10, 20, 50):
                    speeds = 2 * np.pi * f / _modes(p, f, 0.0).real
                    points = None
                    if j == 1 and wet and f in CENTERS:
                        points = 300 + 1100 * (np.array(CENTERS[f]) - 181.1667) / (
                            368.5 - 181.1667
                        )
                        assert len(points) == len(speeds)
                    for rank, velocity in enumerate(speeds):
                        row = [j, p.water.depth if wet else 0, f, rank, velocity]
                        fig = (
                            [points[rank], velocity - points[rank]]
                            if points is not None
                            else ["", ""]
                        )
                        other = ["", ""]
                        if wet and f in CENTERS:
                            speed = (
                                check(
                                    np.array([1.0 / f]), mode=rank, wave="rayleigh"
                                ).velocity[0]
                                * 1000.0
                            )
                            other = [speed, velocity - speed]
                        writer.writerow(row + fig + other)


def run_case(case, path):
    r = np.array([5.0, 20.0, 40.0, 80.0])
    depths = [2.0, 10.0, 30.0]
    if case < 6:
        depth = depths[case % 3]
        p = model(case // 3, depth, "kjartansson")
        fs = (10.0, 20.0, 30.0)
        name = "reversal" if p.layers else "uniform"
    else:
        p = dong(case - 5)
        r = np.array([20.0, 50.0, 100.0])
        fs = (10.0,)
        name = "Dong Model " + str(case - 5)
    with (path / f"water_{case}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "model",
                "water_m",
                "Hz",
                "offset_m",
                "mode_count",
                "receiver_accepted",
                "closure",
                "quadrature",
                "reconstructed_vs_synthesis",
                "real_direct",
                "imag_direct",
                "real_guided",
                "imag_guided",
                "real_P",
                "imag_P",
                "real_SV",
                "imag_SV",
                "real_extra",
                "imag_extra",
            ]
        )
        for f in fs:
            o = sr.decompose_wavefield(p, f, r, strict=True, rtol=1.0e-4)
            ref = None
            if case < 6:
                ref = sr.synthetic_sensor_records(
                    p, [f], r, components="uz", rtol=1.0e-6
                )["uz"][0]
            for i, x in enumerate(r):
                terms = [
                    v
                    for a in (o.total, o.guided, o.p, o.sv, o.additional_poles)
                    for v in (a[0, i].real, a[0, i].imag)
                ]
                diff = (
                    ""
                    if ref is None
                    else abs((o.reconstructed[0, i] - ref[i]) / ref[i])
                )
                writer.writerow(
                    [
                        name,
                        p.water.depth,
                        f,
                        x,
                        len(o.wavenumbers[0]),
                        o.receiver_accepted[0, i],
                        o.receiver_closure_error[0, i],
                        o.receiver_quadrature_error[0, i],
                        diff,
                        *terms,
                    ]
                )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.mkdir(exist_ok=True, parents=True)
    cases = [int(sys.argv[2])] if len(sys.argv) > 2 else range(9)
    for case in cases:
        if case == 8:
            compare_paper(path)
        else:
            run_case(case, path)
