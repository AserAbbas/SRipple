"""Independent state-equation benchmark, two contrasting dry 5 cm layers.
Use a real-axis pole region with independent Gauss panels and diagonal tails.
No SRipple response, impedance, integrator or wavenumber grid in reference.
"""

import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm, schur
from scipy.special import hankel1, hankel2, jv

import sripple as sr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from _state_space_reference import _state

model = sr.SeabedProfile(
    (
        sr.Layer(0.05, 150.0, 450.0, 1700.0, 0.02, 0.02),
        sr.Layer(0.05, 260.0, 730.0, 1800.0, 0.02, 0.02),
    ),
    sr.HalfSpace(400.0, 1000.0, 1900.0, 0.02, 0.02),
)
r = np.array([1.0, 5.0, 20.0])


def state(k, w):
    h = model.halfspace
    scale = h.density * h.vs**2 * max(abs(k), w / h.vs)
    _, V, n = schur(_state(h, k, w, scale, 0.0), output="complex", sort="lhp")
    assert n == 2
    X = V[:, :2]
    for layer in model.layers[::-1]:
        X = expm(-layer.thickness * _state(layer, k, w, scale, 0.0)) @ X
        X = np.linalg.qr(X)[0]
    return X[:2] @ np.linalg.solve(X[2:], np.array([0.0, -1.0]) / scale)


def reference(f, order, extent, angle):
    w = 2 * np.pi * f
    scale = w / 400
    end = 8 * scale
    x, g = leggauss(order)

    def panel(edges):
        a = edges[:-1, None]
        b = edges[1:, None]
        return (a + (x + 1) * (b - a) / 2).ravel(), (g * (b - a) / 2).ravel()

    def part(k, dk, bessel):
        sx, sz = np.array([state(v, w) for v in k]).T
        args = np.outer(k, r)
        return np.array(
            [(sz * k * dk) @ bessel(0, args), 1j * (sx * k * dk) @ bessel(1, args)]
        ) / (2 * np.pi)

    # Real wavenumbers traverse all the low-loss peaks, no pole approximation.
    edges = np.unique(
        np.r_[
            np.arange(0.0, 0.3, 0.05),
            np.arange(0.3, 0.51, 0.01),
            np.arange(0.52, 0.88, 0.04),
            np.arange(0.88, 1.31, 0.01),
            np.arange(1.32, 2.0, 0.04),
            np.linspace(2.0, 8.0, 19),
        ]
    )
    acc = part(*panel(scale * edges), jv)
    t, d = panel(np.r_[0.0, np.geomspace(end * 0.08, extent, 38)])
    for sign, H in [(1, hankel1), (-1, hankel2)]:
        v = np.exp(1j * angle * sign)
        acc += part(end + v * t, d * v / 2, H)
    return acc


if __name__ == "__main__":
    for hz in (0.05, 0.2, 1.0):
        a = reference(hz, 10, 65, 0.69)
        b = reference(hz, 18, 90, 0.83)
        result = sr.synthetic_sensor_records(
            model,
            [hz],
            r,
            components=("uz", "ux"),
            rtol=1e-6,
        )
        u = np.vstack([result["uz"], result["ux"]])
        print(
            hz,
            "Hz, max relative change and waveform difference",
            np.max(abs((a - b) / b)),
            np.max(abs((u - b) / b)),
        )
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=0.0)
        np.testing.assert_allclose(u, b, rtol=1e-6, atol=0.0)
