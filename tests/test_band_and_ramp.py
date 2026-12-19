"""Frequency selection and reuse of repeated damping trials."""
import numpy as np
import pytest

import sripple as sr


@pytest.mark.parametrize("f,j,alpha", [(20., 3, .001579980719618309), (38.5, 6, .004305037178276096)])
def test_common_design_matches_wider_band(f, j, alpha):
    p = sr.SeabedProfile.from_arrays(
        [10.], [200., 800.], [400., 1600.], [1800.] * 2,
        dp=[.025, .0063], ds=[.025, .0063],
    )
    mesh = sr.MeshOptions.for_profile(p, [f], design_frequency_hz=60.)
    with pytest.warns(UserWarning, match="Weak half-space decay"):
        batch = sr.compute_modes(p, [f, 60.], amplitudes=False)
    with pytest.warns(UserWarning, match="Weak half-space decay"):
        single = sr.compute_modes(p, [f], amplitudes=False)
    with pytest.warns(UserWarning, match="Weak half-space decay"):
        shared = sr.compute_modes(p, [f], mesh=mesh, amplitudes=False)
    assert single.n_dof < batch.n_dof == shared.n_dof
    assert single.weakly_decaying()[0, j] and shared.weakly_decaying()[0, j]
    assert abs(shared.attenuation[0, j] / alpha - 1) < .01
    np.testing.assert_allclose(shared.complex_wavenumber[0],
                               batch.complex_wavenumber[0, :shared.velocity.shape[1]], rtol=1e-9)


def test_repeated_trials_reuse_spectra_and_redo_assignment(monkeypatch):
    from sripple import tlm
    p = sr.SeabedProfile.from_arrays(
        [6., 8.], [250., 130., 350.], [1600., 1520., 1750.], [1900., 1700., 1950.],
        water_depth=10., dp=[.02, .02, .01], ds=[.1, .3, .02],
    )
    original = tlm._eig
    import hashlib
    matrices = set()

    def count(a, b, vectors):
        key = hashlib.sha256(a.tobytes() + b.tobytes()).digest()
        assert key not in matrices
        matrices.add(key)
        return original(a, b, vectors)

    monkeypatch.setattr(tlm, "_eig", count)
    mesh = sr.MeshOptions.for_profile(p, [40.], design_frequency_hz=80.)
    r = sr.compute_modes(p, [40.], mesh=mesh, warn_weak_decay=False)
    d = r.diagnostics
    assert d["ramp_reuses"][0] > 0
    assert d["eig_solves"][0] == len(matrices)
    assert d["rejected_steps"][0] >= d["ramp_reuses"][0]
    assert r.tracking_ok.all()
