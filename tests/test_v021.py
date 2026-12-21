"""0.2.1 regression, analytical and workflow checks."""
from dataclasses import replace

import numpy as np
import pytest

import sripple as sr
from sripple import exact
from sripple.profile import complex_moduli


def wet(law="hysteretic"):
    return sr.SeabedProfile.from_arrays([4., 3.], [240., 130., 360.],
        [1600., 1520., 1800.], [1900., 1700., 1950.], water_depth=6.,
        dp=[.005, .006, .003], ds=[.03, .04, .015], damping_model=law,
        reference_frequency_hz=20.)


@pytest.mark.parametrize("law", ["hysteretic", "kjartansson"])
def test_common_mesh_order_duplicates_archive_and_reference(law, tmp_path):
    p = wet(law)
    opt = sr.MeshOptions(design_frequency_hz=32.)
    f = [20., 5., 20., 12.]
    multi = sr.compute_modes(p, f, mesh=opt, strict=True)
    path = tmp_path / "mesh.npz"
    multi.save(path)
    saved = sr.load_result(path)
    assert saved.diagnostics['mesh'] == opt
    assert saved.run_metadata['settings']['mesh'].design_frequency_hz == 32.
    for j, hz in enumerate(f):
        one = sr.compute_modes(p, [hz], mesh=opt, strict=True)
        assert multi.n_dof == one.n_dof
        for a, b in [(multi.complex_wavenumber, one.complex_wavenumber),
                     *[(multi.amplitude[k], one.amplitude[k]) for k in multi.amplitude]]:
            np.testing.assert_array_equal(a[j,:b.shape[1]], b[0])
    ref = sr.elastic_reference(p, f, mesh=opt)
    cached = sr.compute_modes(p, f, mesh=opt, reference=ref)
    np.testing.assert_array_equal(cached.complex_wavenumber, multi.complex_wavenumber)
    with pytest.raises(ValueError, match="reference"):
        sr.compute_modes(p, f, mesh=replace(opt, design_frequency_hz=33.), reference=ref)
    with pytest.raises(ValueError, match="cover"):
        sr.compute_modes(p, [33.], mesh=opt)
    with pytest.raises(ValueError, match="cover"):
        sr.elastic_reference(p, [33.], mesh=opt)


@pytest.mark.parametrize("x", [0, -5, np.inf, np.nan, True, "20", [10]])
def test_bad_ceiling_and_reference(x):
    with pytest.raises(ValueError):
        sr.MeshOptions(design_frequency_hz=x)
    with pytest.raises(ValueError):
        wet().convert_damping_model("kjartansson", x)


@pytest.mark.parametrize("loss", [0., .03, .2, .45])
def test_modulus_phase_conversion(loss):
    p = sr.SeabedProfile.from_arrays([], [200.], [400.], [1800.], ds=[loss])
    q = p.convert_damping_model("kjartansson", 20.)
    expected = 200. / np.real((1-2j*loss)**(-.5))
    assert q.halfspace.vs == pytest.approx(expected, rel=2e-15)
    y = q.convert_damping_model("hysteretic", 20.)
    np.testing.assert_allclose(complex_moduli(y.halfspace), complex_moduli(p.halfspace), rtol=3e-15)


def test_unequal_losses_and_reference_rebasing():
    p = wet()
    q = p.convert_damping_model("kjartansson", 20.)
    z = q.convert_damping_model("kjartansson", 5.)
    assert q.water == z.water == p.water
    for f in (5., 10., 20., 42.):
        a, b = q.at_frequency(f), z.at_frequency(f)
        for ma, mb in zip((*a.layers,a.halfspace), (*b.layers,b.halfspace)):
            np.testing.assert_allclose(complex_moduli(ma), complex_moduli(mb), rtol=4e-15)
    for ma, mb in zip(p.layers, q.at_frequency(20.).layers):
        np.testing.assert_allclose(complex_moduli(ma), complex_moduli(mb), rtol=4e-15)


def test_fallback_conversion():
    p = sr.SeabedProfile.from_arrays([], [200.], [400.], [1800.])
    with pytest.raises(ValueError, match="explicitly"):
        p.convert_damping_model("kjartansson", 20.)
    with pytest.raises(ValueError):
        p.convert_damping_model("kjartansson", 20., damping=.5)
    q = p.convert_damping_model("kjartansson", 20., damping=.1)
    assert q.halfspace.ds == pytest.approx(.1)
    np.testing.assert_allclose(complex_moduli(q.at_frequency(20.).halfspace),
                               complex_moduli(p.halfspace,.1), rtol=2e-15)


@pytest.mark.parametrize("components", [("uz",), ("uz","ux","p"), ("ut",)])
def test_diagnostic_locations_and_duplicates(components):
    r = np.array([10.,3.,8.])
    y, info = sr.synthetic_sensor_records(wet(), [8.,8.], r, components=components,
        source_direction="transverse" if "ut" in components else "vertical", return_info=True, rtol=.001)
    a, b = [i["convergence_drivers"] for i in info]
    assert a == b and a is not b
    assert set(a) == {"pole_spacing","tail_range","tail_spacing"}
    for _stage, steps in a.items():
        for d in steps:
            assert d["offset_m"] == r[d["index"]]
            assert d["observable"] in components
        assert steps[-1]["relative_change"] < .001
    assert info[0]["range_change"] == a["tail_range"][-1]["relative_change"]
    for v in y.values():
        np.testing.assert_array_equal(v[0],v[1])


def test_custom_observable_is_not_a_receiver():
    _y, info = sr.synthetic_sensor_records(wet(), [10.], [3.,4.,5.], components="ux",
        observables=lambda a,f: {"gauge": np.diff(a["ux"])}, return_info=True, rtol=.001)
    for steps in info[0]["convergence_drivers"].values():
        assert all(d["observable"]=="gauge" and d["offset_m"] is None for d in steps)


def test_known_controlling_receiver():
    from sripple.synthetics import _changes
    log = {}
    a = {"uz": np.array([3.,4.]),"ux": np.array([1.,2.])}
    b = {"uz": np.array([3.,3.]),"ux": np.array([1.,1.])}
    _changes(a,b,log,"test",[5.,90.])
    assert log["test"] == [{"observable": "ux", "index": 1, "relative_change": .5, "offset_m": 90.}]


@pytest.mark.parametrize("law",["hysteretic","kjartansson"])
def test_vertical_reuse(law):
    y, info = sr.synthetic_vertical_records(wet(law), [8.,9.,8.], [3.,6.], rtol=.001, return_info=True)
    np.testing.assert_array_equal(y[0], y[2])
    assert info[0] == info[2]
    assert info[0]["convergence_drivers"] is not info[2]["convergence_drivers"]


@pytest.mark.parametrize("loss", [0.,.03,.25])
def test_wave_bases_equal_direct_formula(loss):
    k = np.r_[0.,np.geomspace(.001,100.,60)]
    args = (k, 45., 1500*(1-1j*loss), 180*(1-1j*loss),1800)
    down, up, p, s = exact._wave_bases(*args)
    for sign, basis in ((-1,down),(1,up)):
        a, b, pp, ss = exact._eigvectors(*args,sign)
        np.testing.assert_array_equal(basis,np.stack((a,b),-1))
        np.testing.assert_array_equal(p,pp)
        np.testing.assert_array_equal(s,ss)
