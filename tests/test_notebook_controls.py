"""Regression tests for SRipple's notebook inputs and view-only controls."""
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # Standalone tests must also work on systems without Tcl/Tk.
from matplotlib import pyplot as plt

from sripple.notebook import helpers as ui
from sripple.notebook import simulation as sim


def model(**options):
    return ui.make_profile([{"thickness": 10., "vs": 200., "vp": 400., "density": 1800., "dp": .01, "ds": .025}],
                           {"vs": 800., "vp": 1600., "density": 1800., "dp": .0063, "ds": .0063},
                           water_depth_m=options.pop('depth',None), **options)


def test_hysteretic_default_and_roundtrip():
    p = model()
    assert model(damping_model='hysteretic') == p
    kk = p.convert_damping_model('kelvin_voigt',20.)
    assert kk.convert_damping_model('hysteretic',20.) == p


def test_uniform_halfspace_and_overrides():
    p = model(depth=10., damping_mode='uniform', uniform_damping=.017)
    assert all(m.dp == m.ds == .017 for m in (*p.layers,p.halfspace))
    assert p.water == model(depth=10.).water
    assert model(uniform_damping=.019).layers[0].ds == .025
    e = model(damping_mode='elastic')
    assert all(m.dp == m.ds == 0 for m in (*e.layers,e.halfspace))


@pytest.mark.parametrize('bad',[None,True,'2%',2,np.nan])
def test_uniform_message(bad):
    with pytest.raises(ValueError,match='UNIFORM_DAMPING'):
        model(damping_mode='uniform',uniform_damping=bad)


@pytest.mark.parametrize('bad',[False,0,-1,1.5,'3'])
def test_mode_count_message(bad):
    with pytest.raises(ValueError,match='PLOT_MAX_MODES'):
        ui._mode_limit(bad)


def test_hidden_winner_still_used():
    r=ui.run_modes(model(),[30.,35.],accuracy_checks=False)
    assert r.velocity.shape[1]>1
    # Isolate the display logic with a controlled two-to-one coefficient ratio.
    r.amplitude['ux'][:]=0.
    r.amplitude['ux'][:,0]=1.
    r.amplitude['ux'][:,1]=2.
    before=r.amplitude['ux'].copy()
    try:
        fig=ui.plot_modal_results(r,'ux',allow_unchecked=True,max_modes=1)
        v,a,h=fig.axes[:3]
        assert 'seabed' not in v.get_title().lower()
        assert len(v.lines)==len(a.lines)==2
        np.testing.assert_allclose(v.lines[-1].get_ydata(),r.velocity[:,1])
        np.testing.assert_allclose(a.lines[-1].get_ydata(),r.attenuation[:,1])
        np.testing.assert_allclose(h.collections[0].get_array().ravel(),[.5,.5])
        other=ui.compare_sensors(r,allow_unchecked=True,max_modes=1)
        assert sum(line.get_label()=='_theoretical_mode' for line in other.axes[0].lines)==1
        for limit in (None,1000):
            full=ui.plot_modal_results(r,'ux',allow_unchecked=True,max_modes=limit)
            assert len(full.axes[0].lines)==r.velocity.shape[1]+1
        np.testing.assert_array_equal(r.amplitude['ux'],before)
    finally:
        plt.close('all')


def test_radial_receiver_and_water_colour():
    g=[{"type": 'radial_velocity',"x_m": [2.,4.,6.]}]
    p=model(depth=10.)
    with pytest.raises(ValueError,match='inline'):
        sim.receiver_groups(p,g,source_direction='unknown')
    assert sim.receiver_groups(p,g,source_direction='radial')[0]['component']=='ux'
    fig=sim.plot_geometry(p,g,source_direction='vertical')
    soil,water=[np.array(patch.get_facecolor()[:3]) for patch in (fig.axes[0].patches[0],fig.axes[0].patches[-1])]
    assert soil[0]>soil[2] and water[2]>water[0]
    plt.close(fig)



def test_mode_credits_distinguish_land_water_and_sensors():
    import json
    dry, wet = model(), model(depth=10.)
    doi_url = "https://doi.org/10.5281/zenodo.25410573"
    assert doi_url in ui.mode_citation(dry, 'vertical', 'uz')
    assert "Bhaumik and Cox" in ui.mode_citation(dry, 'vertical', 'uz')
    assert "Bhaumik" not in ui.mode_citation(dry, 'vertical', 'ux')
    assert "Bhaumik" not in ui.mode_citation(dry, 'radial', 'uz')
    for source in ('vertical','radial'):
        msg = ui.mode_citation(wet, source, 'uz')
        assert doi_url in msg
        assert "Scholte" in msg and "Abbas" in msg and "Bhaumik" not in msg
    for name in ('synthetic_simulation',):
        book = json.loads((Path(__file__).resolve().parents[1] / "examples" / (name+'.ipynb')).read_text(encoding='utf8'))
        s = ''.join(book['cells'][0]['source'])
        assert doi_url in s
        assert 'Bhaumik and Cox' in s.split('**Rayleigh waves on land**')[1].splitlines()[0]
        assert 'Abbas (2026), SRipple' in s.split('**Scholte waves under water**')[1].splitlines()[0]

@pytest.mark.parametrize("positions,show,panels", [
    ([[20, 22, 24]], False, 1),
    ([[20, 22, 24]], True, 1),
    ([[20, 22, 24], [24, 22, 20]], False, 1),
    ([[20, 22, 24], [24, 22, 20]], True, 2),
    ([[20, 22, 24], [20, 24]], False, 2),
    ([[20, 22, 24], [-20, -22, -24]], False, 2),
    ([[20, 22, 24], [20, 22, 24], [21, 23, 25]], False, 2),
])
def test_receiver_layout_panels(positions, show, panels):
    groups = [{"label": f"Group {i+1}", "type": "vertical_displacement", "x_m": x}
              for i, x in enumerate(positions)]
    fig = sim.plot_geometry(model(), groups, show_identical_rows=show)
    try:
        assert len(fig.axes) == panels
        ax = fig.axes[0]
        assert fig.axes[-1].get_xlabel() == "Horizontal position x (m)"
        expected = sorted(set().union(*positions))
        np.testing.assert_array_equal(ax.lines[-1].get_xdata(), expected)
        assert str(len(expected)) in ax.get_legend().get_texts()[-1].get_text()
        if panels == 2:
            tracks = fig.axes[1]
            assert tracks.get_title() == "Receiver layout by sensor type"
            assert ax.get_shared_x_axes().joined(ax, tracks)
            assert [t.get_text() for t in tracks.get_yticklabels()] == [
                f"Group {i+1} ({len(x)})" for i, x in enumerate(positions)]
            for i, x in enumerate(positions):
                np.testing.assert_array_equal(tracks.lines[i].get_xdata(), sorted(x))
    finally:
        plt.close(fig)


def test_invalid_layout_flag_is_actionable():
    groups = [{"type": "vertical_displacement", "x_m": [20, 21]}]
    with pytest.raises(ValueError, match="SHOW_IDENTICAL_RECEIVER_ROWS.*True or False"):
        sim.plot_geometry(model(), groups, show_identical_rows="False")
