import pytest
from sripple import SeabedProfile, Layer, HalfSpace


def test_from_arrays_roundtrip():
    p = SeabedProfile.from_arrays([5, 10], [150, 300, 450], [1550, 1650, 1800], [1750, 1900, 2000], water_depth=12)
    assert len(p.layers) == 2 and p.halfspace.vs == 450 and p.water.depth == 12
    assert p.vs_min == 150


@pytest.mark.parametrize("bad", [dict(thickness=-1, vs=100, vp=1500, density=1800),
                                 dict(thickness=1, vs=100, vp=110, density=1800),
                                 dict(thickness=1, vs=100, vp=1500, density=0)])
def test_invalid_layers_rejected(bad):
    with pytest.raises(ValueError):
        Layer(**bad)


def test_homogeneous_halfspace_without_artificial_layer():
    p = SeabedProfile((), HalfSpace(300, 1700, 1900))
    assert p.layers == () and p.vs_min == 300
