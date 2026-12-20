"""Fixed-seed random passive stacks checked by a separate PDE integration."""
import numpy as np
import pytest
from _state_space_reference import continuum_root, green, modal_amplitudes

from sripple import (
    HalfSpace,
    Layer,
    SeabedProfile,
    Water,
    compute_modes_auto,
    vertical_green,
)


def random_model(seed):
    rng=np.random.default_rng(73421+seed)
    hs_vs=rng.uniform(350,650)
    n=seed%4
    def material(vs,cls,thickness=None):
        vp=(1.22*vs if seed%5==0 else rng.uniform(1.8,2.7)*vs)
        rho=rng.uniform(1600,2200)
        mu=rho*vs**2;M=rho*vp**2;bulk=M-4*mu/3
        ds=rng.uniform(.008,.04);dk=rng.uniform(.006,.03)
        dp=(bulk*dk+4*mu*ds/3)/M
        args=(vs,vp,rho,dp,ds)
        return cls(*args) if thickness is None else cls(thickness,*args)
    layers=tuple(material(hs_vs*rng.uniform(.4,1.1),Layer,rng.uniform(.5,3)) for _ in range(n))
    hs=material(hs_vs,HalfSpace)
    water=Water(rng.uniform(2,30),rng.uniform(1400,1550),rng.uniform(990,1050)) if seed%2 else None
    return SeabedProfile(layers,hs,water)


@pytest.mark.parametrize('seed',range(12))
def test_randomized_passive_models_against_independent_state_space(seed):
    p=random_model(seed)
    r=compute_modes_auto(p,[6.,18.])
    assert r.diagnostics['accuracy']['converged']
    assert r.tracking_ok.all()
    for i,f in enumerate(r.frequency):
        w=2*np.pi*f
        modes=r.complex_wavenumber[i]
        assert np.isfinite(modes).any()
        for j,k in enumerate(modes):
            if not np.isfinite(k):continue
            reference=continuum_root(p,k,w)
            assert abs(k.real/reference.real-1)<1e-4
            assert abs(k.imag/reference.imag-1)<1e-3
            independent_amplitude=modal_amplitudes(p,reference,w)
            for sensor,value in independent_amplitude.items():
                if sensor=='p' and p.water is None:continue
                assert r.amplitude[sensor][i,j]==pytest.approx(value,rel=5e-3)
        samples=w/p.vs_min*np.array([1.3,2.2,3.1])
        numerical=vertical_green(p,samples,w)
        independent=np.array([green(p,k,w) for k in samples])
        np.testing.assert_allclose(numerical,independent,rtol=2e-8,atol=1e-20)


def test_independent_state_space_resolves_scalar_fallback():
    p=SeabedProfile((Layer(3,180,500,1700),),HalfSpace(350,800,1900),Water(10))
    f=12.;w=2*np.pi*f
    r=compute_modes_auto(p,[f],damping=.03,amplitudes=False)
    for k in r.complex_wavenumber[0]:
        ref=continuum_root(p,k,w,damping=.03)
        assert abs(k.real/ref.real-1)<1e-4 and abs(k.imag/ref.imag-1)<1e-3


@pytest.mark.parametrize('water_depth',[None,10.])
def test_high_loss_reversal_against_independent_state_space(water_depth):
    p=SeabedProfile.from_arrays([6,8],[250,130,350],[1600,1520,1750],[1900,1700,1950],
        water_depth=water_depth,dp=[.02,.02,.01],ds=[.1,.3,.02])
    r=compute_modes_auto(p,[10.])
    for j,k in enumerate(r.complex_wavenumber[0]):
        ref=continuum_root(p,k,2*np.pi*10)
        assert abs(k.real/ref.real-1)<1e-4 and abs(k.imag/ref.imag-1)<1e-3
        amp=modal_amplitudes(p,ref,2*np.pi*10)
        for sensor,a in amp.items():
            if sensor=='p' and p.water is None:continue
            assert r.amplitude[sensor][0,j]==pytest.approx(a,rel=5e-3)
