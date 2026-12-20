"""Cross-version checks for the exponential tails of contour integrals."""
import numpy as np
import pytest
from scipy import special

import sripple.decomposition as dec


@pytest.mark.parametrize("sign",[1,-1])
def test_partial_failure_of_decaying_hankel(monkeypatch,sign):
    # Force a recoverable case on all SciPy versions and compare with
    # independently computed ordinary, representable values.
    name = "hankel1" if sign == 1 else "hankel2"
    direct = getattr(special,name)
    z = np.array([[1.0 + 0j, 2 + sign*8j], [3.0 + sign*12j, 2 - sign*1j]])
    expected = direct(0,z)
    def faulty(order,x):
        return np.where(np.abs(np.imag(x))>2, complex(np.nan),direct(order,x))
    monkeypatch.setattr(special,name,faulty)
    result = dec._hankel(0,z,sign)
    np.testing.assert_array_equal(result[:,0][0],expected[0,0])
    np.testing.assert_allclose(result,expected,rtol=1e-13,atol=0)
    np.testing.assert_allclose(dec._hankel(0,z[1,0],sign),expected[1,0],rtol=1e-13,atol=0)


@pytest.mark.parametrize("sign",[1,-1])
def test_representable_contour_tail(sign):
    z = np.array([716.23362544+sign*668.98407193j,712.65873007+sign*667.41979586j,
                  706.39071178+sign*676.23142231j])
    answer = dec._hankel(0,z,sign)
    assert np.isfinite(answer).all()
    assert np.all(abs(answer)>0)
    scaled = special.hankel1e if sign == 1 else special.hankel2e
    np.testing.assert_allclose(answer*np.exp(-sign*1j*z),scaled(0,z),rtol=1e-12,atol=0)


def test_genuine_singularity_is_not_replaced():
    assert not np.isfinite(dec._hankel(0,np.array([0j]),1)[0])
