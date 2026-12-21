"""User controls for optional theoretical curves in the synthetic notebook."""
from types import SimpleNamespace

import numpy as np
import pytest

from sripple.notebook import steps


def test_modal_selection_preserves_active_bins_and_includes_limit():
    frequencies = np.array([1., 3., 4., 8., 12., 15., 19.])
    np.testing.assert_array_equal(steps._modal_frequencies(frequencies, 4., 4), [4., 19.])
    np.testing.assert_array_equal(steps._modal_frequencies(frequencies, 19., 1), [19.])
    np.testing.assert_array_equal(steps._modal_frequencies(frequencies, 0., 1), frequencies)
    with pytest.raises(ValueError, match="No active"):
        steps._modal_frequencies(np.array([]), 0., 1)


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf, True, "4"])
def test_invalid_modal_minimum(bad):
    with pytest.raises(ValueError, match="MODAL_MIN_FREQUENCY_HZ"):
        steps._modal_frequencies(np.array([2., 4.]), bad, 1)


def test_no_silent_peak_substitution_before_waveform_solve(monkeypatch):
    source = SimpleNamespace(active_frequencies=np.array([2., 4.]))
    monkeypatch.setattr(steps.sim, "run_simulation", lambda *a, **kw: pytest.fail("Started waveform solve"))
    with pytest.raises(ValueError, match="highest active source frequency is 4 Hz"):
        steps.simulate(True, 1, None, [], source, 0., "vertical", 1e-4, 10, 1000,
                       None, None, False, 5., False)


def test_solver_summary_counts_trials_separately_from_final_checks():
    trial = {"solver_used": np.array(["reduced", "dense"]),
             "reduced_fallback_reason": np.array(["", "elastic_gap"])}
    final = {"solver_used": np.array(["dense", "dense"]),
             "reduced_fallback_reason": np.array(["", ""])}
    bands = [{"solve_history": [trial, final]}, {"solve_history": [trial, trial, final]}]
    result = SimpleNamespace(diagnostics={"accuracy": {"bands": bands}})
    text = steps._modal_solver_summary(result)
    assert "3/6" in text and "fallbacks: 3" in text
