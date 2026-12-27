"""Compare bounded batches with independent trials on the same inputs."""

import numpy as np
import pytest

from mindfork.dynamics import DT, TAU, WS_MODULES, WS_SIZE, relax, workspace_sweep, workspace_trace


@pytest.mark.parametrize("steps", [1, 8, 150])
def test_all_snapshots_use_the_same_probes_without_changing_the_inputs(steps):
    rng = np.random.default_rng(23)
    probes = rng.normal(size=(5, 16))
    snapshots = rng.normal(scale=0.1, size=(3, 16, 16))
    original = probes.copy(), snapshots.copy()
    expected = []
    for weights in snapshots:
        state = probes.copy()
        for _ in range(steps):
            # Single-matrix reference with the original four evaluation points.
            k1 = (-state + np.tanh(state @ weights.T)) / TAU
            mid = state + 0.5 * DT * k1
            k2 = (-mid + np.tanh(mid @ weights.T)) / TAU
            mid = state + 0.5 * DT * k2
            k3 = (-mid + np.tanh(mid @ weights.T)) / TAU
            end = state + DT * k3
            k4 = (-end + np.tanh(end @ weights.T)) / TAU
            state = state + DT * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        expected.append(state)
    result = relax(probes, snapshots, steps)
    assert result.shape == (3, 5, 16)
    np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(relax(probes, snapshots[0], steps), expected[0], rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(probes, original[0])
    np.testing.assert_array_equal(snapshots, original[1])


@pytest.mark.parametrize("coupling", [0.0, 1.0, 1.25])
def test_gain_sweep_matches_independent_traces_across_batch_boundaries(coupling):
    gains = np.array([1.2, 0.1, 0.0, 0.8, 1.6])
    expected = []
    for g in gains:
        trace = workspace_trace(g, coupling, steps=320, stim=(60, 320))
        expected.append(trace[-40:, WS_MODULES * WS_SIZE:].mean())
    result = workspace_sweep(coupling, np.resize(gains, 67))
    np.testing.assert_allclose(result, np.resize(expected, 67), rtol=1e-13, atol=1e-14)


def test_empty_gain_sweep_keeps_one_dimensional_shape():
    assert workspace_sweep(1.0, np.array([])).shape == (0,)
