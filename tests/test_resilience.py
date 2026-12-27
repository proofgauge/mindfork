import numpy as np
import pytest

from mindfork.cli import main
from mindfork.dynamics import (
    DT,
    SimOverrides,
    _sustained_recovery,
    simulate,
    telemetry,
    topology_weights,
    trajectory_json,
)


def test_distances_are_observations_before_and_after_impulse():
    result = simulate("perturbation-resilience")
    target = np.sign(result.traj_a[0])
    for key, states in (("crystallized", result.traj_a), ("untrained", result.traj_b)):
        expected = np.sqrt(np.minimum(
            ((states - target)**2).mean(axis=1), ((states + target)**2).mean(axis=1)
        ))
        np.testing.assert_allclose(result.curves["distance_" + key], expected, atol=1e-15)
    data = telemetry(result)
    assert data["perturbation_displacement"] == 1.2
    assert data["peak_target_distance"] > data["perturbation_displacement"]
    assert data["recovery_observed_crystallized"] is True
    assert data["recovery_time_crystallized"] == pytest.approx(2.35)
    assert data["recovery_observed_untrained"] is False
    assert data["recovery_time_untrained"] is None
    assert data["observation_span"] == pytest.approx(result.t[-1] - data["kick_time"])


def test_recovery_cannot_precede_a_later_exit():
    elapsed, observed, threshold = _sustained_recovery(np.array([1, .2, .15, .05, .3, .01, 0]))
    assert observed and elapsed == 5 * DT and threshold == .1
    elapsed, observed, _ = _sustained_recovery(np.array([1, .01, .03, .2]))
    assert not observed and elapsed == 3 * DT


@pytest.mark.parametrize("size", [3, 7, 40, 470, 800])
def test_sparse_series_preserves_impulse_and_endpoints(size):
    result = simulate("perturbation-resilience")
    data = trajectory_json(result, max_points=size)
    idx = data["sample_indices"]
    assert idx[0] == 0 and idx[-1] == len(result.t)-1
    assert np.all(np.diff(idx) > 0)
    assert data["t"][idx.index(data["kick_index"])] == data["kick_time"]


@pytest.mark.parametrize("coupling", [0.4, 2, 0.123456789])
def test_exported_peak_coordinate_recreates_selected_matrix(coupling):
    result = simulate("integrated-info-phi-sweep", SimOverrides(coupling=coupling))
    data = telemetry(result)
    assert data["sweep_x"][-1] == 2.5 * coupling
    peak = data["phi_peak_coupling"]
    assert peak == data["sweep_x"][np.argmax(data["sweep_phi"])]
    expected = topology_weights(np.random.default_rng(data["seed"]), 16, peak, "integrated")
    np.testing.assert_allclose(result.weights, expected)


@pytest.mark.parametrize("flag,value", [("--noise", "-1"), ("--gain", "inf"), ("--seed", "-1")])
def test_cli_rejects_bad_parameters_without_overwriting(flag, value, tmp_path):
    prior = tmp_path / "prior.json"
    prior.write_bytes(b"prior")
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "--preset", "perturbation-resilience", flag, value, "-o", str(prior)])
    assert exc.value.code == 2 and prior.read_bytes() == b"prior"
