import math

import numpy as np
import pytest

from mindfork.dynamics import (
    balanced_bipartitions,
    phi_from_covariances,
    phi_mip,
    rolling_phi,
    simulate,
    trajectory_json,
)


@pytest.mark.parametrize("n", [2, 4, 6, 8, 10, 12, 16])
@pytest.mark.parametrize("count", [1, 16, 40])
def test_masks_are_balanced_unique_and_complete(n, count):
    masks = balanced_bipartitions(n, count)
    expected = min(count, math.comb(n - 1, n//2 - 1))
    assert masks.shape == (expected, n)
    assert np.all(masks.sum(1) == n//2)
    assert len({tuple(m if m[0] else ~m) for m in masks}) == expected
    with pytest.raises(ValueError):
        masks.setflags(write=True)


@pytest.mark.parametrize("r", [0, .25, .7, -.9])
def test_two_cross_coupled_gaussians(r):
    phi, values, j = phi_from_covariances(np.eye(2), np.eye(2), np.array([[0, r], [r, 0]]))
    assert len(values) == 1 and j == 0
    assert phi == pytest.approx(-math.log1p(-r*r), abs=1e-13)


def test_schur_complement_check_for_each_cut():
    n = 6
    rng = np.random.default_rng(3)
    z = rng.normal(size=(2*n, 2*n))
    joint = z.T @ z + np.eye(2*n)
    sp, sf, c = joint[:n, :n], joint[n:, n:], joint[:n, n:]
    phi, scores, best = phi_from_covariances(sp, sf, c)

    def conditional(mask):
        ix = np.ix_(mask, mask)
        error = sf[ix] - c[ix].T @ np.linalg.solve(sp[ix], c[ix])
        return math.log(np.linalg.det(error)) / 2

    whole = conditional(np.ones(n, bool))
    expected = [conditional(m) + conditional(~m) - whole for m in balanced_bipartitions(n)]
    np.testing.assert_allclose(scores, expected, atol=1e-13)
    assert best == np.argmin(expected) and phi == pytest.approx(min(expected)/2)


@pytest.mark.parametrize("n", [0, 1, 3, 5])
def test_non_partitionable_dimension(n):
    with pytest.raises(ValueError):
        balanced_bipartitions(n)


def test_singular_covariance_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        phi_from_covariances(np.eye(2), np.eye(2), np.eye(2))


def test_last_rolling_window_uses_exact_sample_count():
    x = np.random.default_rng(9).normal(size=(95, 6))
    assert rolling_phi(x, 30)[-1] == pytest.approx(phi_mip(x[-30:]))


def test_export_indices_align_time_points_and_curves():
    run = simulate("global-workspace-ignition", seed=23)
    data = trajectory_json(run)
    indices = data["sample_indices"]
    assert data["seed"] == 23 and len(indices) == 400
    assert indices[0] == 0 and indices[-1] == len(run.t)-1
    np.testing.assert_array_equal(data["trajectory_a"], np.round(run.traj_a[indices], 4))
    for name, values in run.curves.items():
        np.testing.assert_allclose(data["curves"][name], values[indices], atol=5.1e-6)
