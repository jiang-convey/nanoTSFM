import unittest

import numpy as np

from intervals import optimal_side_scale, replay_intervals


class IntervalReplayTests(unittest.TestCase):
    def test_replaces_only_requested_offsets_and_preserves_order(self):
        offsets = np.arange(-4, 5, dtype=np.float32)
        base = np.arange(32, dtype=np.float32).reshape(2, 2, 8, 1) + offsets
        other = 10 + base[..., :6, :] + offsets
        changed = replay_intervals(base, other, first=2, stop=6)
        np.testing.assert_array_equal(changed[..., 4], base[..., 4])
        np.testing.assert_array_equal(changed[..., :2, :], base[..., :2, :])
        np.testing.assert_array_equal(changed[..., 6:, :], base[..., 6:, :])
        np.testing.assert_array_equal(changed[..., 2:6, :], base[..., 2:6, :] + offsets)
        self.assertTrue((np.diff(changed, axis=-1) >= 0).all())

    def test_lead_band_is_clipped_to_a_short_forecast(self):
        base = np.tile(np.arange(9), (4, 1))
        np.testing.assert_array_equal(replay_intervals(base, base, first=48), base)

    def test_missing_candidate_leads_raise(self):
        with self.assertRaises(ValueError):
            replay_intervals(np.zeros((12, 9)), np.zeros((10, 9)))

    def test_scale_agrees_with_exhaustive_pinball_at_all_observed_knots(self):
        truth = np.array([-3., -2., -1., 1., 2., 3.])
        weight = np.array([1., 2., 0., 9., 2., 1.])
        for direction in (-1, 1):
            tau = np.array([.2, .4]) if direction < 0 else np.array([.6, .8])
            offsets = direction * np.array([[1., 2.], [2., 1.], [1., 1.], [3., 2.], [1., 2.], [2., 3.]])
            low, high = np.exp(-.5), np.exp(.5)
            knots = np.r_[low, np.clip((truth[:, None] / offsets).ravel(), low, high), high]

            def loss(scale):
                residual = truth[:, None] - scale * offsets
                return np.sum(weight[:, None] * np.maximum(tau * residual, (tau - 1) * residual))

            optimum = optimal_side_scale(truth, offsets, tau, weight)
            self.assertAlmostEqual(loss(optimum), min(map(loss, knots)))

    def test_non_identified_scale_keeps_identity(self):
        self.assertEqual(optimal_side_scale([1., np.nan], [[0.], [3.]], [.8], [1., 1.]), 1)


if __name__ == "__main__":
    unittest.main()
