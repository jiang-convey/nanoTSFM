import unittest

import numpy as np

from intervals import replay_intervals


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


if __name__ == "__main__":
    unittest.main()
