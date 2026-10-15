"""Scientific invariants of the public prediction interface."""
import unittest
import numpy as np
from mosaic_age import predict, role_balance


class PredictionTests(unittest.TestCase):
    def test_role_balance_ignores_common_unit_scale(self):
        np.testing.assert_allclose(role_balance([1, 2], [3, 4]),
                                   role_balance([1000, 2000], [3000, 4000]))

    def test_direct_and_sequential_point_increments_compose(self):
        z60, _, _ = predict([60], [-0.5], [0], ids=["day60"])
        z120, _, _ = predict([120], z60, [60], ids=["updated"])
        direct, _, _ = predict([120], [-0.5], [0], ids=["direct"])
        np.testing.assert_allclose(z120, direct, atol=1e-14)

    def test_intervals_follow_sample_identity_under_permutation(self):
        a = predict([30, 60, 120], [-0.5, -0.8, -1.1], [0, 0, 60],
                    ids=["a", "b", "c"])
        b = predict([120, 30, 60], [-1.1, -0.5, -0.8], [60, 0, 0],
                    ids=["c", "a", "b"])
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right[[1, 2, 0]])

    def test_invalid_observations_and_times_are_rejected(self):
        for times, anchors, anchor_times in [
            ([30], [0.], [60]), ([30], [0.], [-1]),
            ([float("nan")], [0.], [0]), ([30], [float("inf")], [0]),
        ]:
            with self.assertRaises(ValueError):
                predict(times, anchors, anchor_times)
        with self.assertRaises(ValueError):
            role_balance(0, 1)


if __name__ == "__main__":
    unittest.main()
