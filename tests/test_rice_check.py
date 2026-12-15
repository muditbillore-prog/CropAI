import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cropai_helpers import fit_logistic, rice_probability, rice_similarity


class RiceSimilarityTests(unittest.TestCase):
    reference = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    def test_matching_direction_scores_one(self):
        self.assertAlmostEqual(rice_similarity(self.reference, [3.0, 0.0], k=2), 1.0)

    def test_unrelated_direction_scores_low(self):
        self.assertAlmostEqual(rice_similarity(self.reference, [-1.0, 0.0], k=2), -0.5)


class RiceDetectorTests(unittest.TestCase):
    def test_learns_two_separated_groups(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(2, 1, (40, 6)), rng.normal(-2, 1, (40, 6))])
        x = x / np.linalg.norm(x, axis=1, keepdims=True)  # real features are unit length
        y = np.r_[np.ones(40), np.zeros(40)]
        params = fit_logistic(x, y, np.ones(80))
        self.assertGreater(rice_probability(params, np.full(6, 2.0)), 0.9)
        self.assertLess(rice_probability(params, np.full(6, -2.0)), 0.1)

    def test_scale_of_the_input_does_not_matter(self):
        params = (np.zeros(3), np.ones(3), np.array([1.0, 2.0, -1.0]), 0.0)
        self.assertAlmostEqual(rice_probability(params, [1.0, 2.0, 3.0]), rice_probability(params, [10.0, 20.0, 30.0]))


if __name__ == "__main__":
    unittest.main()
