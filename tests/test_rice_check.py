import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cropai_helpers import rice_similarity


class RiceSimilarityTests(unittest.TestCase):
    reference = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    def test_matching_direction_scores_one(self):
        self.assertAlmostEqual(rice_similarity(self.reference, [3.0, 0.0], k=2), 1.0)

    def test_unrelated_direction_scores_low(self):
        self.assertAlmostEqual(rice_similarity(self.reference, [-1.0, 0.0], k=2), -0.5)


if __name__ == "__main__":
    unittest.main()
