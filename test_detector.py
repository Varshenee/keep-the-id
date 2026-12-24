import unittest
import numpy as np
from detector import suppress_duplicates


class DuplicateTests(unittest.TestCase):
    def test_duplicate_and_neighbor(self):
        boxes = np.array([[501,205,615,507], [502,204,602,503], [435,209,512,478]])
        np.testing.assert_array_equal(suppress_duplicates(boxes), boxes[[0,2]])

    def test_partial_overlap(self):
        boxes = np.array([[0,0,100,100], [30,0,130,100]])
        np.testing.assert_array_equal(suppress_duplicates(boxes), boxes)

    def test_empty(self):
        self.assertEqual(suppress_duplicates(np.empty((0,4))).shape, (0,4))
