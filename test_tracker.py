import unittest
import numpy as np
from tracker import Tracker, match, overlap
from motion import estimate

BOX = [0, 0, 10, 10]


class TrackingTests(unittest.TestCase):
    def test_overlap(self):
        a = np.array([BOX])
        np.testing.assert_allclose(overlap(a, np.array([BOX, [5,0,15,10], [10,0,20,10]])),
                                   [[1, 1/3, 0]])

    def test_gate_before_assignment(self):
        self.assertEqual(match(np.array([[.95, .4], [.4, .1]]), .3), [(0,1), (1,0)])

    def test_gap(self):
        t = Tracker(2)
        t.step([BOX])
        self.assertEqual(t.step([]), {})
        t.step([])
        self.assertIn(1, t.step([BOX]))
        for _ in range(3):
            t.step([])
        self.assertIn(2, t.step([BOX]))

    def test_reordered_detections(self):
        t = Tracker(30)
        other = [40,0,50,10]
        t.step([BOX, other])
        self.assertEqual(t.step([other, BOX])[1][0], 0)

    def test_camera_shift(self):
        frame = np.random.default_rng(3).integers(0, 255, (200,300), dtype=np.uint8)
        shift = estimate(frame, np.roll(frame, 7, axis=1), [])
        np.testing.assert_allclose(shift, [7,0], atol=.5)
        for correction, expected in [(None, 2), (shift, 1)]:
            t = Tracker(30)
            t.step([BOX])
            self.assertIn(expected, t.step([[7,0,17,10]], correction))

    def test_no_features(self):
        blank = np.zeros((100,100), np.uint8)
        self.assertIsNone(estimate(blank, blank, []))
