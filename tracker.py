"""Online pedestrian association. Boxes are [left, top, right, bottom]."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(a, b):
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / (area_a[:, None] + area_b - intersection)


def match(scores, minimum):
    # Prefer more valid matches, then maximize their total overlap.
    cost = np.where(scores >= minimum, 1 - scores, max(scores.shape) + 1)
    rows, cols = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(rows, cols) if scores[i, j] >= minimum]


class Track:
    def __init__(self, identity, box):
        self.id = identity
        self.missing = 0
        self.state = np.r_[box, np.zeros(4)]  # corners and velocities
        self.cov = np.diag([10.] * 4 + [100.] * 4)

    def predict(self, warp):
        # Constant velocity Kalman prediction in pixels per frame.
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4)
        self.state = transition @ self.state
        self.cov = transition @ self.cov @ transition.T + np.eye(8)
        if warp is not None:
            # Global translation changes location, leaving velocity unchanged.
            self.state[:4] += np.tile(warp, 2)
        self.missing += 1
        return self.state[:4]

    def correct(self, box):
        gain = np.linalg.solve(self.cov[:4, :4] + 4 * np.eye(4), self.cov[:4]).T
        self.state += gain @ (box - self.state[:4])
        self.cov -= gain @ self.cov[:4]
        self.missing = 0


class Tracker:
    def __init__(self, fps, minimum=.3, memory_seconds=1.0):
        self.minimum = minimum
        self.limit = round(fps * memory_seconds)
        self.tracks = []
        self.next_id = 1

    def step(self, boxes, warp=None):
        """Advance once per frame, even on empty frames. Return visible IDs only."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError("Expected finite, positive-area boxes")
        predicted = np.array([t.predict(warp) for t in self.tracks]).reshape(-1, 4)
        valid = (predicted[:, 2:] > predicted[:, :2]).all(axis=1)
        indices = np.flatnonzero(valid)
        used = set()
        for i, j in match(overlap(predicted[valid], boxes), self.minimum):
            self.tracks[indices[i]].correct(boxes[j])
            used.add(j)
        self.tracks = [t for t in self.tracks if t.missing <= self.limit]
        for j, box in enumerate(boxes):
            if j not in used:
                self.tracks.append(Track(self.next_id, box))
                self.next_id += 1
        return {t.id: t.state[:4].copy() for t in self.tracks if not t.missing}
