"""Estimate background translation in preview pixels, with a safe fallback."""
import cv2
import numpy as np


def estimate(previous, current, previous_boxes):
    mask = np.full(previous.shape, 255, np.uint8)
    for x, y, r, b in np.asarray(previous_boxes, dtype=int):
        mask[max(y, 0):max(b, 0), max(x, 0):max(r, 0)] = 0
    points = cv2.goodFeaturesToTrack(previous, 250, .01, 8, mask=mask)
    if points is None or len(points) < 10:
        return None
    new, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if new is None:
        return None
    offsets = (new - points).reshape(-1, 2)[status.ravel() == 1]
    if len(offsets) < 10:
        return None
    shift = np.median(offsets, axis=0)
    residual = np.linalg.norm(offsets - shift, axis=1)
    if (residual < 3).mean() < .6:
        return None
    return shift
