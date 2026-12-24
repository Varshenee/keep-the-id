"""CPU person detector using the ONNX Community YOLO26n export."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from tracker import overlap
import cv2
import numpy as np
import onnxruntime as ort
from scipy.special import expit

MODEL = Path(__file__).with_name("yolo26n.onnx")
URL = "https://huggingface.co/onnx-community/yolo26n-ONNX/resolve/a8dc7e14743e1cea8ccd493bd99b4c2827de1acf/onnx/model.onnx"
DIGEST = "cda08d9440217e243e075ee839f40383c59b3f973e493f9f6c7452922a69436e"


def prepare():
    content = MODEL.read_bytes() if MODEL.exists() else None
    if content is None or sha256(content).hexdigest() != DIGEST:
        with urlopen(URL, timeout=90) as response:
            content = response.read()
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError("Unexpected YOLO26n weights")
        MODEL.write_bytes(content)
    return MODEL


def suppress_duplicates(boxes):
    """Greedy NMS on confidence-ordered person boxes."""
    if len(boxes) < 2:
        return boxes
    scores = overlap(boxes, boxes)
    keep = []
    for i in range(len(boxes)):
        if not keep or scores[i, keep].max() <= .65:
            keep.append(i)
    return boxes[keep]


class Detector:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(prepare()), options,
                                            providers=["CPUExecutionProvider"])

    def __call__(self, image):
        height, width = image.shape[:2]
        rgb = cv2.resize(image, (640, 640))[:, :, ::-1]
        pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        logits, boxes = self.session.run(["logits", "pred_boxes"], {"pixel_values": pixels})
        # Class zero is person. The export returns normalized center and size.
        keep = (expit(logits[0, :, 0]) >= .35) & (logits[0].argmax(axis=1) == 0)
        center, size = np.split(boxes[0, keep], 2, axis=1)
        corners = np.hstack([center - size / 2, center + size / 2])
        corners = corners.clip(0, 1) * [width, height, width, height]
        valid = (corners[:, 2:] > corners[:, :2]).all(axis=1)
        order = np.argsort(-logits[0, keep, 0][valid], kind="stable")
        return suppress_duplicates(corners[valid][order])


if __name__ == "__main__":
    print(prepare())
