"""Read MOT17 public detections and write MOTChallenge result rows."""
import argparse
from configparser import ConfigParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from tracker import Tracker
from motion import estimate


def load_sequence(archive, name):
    prefix = f"train/{name}/"
    config = ConfigParser()
    frames = defaultdict(list)
    with ZipFile(archive) as z:
        config.read_string(z.read(prefix + "seqinfo.ini").decode())
        lines = z.read(prefix + "det/det.txt").decode().splitlines()
        for row in csv.reader(lines):
            x, y, w, h, score = map(float, row[2:7])
            if score >= .5 and w > 0 and h > 0:
                frames[int(row[0])].append([x-1, y-1, x-1+w, y-1+h])
    return config["Sequence"], frames


def run(name, data, output, compensate):
    info, frames = load_sequence(data / "MOT17Labels.zip", name)
    fps = info.getint("frameRate")
    tracker = Tracker(fps)
    video = None
    previous = None
    previous_boxes = []
    rows = []
    if compensate:
        video = cv2.VideoCapture(str(data / f"{name}-raw.webm"))
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - fps) > .1:
            raise ValueError("Missing preview or frame rate mismatch")
    try:
        for frame in range(1, info.getint("seqLength")+1):
            boxes = np.asarray(frames[frame]).reshape(-1, 4)
            shift = None
            if video is not None:
                ok, image = video.read()
                if not ok:
                    raise ValueError(f"Preview ended before frame {frame}")
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                scale = np.array([gray.shape[1]/info.getint("imWidth"),
                                  gray.shape[0]/info.getint("imHeight")])
                if previous is not None:
                    shift = estimate(previous, gray, previous_boxes)
                    if shift is not None:
                        shift = shift / scale
                previous = gray
                previous_boxes = boxes * np.tile(scale, 2)
            for identity, (x,y,r,b) in tracker.step(boxes, shift).items():
                rows.append([frame, identity, x+1, y+1, r-x, b-y, 1, -1, -1, -1])
        if video is not None and video.grab():
            raise ValueError("Preview has extra frames")
    finally:
        if video is not None:
            video.release()
    path = output / ("motion" if compensate else "baseline") / "data"
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"{name}.txt").open("w", newline="") as file:
        csv.writer(file).writerows(rows)
    print(name, len(rows), "observations written to", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    split = json.loads(Path("sequences.json").read_text(encoding="utf-8-sig"))
    parser.add_argument("sequence", choices=split["tuning"] + split["testing"])
    parser.add_argument("--data", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--motion", action="store_true")
    args = parser.parse_args()
    run(args.sequence, args.data, Path("runs"), args.motion)
