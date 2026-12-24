"""Render synchronized baseline and motion-corrected tracking predictions."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from mot import load_sequence


def read_rows(path):
    frames = defaultdict(list)
    with path.open() as file:
        for row in csv.reader(file):
            frame, identity = map(int, row[:2])
            x, y, w, h = map(float, row[2:6])
            frames[frame].append((identity, [x-1, y-1, x-1+w, y-1+h]))
    return frames


def render(name, folder):
    info, _ = load_sequence(folder / 'MOT17Labels.zip', name)
    versions = ['baseline', 'motion']
    tracks = [read_rows(Path('runs') / v / 'data' / (name+'.txt')) for v in versions]
    video = cv2.VideoCapture(str(folder / (name+'-raw.webm')))
    fps = info.getint('frameRate')
    if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS)-fps) > .1:
        raise ValueError('Missing or incompatible preview')
    width = 640
    height = 2 * round(320 * info.getint('imHeight') / info.getint('imWidth'))
    scale = np.tile([width/info.getint('imWidth'), height/info.getint('imHeight')], 2)
    output = Path('runs') / (name+'-comparison.mp4')
    writer = ffmpeg.write_frames(str(output), (width*2, height+44), fps=fps,
                                 pix_fmt_in='bgr24', macro_block_size=2, codec='libx264',
                                 output_params=['-movflags', '+faststart', '-threads', '3'])
    writer.send(None)
    try:
        for frame in range(1, info.getint('seqLength')+1):
            ok, image = video.read()
            if not ok:
                raise ValueError(f'Preview ended before frame {frame}')
            base = cv2.resize(image, (width, height))
            canvas = np.full((height+44, width*2, 3), (34,25,17), np.uint8)
            for index, title in enumerate(['Baseline', 'Camera compensation']):
                left = index * width
                pane = canvas[44:, left:left+width]
                pane[:] = base
                accent = (255,193,115) if not index else (182,230,76)
                cv2.putText(canvas, title, (left+14,29), 0,.68,accent,2,cv2.LINE_AA)
                cv2.putText(canvas, f'{name[:8]}    Frame {frame:03}', (left+415,28),
                            0,.5,(230,230,230),1,cv2.LINE_AA)
                for identity, box in tracks[index][frame]:
                    x,y,r,b = np.rint(box*scale).astype(int)
                    color = (75+identity*53%180, 180+identity*29%75, 80+identity*89%175)
                    cv2.rectangle(pane,(x,y),(r,b),color,2)
                    x = max(0,min(width-42,x))
                    y = max(16,min(height-1,y))
                    cv2.rectangle(pane,(x,y-16),(x+40,y),color,-1)
                    cv2.putText(pane,str(identity),(x+3,y-3),0,.45,(15,15,15),1,cv2.LINE_AA)
            writer.send(canvas)
    finally:
        writer.close()
        video.release()
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', choices=[f'MOT17-{i:02}-FRCNN' for i in (2,4,5,9,10,11,13)])
    parser.add_argument('--data', type=Path, default=Path.home() / 'Downloads')
    args = parser.parse_args()
    render(args.sequence, args.data)
