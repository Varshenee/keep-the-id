"""Process a local clip one frame at a time, without MOT labels."""
import math
import cv2
import imageio_ffmpeg
from motion import estimate
from tracker import Tracker


def process(source, output, detect, progress):
    video = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    writer = None
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        if not video.isOpened() or not 0 < fps <= 240 or not math.isfinite(count):
            raise ValueError("Upload a readable video with a valid frame rate.")
        if count > 20 * fps + .01:
            raise ValueError("Please trim the clip to 20 seconds or less.")
        tracker = Tracker(fps)
        seen = {}
        previous, boxes = None, []
        index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if index + 1 > 20 * fps + .01:
                raise ValueError("Please trim the clip to 20 seconds or less.")
            h, w = frame.shape[:2]
            scale = min(1, 1280 / max(h, w))
            width, height = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
            if min(width, height) < 2:
                raise ValueError("Unsupported frame dimensions.")
            if writer is None:
                dimensions = width, height
                writer = imageio_ffmpeg.write_frames(
                    str(output), dimensions, fps=fps, pix_fmt_in="bgr24", macro_block_size=2,
                    codec="libx264", output_params=["-movflags", "+faststart", "-threads", "2"])
                writer.send(None)
            if dimensions != (width, height):
                raise ValueError("The video changes resolution mid-clip.")
            frame = cv2.resize(frame, dimensions)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            shift = None if previous is None else estimate(previous, gray, boxes)
            boxes = detect(frame)
            previous = gray
            for identity, box in tracker.step(boxes, shift).items():
                t = round(index / fps, 3)
                seen.setdefault(identity, dict(id=identity, first_seen=t))["last_seen"] = t
                x,y,r,b = map(round, box)
                color = (75 + identity*53 % 180, 220, 80 + identity*89 % 175)
                cv2.rectangle(frame, (x,y), (r,b), color, 2)
                x, y = max(0,min(width-78,x)), max(22,y)
                cv2.rectangle(frame, (x,y-22), (x+77,y), color, -1)
                cv2.putText(frame, f"ID {identity}", (x+3,y-5), 0,.53,(12,18,22),1,cv2.LINE_AA)
            writer.send(frame)
            index += 1
            progress(min(99, int(100 * index / max(1, count or fps*20))))
        if not index or count > index + 1:
            raise ValueError("The clip is empty, incomplete or unreadable.")
        return list(seen.values())
    finally:
        video.release()
        if writer is not None:
            writer.close()
