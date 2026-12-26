# Keep the ID

Track pedestrians in a video of up to 20 seconds (100 MiB maximum). The dashboard shows progress, plays the annotated MP4 and lists the first and last time each track was seen. A person can receive more than one ID after a tracking failure.

## Run locally

From the repository root with Docker Compose installed, run `docker compose up`. The first build needs internet access to download dependencies and verify the pinned [YOLO26n ONNX model](https://huggingface.co/onnx-community/yolo26n-ONNX) by checksum. Open [localhost:8080](http://localhost:8080) once the gateway starts.

Upload [stationary.mp4](samples/stationary.mp4) for a busy crossing (10 s) or [moving.mp4](samples/moving.mp4) for a camera pan across two pedestrians (5.5 s). Watch for missed boxes and new IDs when people overlap or pass in front of a car. These are demonstration clips. The scores below use MOT17.

**Sample credits.** Both silent MP4 excerpts and their source videos are licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Keep the credits, note edits and share video adaptations under the same licence.

- Stationary view — [People waiting to cross the street](https://commons.wikimedia.org/wiki/File:People_waiting_to_cross_the_street.webm) by Amada44, 4–14 s, resized to 960 × 540.
- Moving view — [Nikon D300s Test Video 01](https://commons.wikimedia.org/wiki/File:Nikon_D300s_Test_Video_01.ogv) by Jon 'ShakataGaNai' Davis, 0–5.5 s, 640 × 360. Both clips were trimmed, muted and converted to H.264 at 20 FPS.

## API example (PowerShell)

~~~powershell
$base = "http://localhost:8080"
Invoke-RestMethod "$base/health"
$id = (curl.exe -fsS -F "file=@samples/moving.mp4" "$base/track" | ConvertFrom-Json).job_id
do {
    Start-Sleep -Milliseconds 500
    $job = Invoke-RestMethod "$base/track/$id"
} while ($job.status -in "queued", "processing")
if ($job.status -ne "completed") { throw $job.error }
$job.tracks
Invoke-WebRequest "$base$($job.video_url)" -OutFile "$env:TEMP/keep-the-id-$id.mp4"
~~~

Nginx serves the dashboard and forwards requests to FastAPI. One CPU worker processes videos in order. Up to four jobs can be active or queued. Download results within 30 minutes of completion and before stopping the service.

## Tracking and results

For uploads, ONNX Runtime runs YOLO26n on the CPU. The tracker predicts box edges with a Kalman filter, rejects overlaps below 0.30 IoU and uses SciPy's assignment solver to match boxes one to one. Keeping unmatched tracks for one second helps bridge brief gaps, but an old prediction can claim another person's box. A two-second disappearance normally leads to a new ID.

The improvement masks pedestrians and uses OpenCV optical flow to estimate the median background shift. It moves predicted boxes before matching when enough points agree. A single shift cannot fully correct zoom, rotation or depth-dependent movement.

[TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0, MOT17 pedestrian preprocessing, Intel Core i5-13450HX, 16 GB RAM, Windows 11 Home. Both versions use the same supplied [MOT17](https://motchallenge.net/data/MOT17/) FRCNN detections (score ≥ 0.50). [Sequence split](sequences.json) fixed before tuning on 02 and 05.

| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---:|---:|---:|---:|
| Baseline | MOT17-09-FRCNN (still) | 48.88 | 58.19 | 54.38 | 26 |
| Baseline | MOT17-11-FRCNN (moving) | 50.92 | 55.23 | 57.04 | 59 |
| With camera compensation | MOT17-09-FRCNN (still) | 48.88 | 58.19 | 54.38 | 26 |
| With camera compensation | MOT17-11-FRCNN (moving) | 51.82 | 56.38 | 57.10 | 49 |

On the moving sequence, identity switches fell by 10 (17%) and IDF1 rose by 1.15 points. The still sequence was unchanged at this precision. See [three ID switches with before-and-after frames](results/id_switches/README.md).

To reproduce, use Python 3.12 in a virtual environment. Place [MOT17Labels.zip](https://motchallenge.net/data/MOT17Labels.zip) and the raw previews for [09](https://motchallenge.net/sequenceVideos/MOT17-09-FRCNN-raw.webm) and [11](https://motchallenge.net/sequenceVideos/MOT17-11-FRCNN-raw.webm) in your Downloads folder. Keep their original names.

~~~powershell
python -m pip install -r requirements-test.txt
python -m unittest discover
foreach ($seq in "MOT17-09-FRCNN", "MOT17-11-FRCNN") {
    python mot.py $seq
    python mot.py $seq --motion
    python evaluate.py $seq
}
~~~
