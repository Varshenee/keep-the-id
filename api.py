"""Single-process local tracking service. Run with one Uvicorn worker."""
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from detector import Detector
from processor import process


@asynccontextmanager
async def lifespan(app):
    app.state.detect = Detector()
    app.state.jobs = {}
    app.state.slots = BoundedSemaphore(4)
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        app.state.root = Path(tmp)
        app.state.pool = pool
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    return dict(ready=True, tracker_version="0.1.0", detector="YOLO26n CPU")


def run_job(key, source):
    job = app.state.jobs[key]
    output = source.with_suffix(".mp4")
    job.update(status="processing")
    try:
        tracks = process(source, output, app.state.detect,
                         lambda value: job.update(progress=value))
        if not output.exists() or not output.stat().st_size:
            raise RuntimeError("No encoded output")
        job.update(status="completed", progress=100, tracks=tracks,
                   video_url=f"/results/{key}.mp4")
    except ValueError as exc:
        job.update(status="failed", error=str(exc))
    except Exception:
        logging.exception("Processing failed")
        job.update(status="failed", error="Processing failed. Try a different video.")
    finally:
        app.state.slots.release()
        source.unlink(missing_ok=True)
        if job["status"] == "failed":
            output.unlink(missing_ok=True)


@app.post("/track", status_code=202)
def submit(file: UploadFile):
    if not app.state.slots.acquire(blocking=False):
        raise HTTPException(429, "Queue full. Try again shortly.")
    key = uuid4().hex
    source = app.state.root / (key + ".upload")
    try:
        with source.open("wb") as dest:
            while chunk := file.file.read(1024 * 1024):
                if dest.tell() + len(chunk) > 100 * 1024**2:
                    raise HTTPException(413, "Maximum file size is 100 MB.")
                dest.write(chunk)
            if not dest.tell():
                raise HTTPException(400, "The uploaded file is empty.")
        app.state.jobs[key] = dict(status="queued", progress=0)
        app.state.pool.submit(run_job, key, source)
        return dict(job_id=key)
    except Exception:
        app.state.slots.release()
        app.state.jobs.pop(key, None)
        source.unlink(missing_ok=True)
        raise


@app.get("/track/{job_id}")
def status(job_id: str):
    if job_id not in app.state.jobs:
        raise HTTPException(404, "Unknown job ID.")
    return app.state.jobs[job_id].copy()


@app.get("/results/{job_id}.mp4")
def video(job_id: str):
    if status(job_id)["status"] != "completed":
        raise HTTPException(409, "Video is not ready.")
    return FileResponse(app.state.root / (job_id + ".mp4"), media_type="video/mp4")
