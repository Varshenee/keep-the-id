"""Single-process local tracking service. Run with one Uvicorn worker."""
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from detector import Detector
from jobs import JobStore
from processor import process


@asynccontextmanager
async def lifespan(app):
    app.state.detect = Detector()
    app.state.slots = BoundedSemaphore(4)
    with TemporaryDirectory() as tmp:
        app.state.root = Path(tmp)
        ttl = int(os.getenv("RESULT_TTL_SECONDS", "1800"))
        app.state.store = JobStore(app.state.root, ttl)
        with app.state.store.maintenance(), ThreadPoolExecutor(max_workers=1) as pool:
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
    store = app.state.store
    output = source.with_suffix(".mp4")
    store.update(key, status="processing")
    try:
        tracks = process(source, output, app.state.detect,
                         lambda value: store.update(key, progress=value))
        if not output.exists() or not output.stat().st_size:
            raise RuntimeError("No encoded output")
        outcome = dict(status="completed", progress=100, tracks=tracks,
                       video_url=f"/results/{key}.mp4")
    except ValueError as exc:
        outcome = dict(status="failed", error=str(exc))
    except Exception:
        logging.exception("Processing failed")
        outcome = dict(status="failed", error="Processing failed. Try a different video.")
    finally:
        app.state.slots.release()
    for path in ([source, output] if outcome["status"] == "failed" else [source]):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logging.warning("File cleanup deferred until expiration", exc_info=True)
    store.update(key, **outcome)


@app.post("/track", status_code=202)
def submit(file: UploadFile):
    if not app.state.slots.acquire(blocking=False):
        raise HTTPException(429, "Queue full. Try again shortly.")
    key = uuid4().hex
    source = app.state.root / (key + ".upload")
    registered = False
    try:
        with source.open("wb") as dest:
            while chunk := file.file.read(1024 * 1024):
                if dest.tell() + len(chunk) > 100 * 1024**2:
                    raise HTTPException(413, "Maximum file size is 100 MB.")
                dest.write(chunk)
            if not dest.tell():
                raise HTTPException(400, "The uploaded file is empty.")
        app.state.store.add(key)
        registered = True
        app.state.pool.submit(run_job, key, source)
        return dict(job_id=key)
    except Exception:
        app.state.slots.release()
        if registered:
            app.state.store.update(key, status="failed", error="Unable to queue video.")
        source.unlink(missing_ok=True)
        raise


@app.get("/track/{job_id}")
def status(job_id: str):
    return app.state.store.status(job_id)


def result_path(job_id: str):
    # A request-scoped dependency lives until the file response finishes.
    with app.state.store.download(job_id) as path:
        yield path


@app.get("/results/{job_id}.mp4")
def video(path: Path = Depends(result_path, scope="request")):
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})
