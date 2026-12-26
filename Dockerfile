FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-app.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-app.txt
COPY detector.py tracker.py ./
# Download and verify the pinned model once during the build.
RUN python detector.py
COPY api.py jobs.py motion.py processor.py index.html ./
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
