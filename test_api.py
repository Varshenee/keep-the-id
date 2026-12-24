import time
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from api import app


class ApiTest(unittest.TestCase):
    @patch("api.Detector")
    def test_job(self, detector):
        def fake(source, output, detect, progress):
            progress(50)
            output.write_bytes(b"test")
            return [dict(id=1, first_seen=0, last_seen=1)]

        with patch("api.process", fake), TestClient(app) as client:
            self.assertTrue(client.get("/health").json()["ready"])
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/track/missing").status_code, 404)
            self.assertEqual(client.post("/track", files={"file": ("clip.mp4", b"")}).status_code, 400)
            response = client.post("/track", files={"file": ("clip.mp4", b"clip")})
            self.assertEqual(response.status_code, 202)
            for _ in range(100):
                job = client.get("/track/" + response.json()["job_id"]).json()
                if job["status"] == "completed":
                    break
                time.sleep(.01)
            self.assertEqual(job["progress"], 100)
            self.assertEqual(job["tracks"][0]["id"], 1)
            self.assertEqual(client.get(job["video_url"]).content, b"test")
