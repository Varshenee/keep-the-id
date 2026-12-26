import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from jobs import JobStore
from api import app


class RetentionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = 0
        self.store = JobStore(self.root, 10, clock=lambda: self.now)
        self.store.add("clip")
        self.path = self.root / "clip.mp4"
        self.path.write_bytes(b"example")

    def test_timer_starts_at_completion(self):
        self.now = 90
        self.store.sweep()
        self.assertEqual(self.store.status("clip")["status"], "queued")
        self.store.update("clip", status="processing")
        self.now = 150
        self.store.sweep()
        self.assertTrue(self.path.exists())
        self.store.update("clip", status="completed")
        self.now = 159
        self.assertEqual(self.store.status("clip")["expires_in_seconds"], 1)
        self.now = 160
        with self.assertRaises(HTTPException) as err:
            self.store.status("clip")
        self.assertEqual(err.exception.status_code, 410)
        self.store.sweep()
        self.assertFalse(self.path.exists())
        self.assertFalse(self.store.jobs)

    def test_two_downloads_protect_file_until_both_finish(self):
        self.store.update("clip", status="completed")
        with self.store.download("clip"):
            with self.store.download("clip"):
                self.now = 11
                self.store.sweep()
                self.assertTrue(self.path.exists())
                with self.assertRaises(HTTPException) as err:
                    with self.store.download("clip"):
                        self.fail("New downloads must be blocked")
                self.assertEqual(err.exception.status_code, 410)
            self.store.sweep()
            self.assertTrue(self.path.exists())
        self.store.sweep()
        self.assertFalse(self.path.exists())

    def test_failed_job_and_retry(self):
        self.store.update("clip", status="failed")
        self.now = 11
        with patch.object(Path, "unlink", side_effect=PermissionError), self.assertLogs(level="WARNING"):
            self.store.sweep()
        self.assertIn("clip", self.store.jobs)
        self.store.sweep()
        self.assertFalse(self.path.exists())
        self.assertFalse(self.store.jobs)

    def test_expiry_history_is_bounded(self):
        for i in range(200):
            self.store.add(str(i))
            self.store.update(str(i), status="failed")
        self.now = 20
        self.store.sweep()
        self.assertEqual(len(self.store.expired), 128)
        self.assertEqual(list(self.store.jobs), ["clip"])

    @patch("api.Detector")
    def test_api_expired_result(self, detector):
        with TestClient(app) as client:
            store = app.state.store
            store.clock = lambda: self.now
            store.add("clip")
            self.assertEqual(client.get("/results/clip.mp4").status_code, 409)
            (store.root / "clip.mp4").write_bytes(b"sample")
            store.update("clip", status="completed")
            part = client.get("/results/clip.mp4", headers={"Range": "bytes=1-3"})
            self.assertEqual(part.status_code, 206)
            self.assertEqual(part.content, b"amp")
            self.now += store.ttl
            store.sweep()
            self.assertFalse(store.jobs)
            for url in ("/track/clip", "/results/clip.mp4"):
                self.assertEqual(client.get(url).status_code, 410)

    def test_invalid_configuration(self):
        for ttl in (-1, 0, 86401):
            with self.assertRaises(ValueError):
                JobStore(self.root, ttl)
