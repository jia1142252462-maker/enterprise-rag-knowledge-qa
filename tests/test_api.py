from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.service import ApplicationService

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        app.state.service = ApplicationService(
            Settings(data_dir=Path(cls.temp.name), knowledge_dir=KNOWLEDGE_DIR),
            seed=True,
        )
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_home_and_health(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("知溯", home.text)
        health = self.client.get("/api/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["mode"], "demo")

    def test_ask_and_fetch_source(self) -> None:
        response = self.client.post(
            "/api/ask",
            json={"question": "年假连续休假超过几天要提前十天申请？", "session_id": "api-test"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertGreater(len(payload["citations"]), 0)
        source = self.client.get(payload["citations"][0]["source_url"].split("#")[0])
        self.assertEqual(source.status_code, 200)
        self.assertIn("年休假", source.text)

    def test_upload_rejects_empty_file(self) -> None:
        response = self.client.post(
            "/api/documents/upload",
            files={"file": ("empty.md", b"", "text/markdown")},
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()

