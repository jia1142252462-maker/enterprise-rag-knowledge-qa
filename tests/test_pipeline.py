from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.service import ApplicationService

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        settings = Settings(data_dir=Path(self.temp.name), knowledge_dir=KNOWLEDGE_DIR)
        self.service = ApplicationService(settings, seed=True)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_seed_corpus_is_indexed(self) -> None:
        documents, chunks = self.service.store.counts()
        self.assertEqual(documents, 8)
        self.assertGreater(chunks, 30)

    def test_policy_answer_has_document_citation(self) -> None:
        response = self.service.ask("一线城市出差住宿费每晚最多报销多少？", "test", None)
        self.assertIn("600", response.answer)
        self.assertGreater(len(response.citations), 0)
        self.assertEqual(response.citations[0].filename, "01-员工差旅与费用报销制度.md")
        self.assertTrue(response.citations[0].source_url.startswith("/api/documents/"))

    def test_it_incident_answer_contains_response_target(self) -> None:
        response = self.service.ask("P1 重大故障多久必须响应？", "test", None)
        self.assertIn("15 分钟", response.answer)
        self.assertEqual(response.citations[0].filename, "07-IT服务级别协议.md")

    def test_followup_uses_recent_question_for_retrieval(self) -> None:
        self.service.ask("出差住宿标准是多少？", "followup", None)
        response = self.service.ask("那餐费呢？", "followup", None)
        self.assertEqual(response.citations[0].filename, "01-员工差旅与费用报销制度.md")
        self.assertIn("餐", response.citations[0].section or "")

    def test_greeting_routes_without_citations(self) -> None:
        response = self.service.ask("你好", "chat", None)
        self.assertEqual(response.route, "chat")
        self.assertEqual(response.citations, [])

    def test_upload_replaces_same_filename(self) -> None:
        first = self.service.upload_document(
            "测试制度.md",
            "# 测试制度\n\n## 规则\n\n旧规则提交期限为 5 天。".encode(),
        )
        second = self.service.upload_document(
            "测试制度.md",
            "# 测试制度\n\n## 规则\n\n新规则提交期限为 8 天。".encode(),
        )
        self.assertEqual(first.document_id, second.document_id)
        self.assertEqual(self.service.store.counts()[0], 9)
        response = self.service.ask("测试制度提交期限是几天？", "upload", None)
        self.assertIn("8", response.answer)

    def test_delete_removes_document(self) -> None:
        upload = self.service.upload_document(
            "待删除.txt",
            "## 临时制度\n\n这是一个用于删除测试的临时文档。".encode(),
        )
        self.assertTrue(self.service.delete_document(upload.document_id))
        self.assertIsNone(self.service.store.get_document(upload.document_id))
        self.assertEqual(self.service.store.counts()[0], 8)

    def test_rejects_unsupported_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "仅支持"):
            self.service.upload_document("script.exe", b"not a document")


if __name__ == "__main__":
    unittest.main()

