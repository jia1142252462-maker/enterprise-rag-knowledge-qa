from __future__ import annotations

import unittest

from app.chunking import compare_strategies, extract_title, split_document


class ChunkingTests(unittest.TestCase):
    def test_extracts_h1_title(self) -> None:
        self.assertEqual(extract_title("# 报销制度\n\n## 标准\n正文", "fallback"), "报销制度")

    def test_heading_strategy_keeps_section_metadata(self) -> None:
        text = "# 制度\n\n## 住宿标准\n\n一线城市 600 元。\n\n## 报销时限\n\n返程后 10 个工作日。"
        chunks = split_document(text, "doc", "制度", strategy="heading", chunk_size=80)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any(chunk.section == "住宿标准" for chunk in chunks))
        self.assertTrue(any("10 个工作日" in chunk.text for chunk in chunks))

    def test_recursive_strategy_splits_long_text(self) -> None:
        text = "# 文档\n\n" + "。".join(f"第{i}条规则说明内容需要完整记录" for i in range(30))
        chunks = split_document(
            text,
            "doc",
            "文档",
            strategy="recursive",
            chunk_size=120,
            overlap=20,
        )
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(chunk.text for chunk in chunks))

    def test_strategy_comparison_is_reproducible(self) -> None:
        documents = [
            {"id": "1", "title": "制度", "text": "# 制度\n\n## 报销\n\n返程后十日内提交。"},
        ]
        first = compare_strategies(documents, ["返程后多久提交"])
        second = compare_strategies(documents, ["返程后多久提交"])
        self.assertEqual(first, second)
        self.assertEqual({item["strategy"] for item in first}, {"fixed", "heading", "recursive"})


if __name__ == "__main__":
    unittest.main()

