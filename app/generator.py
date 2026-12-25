from __future__ import annotations

import re
from typing import Protocol

import httpx

from app.retrieval import lexical_overlap, tokenize


class Generator(Protocol):
    name: str

    def generate(
        self,
        question: str,
        hits: list[dict],
        history: str = "",
    ) -> str: ...


def _sentences(text: str) -> list[str]:
    body = re.sub(r"^【[^】]+】\s*", "", text.strip())
    return [
        item.strip(" \n•-")
        for item in re.split(r"(?<=[。！？!?；;])\s*|\n+", body)
        if len(item.strip()) >= 8
    ]


class ExtractiveGenerator:
    name = "证据摘要生成（演示）"

    def generate(self, question: str, hits: list[dict], history: str = "") -> str:
        if not hits:
            return "当前知识库中没有找到足够可靠的依据。请换一种问法，或上传包含相关规定的文档。"

        query_tokens = set(tokenize(question))
        asks_for_time = bool(re.search(r"(多久|何时|什么时候|几日|几日|几号)", question))
        asks_for_number = not asks_for_time and bool(
            re.search(r"(多少|几天|几年|几小时|几分钟|标准|比例|上限|下限)", question)
        )
        candidates: list[tuple[float, str, int]] = []
        for hit_index, hit in enumerate(hits, start=1):
            section_bonus = 0.25 * lexical_overlap(question, hit.get("section") or "")
            for sentence in _sentences(hit["text"]):
                overlap = lexical_overlap(question, sentence)
                term_hits = len(query_tokens & set(tokenize(sentence)))
                has_number = bool(
                    re.search(r"\d|[一二三四五六七八九十]+(?:个|天|元|%|小时|分钟|年)", sentence)
                )
                numeric_bonus = (0.34 if asks_for_number else 0.08) if has_number else 0
                has_deadline = bool(
                    re.search(
                        r"(?:在|于)?\s*(?:\d+|[一二三四五六七八九十]+)\s*"
                        r"(?:分钟|小时|个工作日|天|日)(?:内|后|前)",
                        sentence,
                    )
                )
                deadline_bonus = 0.5 if asks_for_time and has_deadline else 0
                score = (
                    overlap
                    + section_bonus
                    + numeric_bonus
                    + deadline_bonus
                    + min(0.18, term_hits * 0.015)
                )
                candidates.append((score, sentence, hit_index))

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected: list[tuple[str, int]] = []
        top_score = candidates[0][0] if candidates else 0.0
        for score, sentence, index in candidates:
            if selected and score < top_score * 0.48:
                break
            if any(sentence in existing or existing in sentence for existing, _ in selected):
                continue
            selected.append((sentence, index))
            if len(selected) == 2:
                break
        if not selected:
            selected = [(_sentences(hits[0]["text"])[0], 1)]

        lines = [
            f"{sentence} [{index}]"
            for sentence, index in selected
        ]
        return "根据知识库中的相关文档：\n\n" + "\n\n".join(lines)


class OllamaGenerator:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"{model} · Ollama"
        self.timeout = timeout

    def generate(self, question: str, hits: list[dict], history: str = "") -> str:
        if not hits:
            return "当前知识库中没有找到足够可靠的依据，无法回答该问题。"
        evidence = "\n\n".join(
            f"[{index}] 文档：{hit['document_title']}；章节：{hit.get('section') or '正文'}\n{hit['text']}"
            for index, hit in enumerate(hits, start=1)
        )
        prompt = f"""你是企业知识助手。请严格依据给定资料回答问题。
要求：
1. 只使用资料中明确出现的信息，不补充常识或猜测；
2. 每个关键结论后用 [编号] 标注来源；
3. 资料不足时明确说明“知识库中未找到相关规定”；
4. 使用简洁、准确的中文，优先给出直接结论。

历史对话（仅供理解指代，不可作为事实依据）：
{history or "无"}

给定资料：
{evidence}

问题：{question}
回答："""
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
            )
            response.raise_for_status()
            answer = response.json().get("message", {}).get("content", "").strip()
        if not answer:
            raise RuntimeError("Ollama 未返回有效回答")
        return answer

