from __future__ import annotations

import operator
import re
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.generator import Generator
from app.memory import ConversationMemory
from app.retriever import HybridRetriever


class RAGState(TypedDict, total=False):
    question: str
    session_id: str
    history: str
    search_query: str
    route: str
    candidates: list[dict[str, Any]]
    hits: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    stages: Annotated[list[dict[str, Any]], operator.add]
    top_k: int


CHAT_PATTERNS = {
    "你好",
    "您好",
    "hi",
    "hello",
    "谢谢",
    "感谢",
    "再见",
    "在吗",
}
FOLLOWUP_PATTERN = re.compile(r"(这个|那个|它|其|上述|前面|刚才|那如果|那怎么|还有呢|呢[？?]?$)")


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: Generator,
        memory: ConversationMemory,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.memory = memory
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(RAGState)
        graph.add_node("route", self._route)
        graph.add_node("rewrite", self._rewrite)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("rerank", self._rerank)
        graph.add_node("generate", self._generate)
        graph.add_node("chat", self._chat)
        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            lambda state: "chat" if state["route"] == "chat" else "rewrite",
            {"chat": "chat", "rewrite": "rewrite"},
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "generate")
        graph.add_edge("chat", END)
        graph.add_edge("generate", END)
        return graph.compile()

    def _stage(self, state: RAGState, name: str, label: str, detail: str, started: float) -> list[dict]:
        import time

        return [
            {
                "name": name,
                "label": label,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "detail": detail,
            }
        ]

    def _route(self, state: RAGState) -> dict[str, Any]:
        import time

        started = time.perf_counter()
        normalized = re.sub(r"[\s，。！？!?]", "", state["question"]).lower()
        route = "chat" if normalized in CHAT_PATTERNS else "knowledge"
        detail = "问候或闲聊，无需检索" if route == "chat" else "识别为知识库问题"
        return {
            "route": route,
            "stages": self._stage(state, "route", "意图路由", detail, started),
        }

    def _chat(self, state: RAGState) -> dict[str, Any]:
        normalized = re.sub(r"[\s，。！？!?]", "", state["question"]).lower()
        if normalized in {"谢谢", "感谢"}:
            answer = "不客气。如果还需要核对制度或产品文档，直接告诉我具体问题。"
        elif normalized in {"再见"}:
            answer = "再见，必要时随时回来查阅知识库。"
        else:
            answer = "你好，我是知溯企业知识助手。你可以询问制度、产品手册或技术规范，我会给出带原文出处的回答。"
        return {"answer": answer, "citations": [], "hits": []}

    def _rewrite(self, state: RAGState) -> dict[str, Any]:
        import time

        started = time.perf_counter()
        question = state["question"].strip()
        recent_question = self.memory.recent_question(state["session_id"])
        is_followup = len(question) <= 12 or bool(FOLLOWUP_PATTERN.search(question))
        # Repeat the current utterance so a short topic switch ("那餐费呢") outweighs
        # the older question while still providing useful context terms.
        standalone = (
            f"{question} {question} {recent_question}"
            if recent_question and is_followup
            else question
        )
        detail = "结合上一轮问题补全指代" if standalone != question else "问题语义完整"
        return {
            "search_query": standalone,
            "stages": self._stage(state, "rewrite", "问题理解", detail, started),
        }

    def _retrieve(self, state: RAGState) -> dict[str, Any]:
        import time

        started = time.perf_counter()
        candidates = self.retriever.retrieve(state["search_query"])
        return {
            "candidates": candidates,
            "stages": self._stage(
                state,
                "retrieve",
                "混合检索",
                f"BM25 + 向量召回 {len(candidates)} 个候选",
                started,
            ),
        }

    def _rerank(self, state: RAGState) -> dict[str, Any]:
        import time

        started = time.perf_counter()
        hits = self.retriever.rerank(state["search_query"], state["candidates"], state.get("top_k"))
        return {
            "hits": hits,
            "stages": self._stage(
                state,
                "rerank",
                "精排与筛选",
                f"重排 {len(state['candidates'])} 个候选，保留 Top-{len(hits)}",
                started,
            ),
        }

    def _generate(self, state: RAGState) -> dict[str, Any]:
        import time

        started = time.perf_counter()
        answer = self.generator.generate(state["question"], state["hits"], state.get("history", ""))
        citations = [
            {
                "index": index,
                "document_id": hit["document_id"],
                "document_title": hit["document_title"],
                "filename": hit["filename"],
                "chunk_id": hit["chunk_id"],
                "chunk_index": hit["chunk_index"],
                "section": hit.get("section"),
                "page": hit.get("page"),
                "score": hit["score"],
                "snippet": hit["text"][:420],
                "source_url": (
                    f"/api/documents/{hit['document_id']}/source"
                    f"?chunk={hit['chunk_id']}#chunk-{hit['chunk_id']}"
                ),
            }
            for index, hit in enumerate(state["hits"], start=1)
        ]
        return {
            "answer": answer,
            "citations": citations,
            "stages": self._stage(
                state,
                "generate",
                "受约束生成",
                f"基于 {len(state['hits'])} 段证据生成答案",
                started,
            ),
        }

    def invoke(self, question: str, session_id: str, top_k: int | None = None) -> RAGState:
        return self.graph.invoke(
            {
                "question": question.strip(),
                "session_id": session_id,
                "history": self.memory.context_text(session_id),
                "top_k": top_k or self.retriever.rerank_top_k,
                "stages": [],
            }
        )

