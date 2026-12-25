from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any


class ConversationMemory:
    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=max_turns)
        )
        self._lock = threading.RLock()

    def turns(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [turn.copy() for turn in self._sessions.get(session_id, [])]

    def context_text(self, session_id: str, limit: int = 2) -> str:
        turns = self.turns(session_id)[-limit:]
        return "\n".join(f"用户：{turn['question']}\n助手：{turn['answer']}" for turn in turns)

    def recent_question(self, session_id: str) -> str:
        turns = self.turns(session_id)
        return str(turns[-1]["question"]) if turns else ""

    def append(self, session_id: str, question: str, answer: str, citations: list[str]) -> None:
        with self._lock:
            self._sessions[session_id].append(
                {"question": question, "answer": answer, "citations": citations}
            )

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

