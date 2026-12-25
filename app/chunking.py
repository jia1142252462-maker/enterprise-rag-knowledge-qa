from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
SENTENCE_END_RE = re.compile(r"(?<=[。！？!?；;])")


@dataclass(frozen=True)
class ChunkDraft:
    chunk_id: str
    text: str
    chunk_index: int
    section: str | None
    page: int | None = None
    strategy: str = "recursive"


def extract_title(text: str, fallback: str) -> str:
    for match in HEADING_RE.finditer(text):
        if len(match.group(1)) == 1:
            return _clean_space(match.group(2))[:80]
    first_line = next((line.strip(" #\t") for line in text.splitlines() if line.strip()), "")
    return _clean_space(first_line)[:80] or fallback


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _sections(text: str, default_title: str) -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [(default_title, text.strip())]

    sections: list[tuple[str, str]] = []
    preface = text[: matches[0].start()].strip()
    if preface:
        sections.append((default_title, preface))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((_clean_space(match.group(2)), text[match.end() : end].strip()))
    return [(name, body) for name, body in sections if body]


def _split_units(text: str, limit: int) -> list[str]:
    """Recursively preserve paragraphs, sentences, then hard boundaries."""
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    units = [item.strip() for item in re.split(r"\n\s*\n+", text) if item.strip()]
    if len(units) <= 1:
        units = [item.strip() for item in SENTENCE_END_RE.split(text) if item.strip()]
    if len(units) <= 1:
        return [text[i : i + limit] for i in range(0, len(text), limit)]

    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > limit:
            if current:
                chunks.append(current)
                current = ""
            pieces = [unit[i : i + limit] for i in range(0, len(unit), limit)]
            chunks.extend(pieces[:-1])
            current = pieces[-1]
        elif not current:
            current = unit
        elif len(current) + 1 + len(unit) <= limit:
            current += "\n" + unit
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _with_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) < 2:
        return chunks
    result = [chunks[0]]
    previous = chunks[0]
    for chunk in chunks[1:]:
        tail = previous[-overlap:]
        if tail and tail not in chunk:
            result.append(tail + "\n" + chunk)
        else:
            result.append(chunk)
        previous = chunk
    return result


def _chunk_id(document_id: str, index: int, text: str) -> str:
    raw = f"{document_id}:{index}:{text[:80]}".encode()
    return f"c_{hashlib.sha1(raw).hexdigest()[:14]}"


def split_document(
    text: str,
    document_id: str,
    title: str,
    *,
    strategy: str = "recursive",
    chunk_size: int = 520,
    overlap: int = 80,
) -> list[ChunkDraft]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []

    if strategy == "fixed":
        step = max(1, chunk_size - overlap)
        raw = [text[i : i + chunk_size] for i in range(0, len(text), step)]
        labelled = [(title, item) for item in raw]
    elif strategy == "heading":
        labelled = []
        for section, body in _sections(text, title):
            labelled.extend((section, piece) if piece else (section, body) for piece in _split_units(body, chunk_size))
    else:
        labelled = []
        for section, body in _sections(text, title):
            pieces = _split_units(body, max(80, chunk_size - min(40, len(section) + 2)))
            labelled.extend((section, piece) for piece in pieces)

    if strategy == "recursive":
        # Overlap only consecutive pieces inside the same heading.
        grouped: list[tuple[str, str]] = []
        buffer: list[str] = []
        last_section: str | None = None
        for section, piece in labelled:
            if last_section is not None and section != last_section:
                grouped.extend((last_section, item) for item in _with_overlap(buffer, overlap))
                buffer = []
            buffer.append(piece)
            last_section = section
        if last_section is not None:
            grouped.extend((last_section, item) for item in _with_overlap(buffer, overlap))
        labelled = grouped

    drafts: list[ChunkDraft] = []
    for index, (section, piece) in enumerate(labelled):
        rendered = f"【{section}】\n{piece}" if section and not piece.startswith(section) else piece
        drafts.append(
            ChunkDraft(
                chunk_id=_chunk_id(document_id, index, rendered),
                text=rendered.strip(),
                chunk_index=index,
                section=section,
                strategy=strategy,
            )
        )
    return drafts


def compare_strategies(
    documents: list[dict[str, str]],
    queries: list[str],
    *,
    chunk_size: int = 520,
    overlap: int = 80,
) -> list[dict[str, object]]:
    """Small reproducible comparison helper; it does not claim production metrics."""
    from app.retrieval import tokenize

    results: list[dict[str, object]] = []
    for strategy in ("fixed", "heading", "recursive"):
        chunks: list[str] = []
        for doc in documents:
            drafts = split_document(
                doc["text"],
                doc["id"],
                doc["title"],
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            chunks.extend(chunk.text for chunk in drafts)
        hit_at_1 = 0
        for query in queries:
            query_tokens = set(tokenize(query))
            scores = [len(query_tokens & set(tokenize(chunk))) for chunk in chunks]
            if scores and max(scores) > 0:
                hit_at_1 += 1
        results.append(
            {
                "strategy": strategy,
                "chunks": len(chunks),
                "avg_characters": round(sum(map(len, chunks)) / max(1, len(chunks))),
                "lexical_hit_at_1": round(hit_at_1 / max(1, len(queries)), 3),
            }
        )
    return results

