"""Cut a document at its headings, and join short sections until a chunk is large enough."""

import re

from answers.domain import Chunk, Document

_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Rs|e\.g|i\.e|vs|No|Inc|Ltd|St)\.$", re.IGNORECASE)
_SECTION_BREAK = re.compile(r"\n\n+")
_HEADING = re.compile(r"^#{1,3} ")
_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}(?=[^`]*$)|~{3,})")


def count_tokens(text: str) -> int:
    """A quick estimate: words and punctuation marks. Good enough to size chunks, not to work out cost."""
    return len(_TOKEN.findall(text))


def split_sections(text: str) -> list[str]:
    """Split text on blank lines, stripping whitespace and dropping empty segments."""
    return [part.strip() for part in _SECTION_BREAK.split(text) if part.strip()]


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for line in text.splitlines():
        merged = ""
        for part in _SENTENCE_END.split(line):
            cleaned = part.strip()
            if not cleaned:
                continue
            if merged and _ABBREVIATION.search(merged):
                merged = f"{merged} {cleaned}"
            elif merged:
                sentences.append(merged)
                merged = cleaned
            else:
                merged = cleaned
        if merged:
            sentences.append(merged)
    return sentences


def _split_oversized(text: str, limit: int) -> list[str]:
    """Split a single sentence exceeding `limit` tokens on word (or token) boundaries."""
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for word in text.split():
        word_tokens = count_tokens(word)
        if word_tokens > limit:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_tokens = 0
            matches = list(_TOKEN.finditer(word))
            for start in range(0, len(matches), limit):
                span_start = matches[start].start()
                span_end = matches[min(start + limit, len(matches)) - 1].end()
                chunks.append(word[span_start:span_end])
            continue
        if current and current_tokens + word_tokens > limit:
            chunks.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(word)
        current_tokens += word_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_long(section: str, limit: int) -> list[str]:
    """Cut a section that is too long between paragraphs or sentences, repeating its heading in every part."""
    heading, _, body = section.partition("\n") if section.startswith("#") else ("", "", section)
    body_limit = max(1, limit - count_tokens(heading))
    paragraphs = split_sections(body)
    if not paragraphs:
        return [heading.strip()] if heading.strip() else []

    parts: list[str] = []
    current = ""
    current_tokens = 0
    for paragraph in paragraphs:
        first_in_paragraph = True
        for sentence in split_sentences(paragraph):
            pieces = _split_oversized(sentence, body_limit) if count_tokens(sentence) > body_limit else [sentence]
            for piece in pieces:
                piece_tokens = count_tokens(piece)
                sep = "\n\n" if first_in_paragraph else " "
                if current and current_tokens + piece_tokens > body_limit:
                    parts.append(current)
                    current = piece
                    current_tokens = piece_tokens
                elif current:
                    current = f"{current}{sep}{piece}"
                    current_tokens += piece_tokens
                else:
                    current = piece
                    current_tokens = piece_tokens
                first_in_paragraph = False
    if current:
        parts.append(current)
    return [f"{heading}\n{part}".strip() for part in parts]


def _split_headings(body: str) -> list[str]:
    """Split markdown on level 1-3 headings outside fenced code blocks."""
    sections: list[str] = []
    current: list[str] = []
    fence: tuple[str, int] | None = None
    for line in body.splitlines():
        if fence is None:
            if match := _FENCE_OPEN.match(line):
                marker = match.group(1)
                fence = (marker[0], len(marker))
            elif _HEADING.match(line) and current:
                section = "\n".join(current).strip()
                if section:
                    sections.append(section)
                current = []
        else:
            char, length = fence
            if re.match(rf"^[ \t]*{re.escape(char)}{{{length},}}[ \t]*$", line):
                fence = None
        current.append(line)
    if current:
        section = "\n".join(current).strip()
        if section:
            sections.append(section)
    return sections


def chunk_document(document: Document, limit: int) -> list[Chunk]:
    sections = _split_headings(document.body)
    pieces: list[str] = []
    for section in sections:
        pieces.extend(_split_long(section, limit) if count_tokens(section) > limit else [section])

    bodies: list[str] = []
    for piece in pieces:
        joined = f"{bodies[-1]}\n\n{piece}" if bodies else piece
        if bodies and count_tokens(joined) <= limit:
            bodies[-1] = joined
        else:
            bodies.append(piece)
    return [
        Chunk(f"{document.source_id}#{number}", document.source_id, document.title, body)
        for number, body in enumerate(bodies, 1)
    ]
