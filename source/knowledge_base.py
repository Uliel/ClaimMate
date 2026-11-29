"""Official knowledge retrieval from local Kol Zchut and Ministry of Health documents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

_SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt"}
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_HEBREW_NIQQUD_RE = re.compile(r"[\u0591-\u05C7]")
_HEBREW_GERSHAYIM_RE = re.compile(r"(?<=[\u05D0-\u05EA])[\"״׳'](?=[\u05D0-\u05EA])")
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_HEBREW_CHAR_RE = re.compile(r"[\u05D0-\u05EA]")
_HEBREW_PREFIXES = frozenset({"ב", "ה", "ו", "כ", "ל", "מ", "ש"})
_MAX_SECTION_CHARS = 1200

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "של",
        "על",
        "את",
        "עם",
        "או",
        "כי",
        "אם",
        "זה",
        "זו",
        "זאת",
        "אלה",
        "אלו",
        "מה",
        "כמה",
        "איך",
        "מתי",
        "איפה",
        "למה",
        "מדוע",
        "מי",
        "אני",
        "אנחנו",
        "אתה",
        "אתם",
        "הוא",
        "היא",
        "הם",
        "הן",
        "לי",
        "לך",
        "לו",
        "לה",
        "לנו",
        "לכם",
        "שלי",
        "שלך",
        "שלו",
        "שלה",
        "שלנו",
        "שלכם",
        "יש",
        "אין",
        "לא",
        "כן",
        "גם",
        "רק",
        "כל",
        "עוד",
        "כבר",
        "אז",
        "בין",
        "אל",
        "מן",
        "אצל",
        "לפי",
        "כמו",
        "האם",
        "ב",
        "ה",
        "ו",
        "כ",
        "ל",
        "מ",
        "ש",
    }
)


@dataclass
class DocumentPassage:
    """A retrieved passage from an official document in ``data/``.

    Attributes:
        source_file: Relative path or filename of the source document under ``data/``.
        section_heading: Section or heading title containing the passage, if available.
        text: Verbatim text excerpt from the official document.
    """

    source_file: str
    section_heading: str
    text: str


def _normalize_hebrew(text: str) -> str:
    """Strip Hebrew niqqud and join Hebrew acronym gershayim/geresh for matching."""
    cleaned = _HEBREW_NIQQUD_RE.sub("", text)
    return _HEBREW_GERSHAYIM_RE.sub("", cleaned)


def _tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric/Unicode word tokens from ``text``."""
    return _TOKEN_RE.findall(_normalize_hebrew(text).lower())


def _unique_tokens(tokens: list[str]) -> list[str]:
    """Deduplicate tokens while preserving order."""
    return list(dict.fromkeys(tokens))


def _iter_document_files(data_dir: str) -> list[Path]:
    """Return sorted Markdown and text files inside ``data_dir``, or ``[]`` if absent."""
    base = Path(data_dir)
    if not base.exists() or not base.is_dir():
        return []
    files = [
        path
        for path in base.rglob("*")
        if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.relative_to(base).as_posix())


def _chunk_section_text(text: str) -> list[str]:
    """Keep short sections intact and split long sections on paragraph boundaries."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= _MAX_SECTION_CHARS:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        added_len = len(para) + (2 if current else 0)
        if current and current_len + added_len > _MAX_SECTION_CHARS:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _extract_passages(file_path: Path, base_dir: Path) -> list[DocumentPassage]:
    """Parse a Markdown or text file into ``DocumentPassage`` entries."""
    try:
        raw_text = file_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []

    source_file = file_path.relative_to(base_dir).as_posix()
    passages: list[DocumentPassage] = []
    current_heading = ""
    current_lines: list[str] = []

    def flush_section() -> None:
        body = "\n".join(current_lines)
        for chunk in _chunk_section_text(body):
            passages.append(
                DocumentPassage(
                    source_file=source_file,
                    section_heading=current_heading,
                    text=chunk,
                )
            )

    for line in raw_text.splitlines():
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_section()
            current_heading = heading_match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    flush_section()
    return passages


def _load_all_passages(data_dir: str) -> list[DocumentPassage]:
    """Load all document passages from ``data_dir``."""
    base = Path(data_dir)
    passages: list[DocumentPassage] = []
    for file_path in _iter_document_files(data_dir):
        passages.extend(_extract_passages(file_path, base))
    return passages


def _strip_hebrew_prefix(token: str) -> str | None:
    """Return token without a single leading Hebrew proclitic prefix if base is >= 3 chars."""
    if len(token) >= 4 and token[0] in _HEBREW_PREFIXES and _HEBREW_CHAR_RE.search(token):
        return token[1:]
    return None


def _token_hits(query_token: str, doc_tokens: list[str]) -> int:
    """Count exact matches, Hebrew prefix variants, or close inflection matches."""
    hits = 0
    allow_stem = len(query_token) >= 4
    q_base = _strip_hebrew_prefix(query_token)

    for doc_token in doc_tokens:
        if doc_token == query_token:
            hits += 1
            continue

        d_base = _strip_hebrew_prefix(doc_token)
        if (
            (d_base is not None and d_base == query_token and len(query_token) >= 3)
            or (q_base is not None and q_base == doc_token and len(doc_token) >= 3)
            or (q_base is not None and d_base is not None and q_base == d_base and len(q_base) >= 4)
        ):
            hits += 1
            continue

        if allow_stem and len(doc_token) >= 4 and abs(len(doc_token) - len(query_token)) <= 2:
            if doc_token.startswith(query_token) or query_token.startswith(doc_token):
                hits += 1
    return hits


def _rank_passages(
    passages: list[DocumentPassage],
    query: str,
    filter_stop_words: bool,
    limit: int,
) -> list[DocumentPassage]:
    """Score and return top matching passages deterministically."""
    if limit <= 0 or not query or not query.strip():
        return []

    query_norm = " ".join(_normalize_hebrew(query).strip().lower().split())
    raw_tokens = _unique_tokens(_tokenize(query))
    if filter_stop_words:
        meaningful = [t for t in raw_tokens if t not in _STOP_WORDS]
        query_tokens = meaningful if meaningful else raw_tokens
    else:
        query_tokens = raw_tokens

    if not query_tokens and not query_norm:
        return []

    scored: list[tuple[tuple[int, int, int, int], DocumentPassage]] = []
    for passage in passages:
        combined = f"{passage.source_file} {passage.section_heading}\n{passage.text}"
        combined_norm = " ".join(_normalize_hebrew(combined).lower().split())
        exact_phrase = 1 if len(query_norm) >= 2 and query_norm in combined_norm else 0

        heading_tokens = _tokenize(f"{passage.source_file} {passage.section_heading}")
        body_tokens = _tokenize(passage.text)
        all_tokens = heading_tokens + body_tokens

        unique_matches = 0
        heading_matches = 0
        total_hits = 0
        for token in query_tokens:
            hits = _token_hits(token, all_tokens)
            if hits > 0:
                unique_matches += 1
                total_hits += hits
                if _token_hits(token, heading_tokens) > 0:
                    heading_matches += 1

        if exact_phrase == 0 and unique_matches == 0:
            continue

        score = (exact_phrase, unique_matches, heading_matches, total_hits)
        scored.append((score, passage))

    scored.sort(
        key=lambda item: (
            -item[0][0],
            -item[0][1],
            -item[0][2],
            -item[0][3],
            item[1].source_file,
            item[1].section_heading,
        )
    )
    return [passage for _, passage in scored[:limit]]


def search_keywords(
    query: str,
    data_dir: str = "data",
    max_results: int = 10,
) -> list[DocumentPassage]:
    """Run deterministic keyword search over official documents in ``data/``.

    Intended for the Right Pane direct search UI with no AI involvement.
    """
    passages = _load_all_passages(data_dir)
    return _rank_passages(passages, query, filter_stop_words=False, limit=max_results)


def retrieve_clauses(
    query: str,
    data_dir: str = "data",
    top_k: int = 5,
) -> list[DocumentPassage]:
    """Retrieve ranked official policy clauses from ``data/`` for RAG grounding.

    Supports specialist consultations, advanced diagnostic tests (MRI/CT),
    and scope or evidence verification without hardcoding policy figures.
    """
    passages = _load_all_passages(data_dir)
    return _rank_passages(passages, query, filter_stop_words=True, limit=top_k)
