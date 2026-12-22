"""Deterministic prompt packing utilities.

The router can serve different chat models, so using one model's tokenizer would
make the limit brittle.  These helpers use conservative character budgets and
always add an explicit truncation marker instead of silently dropping context.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable


TRUNCATION_MARKER = "\n[...truncated to fit the prompt budget...]"


def clip_text(text: str, limit: int, *, keep: str = "head") -> str:
    """Fit text within ``limit`` chars, preferring a natural boundary.

    ``keep='middle'`` retains both the opening facts and the conclusion, which
    is useful for long assistant messages in conversational history.
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    if limit <= len(TRUNCATION_MARKER):
        return text[:limit]

    available = limit - len(TRUNCATION_MARKER)
    if keep == "tail":
        return TRUNCATION_MARKER + _tail_at_boundary(text, available)
    if keep == "middle":
        head_size = max(1, int(available * 0.65))
        tail_size = max(1, available - head_size)
        return _head_at_boundary(text, head_size) + TRUNCATION_MARKER + _tail_at_boundary(text, tail_size)
    return _head_at_boundary(text, available) + TRUNCATION_MARKER


def _head_at_boundary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    search_from = max(0, int(limit * 0.65))
    candidates = (text.rfind("\n", search_from, limit + 1), text.rfind(". ", search_from, limit + 1),
                  text.rfind("; ", search_from, limit + 1), text.rfind(" ", search_from, limit + 1))
    cut = max(candidates)
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip()


def _tail_at_boundary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    start = len(text) - limit
    candidates = (text.find("\n", start, min(len(text), start + int(limit * 0.35))),
                  text.find(". ", start, min(len(text), start + int(limit * 0.35))),
                  text.find(" ", start, min(len(text), start + int(limit * 0.35))))
    cuts = [c for c in candidates if c >= 0]
    cut = min(cuts) + 1 if cuts else start
    return text[cut:].lstrip()


def pack_history(history: Iterable[dict[str, Any]], *, max_messages: int,
                 char_budget: int, per_message_limit: int) -> list[dict[str, str]]:
    """Keep the newest complete messages that fit, then restore chronological order."""
    packed_reversed: list[dict[str, str]] = []
    used = 0
    for message in reversed(list(history)[-max_messages:]):
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = (message.get("content") or "").strip()
        if not content:
            continue
        remaining = char_budget - used
        if remaining <= 0:
            break
        content = clip_text(content, min(per_message_limit, remaining), keep="middle")
        if not content:
            continue
        packed_reversed.append({"role": role, "content": content})
        used += len(content)
    return list(reversed(packed_reversed))


def format_documents(docs: Iterable[Any], *, total_char_budget: int,
                     per_document_limit: int, formatter: Callable[[Any], str]) -> str:
    """Pack ranked documents in order until the prompt budget is spent."""
    parts: list[str] = []
    used = 0
    for doc in docs:
        separator_size = 2 if parts else 0
        remaining = total_char_budget - used - separator_size
        if remaining <= 0:
            break
        part = formatter(doc).strip()
        if not part:
            continue
        part = clip_text(part, min(per_document_limit, remaining))
        parts.append(part)
        used += separator_size + len(part)
    return "\n\n".join(parts)
