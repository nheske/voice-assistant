"""Text cleaning and low-latency sentence buffering for streaming TTS."""

from __future__ import annotations

import re

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"[*_~]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "u.s.",
    "u.k.",
    "a.m.",
    "p.m.",
    "no.",
    "fig.",
}


def clean_for_speech(text: str) -> str:
    """Strip markdown syntax so TTS reads natural spoken prose."""
    text = _CODE_BLOCK_RE.sub(" ", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_EMPHASIS_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


class ThinkTagStripper:
    """Streaming filter that suppresses `<think>...</think>` blocks from LLM output."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._pending += chunk
        out: list[str] = []

        while self._pending:
            if self._in_think:
                end_idx = self._pending.find(self._CLOSE)
                if end_idx != -1:
                    self._pending = self._pending[end_idx + len(self._CLOSE) :].lstrip("\r\n")
                    self._in_think = False
                    continue
                # Keep tail in case closing tag is split across chunks
                keep = len(self._CLOSE) - 1
                if len(self._pending) > keep:
                    self._pending = self._pending[-keep:]
                break

            start_idx = self._pending.find(self._OPEN)
            if start_idx != -1:
                if start_idx > 0:
                    out.append(self._pending[:start_idx])
                self._pending = self._pending[start_idx + len(self._OPEN) :]
                self._in_think = True
                continue

            # Emit everything except a possible partial `<think>` prefix at the end
            keep = len(self._OPEN) - 1
            if len(self._pending) > keep:
                out.append(self._pending[:-keep])
                self._pending = self._pending[-keep:]
            break

        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._pending = ""
            return ""
        rest = self._pending
        self._pending = ""
        return rest


class SentenceBuffer:
    """Incrementally buffers streamed LLM text and yields speakable sentences."""

    def __init__(self, min_chars: int = 16) -> None:
        self.min_chars = min_chars
        self._buf = ""

    def push(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self._buf += chunk
        return self._extract_ready(force=False)

    def flush(self) -> list[str]:
        return self._extract_ready(force=True)

    def _extract_ready(self, *, force: bool) -> list[str]:
        sentences: list[str] = []

        while self._buf:
            split_idx = self._find_split_index(self._buf)
            if split_idx is None:
                break

            candidate = self._buf[:split_idx].strip()
            self._buf = self._buf[split_idx:].lstrip()

            cleaned = clean_for_speech(candidate)
            if cleaned:
                sentences.append(cleaned)

        if force and self._buf.strip():
            cleaned = clean_for_speech(self._buf)
            self._buf = ""
            if cleaned:
                sentences.append(cleaned)

        return sentences

    def _find_split_index(self, text: str) -> int | None:
        n = len(text)
        for i, ch in enumerate(text):
            # Newline boundary
            if ch == "\n":
                if i >= self.min_chars:
                    return i + 1
                continue

            if ch not in ".!?":
                continue

            # Require whitespace (or closing quote + whitespace) after punctuation
            # so decimals (3.14) and streaming partial tokens don't split early.
            end_pos = i + 1
            while end_pos < n and text[end_pos] in "\"')]}":
                end_pos += 1

            if end_pos >= n or not text[end_pos].isspace():
                continue

            if end_pos < self.min_chars:
                continue

            if ch == ".":
                # Avoid splitting on ellipsis ("...")
                if i + 1 < n and text[i + 1] == ".":
                    continue
                if i > 0 and text[i - 1] == ".":
                    continue

                # Avoid splitting on decimals or numbered list prefixes ("1. ")
                token_start = i
                while token_start > 0 and not text[token_start - 1].isspace():
                    token_start -= 1
                token = text[token_start : i + 1].strip("\"'([{").lower()
                if token in _ABBREVIATIONS:
                    continue
                if token[:-1].isdigit():
                    continue

            return end_pos

        return None
