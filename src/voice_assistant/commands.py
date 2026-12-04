"""Voice command parser for persistent switching, one-shot queries, and utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from voice_assistant.config import ModelConfig

CommandKind = Literal[
    "prompt", "switch", "one_shot", "status", "list_models", "reset", "reload", "stop"
]


@dataclass(frozen=True)
class ParsedCommand:
    kind: CommandKind
    text: str = ""
    target_model_id: str | None = None


_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:hey|ok|okay|yo|please|assistant|computer)\s*[,.]?\s*)+",
    re.IGNORECASE,
)

_STATUS_PATTERNS = [
    re.compile(
        r"^(?:which|what)\s+model(?:\s+are\s+you\s+using|\s+is\s+active|\s+is\s+this)?\??$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:current|active)\s+model\??$", re.IGNORECASE),
    re.compile(r"^who\s+am\s+i\s+talking\s+to\??$", re.IGNORECASE),
]

_LIST_MODELS_PATTERNS = [
    re.compile(r"^(?:list|show)\s+(?:all\s+|available\s+)?models\??$", re.IGNORECASE),
    re.compile(r"^what\s+models\s+(?:do\s+you\s+have|are\s+available)\??$", re.IGNORECASE),
    re.compile(r"^available\s+models\??$", re.IGNORECASE),
]

_RESET_PATTERNS = [
    re.compile(
        r"^(?:clear|reset)\s+(?:the\s+)?(?:conversation|history|chat|context|memory)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:new|fresh)\s+(?:conversation|chat)$", re.IGNORECASE),
    re.compile(
        r"^(?:start\s+over|forget\s+(?:everything|that|our\s+conversation))$",
        re.IGNORECASE,
    ),
]

_RELOAD_PATTERNS = [
    re.compile(r"^reload\s+(?:the\s+)?(?:config|configuration|models|settings)$", re.IGNORECASE),
]

_STOP_PATTERNS = [
    re.compile(
        r"^(?:stop(?:\s+talking|\s+speaking)?|cancel|never\s*mind|be\s+quiet|quiet|hush)$",
        re.IGNORECASE,
    ),
]


# Common Whisper STT homophones mapped to canonical model words during alias matching
_STT_HOMOPHONES: dict[str, list[str]] = {
    "qwen": ["quinn", "quin", "gwen", "kwen", "quen", "queen", "qwin"],
    "gemini": ["geminy", "jemini"],
    "chatgpt": ["chat gpt"],
}


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _word_regex(word: str) -> str:
    variants = _STT_HOMOPHONES.get(word)
    if not variants:
        return re.escape(word)
    alts = [re.escape(word), *(re.escape(v) for v in variants)]
    return "(?:" + "|".join(alts) + ")"


def _build_alias_table(models: dict[str, ModelConfig]) -> list[tuple[str, str]]:
    """Return (normalized_alias, model_id) sorted longest-first for greedy matching."""
    pairs: dict[str, str] = {}
    for model_id, cfg in models.items():
        candidates = [model_id, model_id.replace("-", " "), cfg.label, *cfg.aliases]
        for alias in candidates:
            norm = _normalize_phrase(alias)
            if norm and norm not in pairs:
                pairs[norm] = model_id
    return sorted(pairs.items(), key=lambda item: len(item[0]), reverse=True)


def _match_alias_prefix(
    text: str,
    alias_table: list[tuple[str, str]],
) -> tuple[str, str] | None:
    """If `text` starts with a known model alias, return (model_id, remainder)."""
    stripped = text.lstrip()
    for alias, model_id in alias_table:
        # Build regex matching the normalized alias words (plus STT homophones)
        words = [_word_regex(w) for w in alias.split()]
        pattern = re.compile(
            r"^" + r"[\s\-]+".join(words) + r"(?=$|[\s,.:;!?])",
            re.IGNORECASE,
        )
        match = pattern.match(stripped)
        if match:
            return model_id, stripped[match.end() :]
    return None


def _extract_followup_prompt(remainder: str) -> str:
    """Extract optional follow-up prompt after a switch command, e.g. 'and tell me...'."""
    rem = remainder.strip()
    # Optional trailing filler words for switch commands ("model", "mode", "please", "now")
    rem = re.sub(
        r"^(?:model|mode|from\s+now\s+on|please|now)\b[\s,.:;!?]*",
        "",
        rem,
        flags=re.IGNORECASE,
    ).strip()
    if not rem:
        return ""
    # Strip conjunction or punctuation introducing the actual question
    rem = re.sub(r"^(?:[,.:;!?]+\s*)?(?:and\s+)?", "", rem, flags=re.IGNORECASE).strip()
    # Ignore pure punctuation leftovers
    if not re.search(r"[a-zA-Z0-9]", rem):
        return ""
    return rem


def parse_command(raw_text: str, models: dict[str, ModelConfig]) -> ParsedCommand:
    """Parse spoken or typed user input into a structured command."""
    original = raw_text.strip()
    if not original:
        return ParsedCommand(kind="prompt", text="")

    cleaned = _LEADING_FILLER_RE.sub("", original).strip()
    bare_for_util = re.sub(r"[.!?\s]+$", "", cleaned).strip()

    for pattern in _STATUS_PATTERNS:
        if pattern.match(bare_for_util):
            return ParsedCommand(kind="status")

    for pattern in _LIST_MODELS_PATTERNS:
        if pattern.match(bare_for_util):
            return ParsedCommand(kind="list_models")

    for pattern in _RESET_PATTERNS:
        if pattern.match(bare_for_util):
            return ParsedCommand(kind="reset")

    for pattern in _RELOAD_PATTERNS:
        if pattern.match(bare_for_util):
            return ParsedCommand(kind="reload")

    for pattern in _STOP_PATTERNS:
        if pattern.match(bare_for_util):
            return ParsedCommand(kind="stop")

    alias_table = _build_alias_table(models)

    # 1. Explicit persistent switch commands:
    #    "switch to Gemini", "change model to ChatGPT and ...", "Switz-2-Gemini"
    switch_prefix = re.match(
        r"^(?:(?:can|could)\s+you\s+)?(?:switch|switz|swish|change|set)"
        r"(?:[\s\-]+(?:the[\s\-]+)?model)?[\s\-]+(?:to|2|two)[\s\-]+",
        cleaned,
        re.IGNORECASE,
    )
    if switch_prefix:
        after = cleaned[switch_prefix.end() :]
        matched = _match_alias_prefix(after, alias_table)
        if matched:
            model_id, remainder = matched
            followup = _extract_followup_prompt(remainder)
            return ParsedCommand(kind="switch", target_model_id=model_id, text=followup)

    # 2. Short persistent switch: "use Gemini", "use local model", "use ChatGPT and ..."
    use_prefix = re.match(r"^(?:(?:can|could)\s+you\s+)?use\s+", cleaned, re.IGNORECASE)
    if use_prefix:
        after = cleaned[use_prefix.end() :]
        matched = _match_alias_prefix(after, alias_table)
        if matched:
            model_id, remainder = matched
            rem_strip = remainder.strip()
            # Only treat "use <alias>" as a switch if it ends the phrase, specifies model/mode,
            # or explicitly chains with punctuation / "and"
            if (
                not rem_strip
                or re.match(
                    r"^(?:model|mode|now|please|from\s+now\s+on|[,.!?;:]|\band\b)",
                    rem_strip,
                    re.IGNORECASE,
                )
            ):
                followup = _extract_followup_prompt(remainder)
                return ParsedCommand(kind="switch", target_model_id=model_id, text=followup)

    # 3. One-shot commands: "ask ChatGPT ...", "have Gemini ...", "let local Qwen ..."
    oneshot_prefix = re.match(
        r"^(?:(?:can|could)\s+you\s+)?(?:ask|have|let)\s+",
        cleaned,
        re.IGNORECASE,
    )
    if oneshot_prefix:
        after = cleaned[oneshot_prefix.end() :]
        matched = _match_alias_prefix(after, alias_table)
        if matched:
            model_id, remainder = matched
            prompt = remainder.lstrip(" ,.:;!?")
            # Strip optional leading "to " ("ask Gemini to explain ..." -> "explain ...")
            prompt = re.sub(r"^to\s+", "", prompt, flags=re.IGNORECASE).strip()
            if prompt:
                return ParsedCommand(kind="one_shot", target_model_id=model_id, text=prompt)

    return ParsedCommand(kind="prompt", text=original)
