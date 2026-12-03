"""Tests for markdown cleaning and incremental sentence buffering."""

from voice_assistant.streaming import SentenceBuffer, ThinkTagStripper, clean_for_speech


def test_think_tag_stripper_handles_split_chunks():
    stripper = ThinkTagStripper()
    chunks = ["<thi", "nk>internal reasoning...", "</th", "ink>\nHello there!"]
    out = "".join(stripper.push(c) for c in chunks) + stripper.flush()
    assert out == "Hello there!"


def test_clean_for_speech_strips_markdown():
    raw = "## Summary\n- Use **Kokoro** with `uv run` — see [docs](https://example.com)."
    assert clean_for_speech(raw) == "Summary Use Kokoro with uv run — see docs."


def test_sentence_buffer_streams_incrementally():
    buf = SentenceBuffer(min_chars=12)
    chunks = [
        "Dr. Smith went ",
        "to Washington on ",
        "pi day (3.14). ",
        "He loved it! ",
        "Wait... what happened next?",
    ]
    out: list[str] = []
    for ch in chunks:
        out.extend(buf.push(ch))
    out.extend(buf.flush())

    assert out == [
        "Dr. Smith went to Washington on pi day (3.14).",
        "He loved it!",
        "Wait... what happened next?",
    ]
