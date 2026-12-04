"""Tests for voice command parsing."""

from voice_assistant.commands import parse_command
from voice_assistant.config import ModelConfig


def _sample_models() -> dict[str, ModelConfig]:
    return {
        "qwen-fast": ModelConfig(
            label="Local Qwen Fast",
            provider="ollama",
            model="qwen2.5:7b",
            aliases=["local", "qwen", "qwen fast"],
        ),
        "qwen-smart": ModelConfig(
            label="Local Qwen Smart",
            provider="ollama",
            model="qwen2.5:14b",
            aliases=["qwen smart", "big qwen", "qwen 32b"],
        ),
        "chatgpt": ModelConfig(
            label="ChatGPT",
            provider="openai",
            model="gpt-4o-mini",
            aliases=["chatgpt", "chat gpt", "gpt", "openai"],
        ),
        "gemini": ModelConfig(
            label="Gemini",
            provider="gemini",
            model="gemini-2.5-flash",
            aliases=["gemini", "google"],
        ),
    }


def test_persistent_switch_simple():
    models = _sample_models()
    cmd = parse_command("Switch to Gemini.", models)
    assert cmd.kind == "switch"
    assert cmd.target_model_id == "gemini"
    assert cmd.text == ""


def test_persistent_switch_prefers_longest_alias():
    models = _sample_models()
    cmd = parse_command("Hey, switch to Qwen smart please.", models)
    assert cmd.kind == "switch"
    assert cmd.target_model_id == "qwen-smart"
    assert cmd.text == ""


def test_stt_homophones_for_qwen():
    models = _sample_models()
    for spoken in [
        "Switch to Quinn Smart.",
        "Switch to Quin smart",
        "Use Gwen Smart",
        "Change model to big Quinn",
    ]:
        cmd = parse_command(spoken, models)
        assert cmd.kind == "switch", spoken
        assert cmd.target_model_id == "qwen-smart", spoken

    one_shot = parse_command("Ask Quinn Smart what is the speed of light?", models)
    assert one_shot.kind == "one_shot"
    assert one_shot.target_model_id == "qwen-smart"
    assert one_shot.text == "what is the speed of light?"

    garbled = parse_command("Switz-2-Gemini", models)
    assert garbled.kind == "switch"
    assert garbled.target_model_id == "gemini"
    assert garbled.text == ""


def test_persistent_switch_with_followup_prompt():
    models = _sample_models()
    cmd = parse_command("Switch to Chat GPT and explain how induction stoves work.", models)
    assert cmd.kind == "switch"
    assert cmd.target_model_id == "chatgpt"
    assert cmd.text == "explain how induction stoves work."


def test_use_switch_and_non_switch_sentence():
    models = _sample_models()

    cmd = parse_command("Use local model", models)
    assert cmd.kind == "switch"
    assert cmd.target_model_id == "qwen-fast"
    assert cmd.text == ""

    normal = parse_command("Use a wooden spoon to stir the soup.", models)
    assert normal.kind == "prompt"
    assert normal.text == "Use a wooden spoon to stir the soup."


def test_one_shot_query():
    models = _sample_models()

    cmd1 = parse_command("Ask ChatGPT what is the tallest mountain in Peru?", models)
    assert cmd1.kind == "one_shot"
    assert cmd1.target_model_id == "chatgpt"
    assert cmd1.text == "what is the tallest mountain in Peru?"

    cmd2 = parse_command("Hey, ask Gemini to write a haiku about snow.", models)
    assert cmd2.kind == "one_shot"
    assert cmd2.target_model_id == "gemini"
    assert cmd2.text == "write a haiku about snow."


def test_utility_commands():
    models = _sample_models()

    assert parse_command("Which model are you using?", models).kind == "status"
    assert parse_command("List available models", models).kind == "list_models"
    assert parse_command("Clear history.", models).kind == "reset"
    assert parse_command("Start over", models).kind == "reset"
    assert parse_command("Reload config", models).kind == "reload"
    assert parse_command("Hey, reload models.", models).kind == "reload"
    assert parse_command("Stop.", models).kind == "stop"
    assert parse_command("Never mind", models).kind == "stop"
    assert parse_command("Cancel", models).kind == "stop"
