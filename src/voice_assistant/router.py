"""Unified OpenAI-compatible LLM router with shared conversation history."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from voice_assistant.commands import CommandKind, parse_command
from voice_assistant.config import AppConfig, ModelConfig, ProviderConfig
from voice_assistant.streaming import SentenceBuffer, ThinkTagStripper

logger = logging.getLogger(__name__)


@dataclass
class RouteInfo:
    command: CommandKind
    model_id: str
    model_label: str
    active_model_id: str
    switched: bool = False
    one_shot: bool = False


@dataclass
class RouterEvent:
    type: str  # "route" | "delta" | "sentence" | "done"
    route: RouteInfo | None = None
    text: str = ""
    full_text: str = ""


@dataclass
class ConversationHistory:
    max_messages: int = 20
    messages: list[dict[str, str]] = field(default_factory=list)

    def append_turn(self, user_text: str, assistant_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": assistant_text})
        if self.max_messages > 0 and len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages :]

    def build_messages(self, system_prompt: str, user_text: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(self.messages)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def clear(self) -> None:
        self.messages.clear()


ClientFactory = Callable[[ProviderConfig, str], Any]


def _default_client_factory(provider_cfg: ProviderConfig, api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=provider_cfg.base_url,
        api_key=api_key,
    )


class ModelRouter:
    """Routes user utterances across local (Ollama) and frontier (OpenAI/Gemini) models."""

    def __init__(
        self,
        config: AppConfig,
        client_factory: ClientFactory | None = None,
        reload_loader: Callable[[], AppConfig] | None = None,
    ) -> None:
        self.config = config
        self.active_model_id: str = config.conversation.default_model
        self.history = ConversationHistory(
            max_messages=config.conversation.max_history_messages
        )
        self._client_factory = client_factory or _default_client_factory
        self._reload_loader = reload_loader
        self._clients: dict[str, Any] = {}

    def reload_config(self, new_config: AppConfig) -> list[str]:
        """Hot-reload providers, models, aliases, and conversation settings without restart."""
        self.config = new_config
        self._clients.clear()
        self.history.max_messages = new_config.conversation.max_history_messages
        if self.active_model_id not in new_config.models:
            self.active_model_id = new_config.conversation.default_model
        return list(new_config.models.keys())

    @property
    def active_model(self) -> ModelConfig:
        return self.config.models[self.active_model_id]

    def set_active_model(self, model_id: str) -> ModelConfig:
        if model_id not in self.config.models:
            raise KeyError(f"Unknown model id: {model_id}")
        self.active_model_id = model_id
        return self.config.models[model_id]

    def reset_history(self) -> None:
        self.history.clear()

    def list_models_info(self) -> list[dict[str, Any]]:
        result = []
        for model_id, cfg in self.config.models.items():
            provider_cfg = self.config.providers[cfg.provider]
            result.append(
                {
                    "id": model_id,
                    "label": cfg.label,
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "aliases": cfg.aliases,
                    "active": model_id == self.active_model_id,
                    "configured": bool(provider_cfg.resolve_api_key()),
                }
            )
        return result

    def _get_client(self, provider_name: str) -> tuple[Any | None, str | None]:
        provider_cfg = self.config.providers[provider_name]
        api_key = provider_cfg.resolve_api_key()
        if not api_key:
            env_hint = provider_cfg.api_key_env or "an API key"
            msg = f"{provider_name} isn't configured yet. Add {env_hint} to your dot env file."
            return None, msg

        if provider_name not in self._clients:
            self._clients[provider_name] = self._client_factory(provider_cfg, api_key)
        return self._clients[provider_name], None

    async def stream_response(self, raw_text: str) -> AsyncIterator[RouterEvent]:
        """Process a user utterance, yielding routing info, text deltas, and TTS sentences."""
        cmd = parse_command(raw_text, self.config.models)

        # 1. Instant local utility commands (no LLM round-trip)
        if cmd.kind == "status":
            msg = f"I'm currently using {self.active_model.label}."
            route = RouteInfo(
                command="status",
                model_id=self.active_model_id,
                model_label=self.active_model.label,
                active_model_id=self.active_model_id,
            )
            yield RouterEvent(type="route", route=route)
            yield RouterEvent(type="delta", text=msg)
            yield RouterEvent(type="sentence", text=msg)
            yield RouterEvent(type="done", route=route, full_text=msg)
            return

        if cmd.kind == "list_models":
            names = ", ".join(cfg.label for cfg in self.config.models.values())
            msg = f"Available models are {names}. Active model is {self.active_model.label}."
            route = RouteInfo(
                command="list_models",
                model_id=self.active_model_id,
                model_label=self.active_model.label,
                active_model_id=self.active_model_id,
            )
            yield RouterEvent(type="route", route=route)
            yield RouterEvent(type="delta", text=msg)
            yield RouterEvent(type="sentence", text=msg)
            yield RouterEvent(type="done", route=route, full_text=msg)
            return

        if cmd.kind == "reset":
            self.reset_history()
            msg = "Conversation history cleared."
            route = RouteInfo(
                command="reset",
                model_id=self.active_model_id,
                model_label=self.active_model.label,
                active_model_id=self.active_model_id,
            )
            yield RouterEvent(type="route", route=route)
            yield RouterEvent(type="delta", text=msg)
            yield RouterEvent(type="sentence", text=msg)
            yield RouterEvent(type="done", route=route, full_text=msg)
            return

        if cmd.kind == "stop":
            msg = "Okay."
            route = RouteInfo(
                command="stop",
                model_id=self.active_model_id,
                model_label=self.active_model.label,
                active_model_id=self.active_model_id,
            )
            yield RouterEvent(type="route", route=route)
            yield RouterEvent(type="delta", text=msg)
            yield RouterEvent(type="sentence", text=msg)
            yield RouterEvent(type="done", route=route, full_text=msg)
            return

        if cmd.kind == "reload":
            if self._reload_loader is None:
                msg = "Live config reload is not configured on this server."
            else:
                try:
                    new_cfg = self._reload_loader()
                    model_ids = self.reload_config(new_cfg)
                    msg = (
                        f"Configuration reloaded with {len(model_ids)} models. "
                        f"Active model is {self.active_model.label}."
                    )
                except Exception as exc:
                    logger.warning("Config reload failed: %s", exc)
                    msg = f"Failed to reload configuration: {exc}"
            route = RouteInfo(
                command="reload",
                model_id=self.active_model_id,
                model_label=self.active_model.label,
                active_model_id=self.active_model_id,
            )
            yield RouterEvent(type="route", route=route)
            yield RouterEvent(type="delta", text=msg)
            yield RouterEvent(type="sentence", text=msg)
            yield RouterEvent(type="done", route=route, full_text=msg)
            return

        # 2. Persistent model switch
        switched = False
        one_shot = False
        target_model_id = self.active_model_id
        prompt_text = cmd.text

        if cmd.kind == "switch" and cmd.target_model_id:
            self.set_active_model(cmd.target_model_id)
            target_model_id = cmd.target_model_id
            switched = True
            target_cfg = self.config.models[target_model_id]

            if not prompt_text:
                msg = f"Switched to {target_cfg.label}."
                route = RouteInfo(
                    command="switch",
                    model_id=target_model_id,
                    model_label=target_cfg.label,
                    active_model_id=self.active_model_id,
                    switched=True,
                )
                yield RouterEvent(type="route", route=route)
                yield RouterEvent(type="delta", text=msg)
                yield RouterEvent(type="sentence", text=msg)
                yield RouterEvent(type="done", route=route, full_text=msg)
                return

        elif cmd.kind == "one_shot" and cmd.target_model_id:
            target_model_id = cmd.target_model_id
            one_shot = True

        if not prompt_text:
            route = RouteInfo(
                command="prompt",
                model_id=self.active_model_id,
                model_label=self.active_model.label,
                active_model_id=self.active_model_id,
            )
            yield RouterEvent(type="route", route=route)
            yield RouterEvent(type="done", route=route, full_text="")
            return

        # 3. LLM streaming turn
        target_cfg = self.config.models[target_model_id]
        route = RouteInfo(
            command=cmd.kind,
            model_id=target_model_id,
            model_label=target_cfg.label,
            active_model_id=self.active_model_id,
            switched=switched,
            one_shot=one_shot,
        )
        yield RouterEvent(type="route", route=route)

        client, config_error = self._get_client(target_cfg.provider)
        if config_error or client is None:
            err_msg = config_error or f"Provider {target_cfg.provider} is unavailable."
            yield RouterEvent(type="delta", text=err_msg)
            yield RouterEvent(type="sentence", text=err_msg)
            yield RouterEvent(type="done", route=route, full_text=err_msg)
            return

        messages = self.history.build_messages(
            self.config.conversation.system_prompt,
            prompt_text,
        )
        kwargs: dict[str, Any] = {
            "model": target_cfg.model,
            "messages": messages,
            "stream": True,
            "temperature": target_cfg.temperature,
        }
        if target_cfg.max_tokens is not None:
            kwargs["max_tokens"] = target_cfg.max_tokens
        if target_cfg.extra_body:
            kwargs["extra_body"] = target_cfg.extra_body

        think_stripper = ThinkTagStripper()
        sentence_buf = SentenceBuffer()
        collected: list[str] = []

        if switched:
            ack = f"Switched to {target_cfg.label}."
            yield RouterEvent(type="sentence", text=ack)

        try:
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if not piece:
                    continue
                visible = think_stripper.push(piece)
                if not visible:
                    continue
                collected.append(visible)
                yield RouterEvent(type="delta", text=visible)
                for sentence in sentence_buf.push(visible):
                    yield RouterEvent(type="sentence", text=sentence)

            tail = think_stripper.flush()
            if tail:
                collected.append(tail)
                yield RouterEvent(type="delta", text=tail)
                for sentence in sentence_buf.push(tail):
                    yield RouterEvent(type="sentence", text=sentence)

            for sentence in sentence_buf.flush():
                yield RouterEvent(type="sentence", text=sentence)

        except APIConnectionError as exc:
            logger.warning(
                "Connection error to %s (%s): %s",
                target_cfg.label,
                target_cfg.provider,
                exc,
            )
            hint = (
                "Make sure Ollama is running."
                if target_cfg.provider == "ollama"
                else "Check your internet connection."
            )
            err_msg = f"I couldn't reach {target_cfg.label}. {hint}"
            yield RouterEvent(type="delta", text=err_msg)
            yield RouterEvent(type="sentence", text=err_msg)
            yield RouterEvent(type="done", route=route, full_text=err_msg)
            return

        except APIStatusError as exc:
            logger.warning("API error from %s (%s): %s", target_cfg.label, exc.status_code, exc)
            err_msg = f"{target_cfg.label} returned an error: status {exc.status_code}."
            yield RouterEvent(type="delta", text=err_msg)
            yield RouterEvent(type="sentence", text=err_msg)
            yield RouterEvent(type="done", route=route, full_text=err_msg)
            return

        except Exception as exc:
            logger.exception("Unexpected error calling %s", target_cfg.label)
            err_msg = f"Something went wrong talking to {target_cfg.label}: {exc}"
            yield RouterEvent(type="delta", text=err_msg)
            yield RouterEvent(type="sentence", text=err_msg)
            yield RouterEvent(type="done", route=route, full_text=err_msg)
            return

        full_text = "".join(collected).strip()
        if full_text:
            self.history.append_turn(prompt_text, full_text)

        yield RouterEvent(type="done", route=route, full_text=full_text)

    async def complete_text(self, raw_text: str) -> tuple[RouteInfo, str]:
        """Non-streaming convenience wrapper for REST /chat and tests."""
        route: RouteInfo | None = None
        full_text = ""
        async for event in self.stream_response(raw_text):
            if event.type == "route" and event.route is not None:
                route = event.route
            elif event.type == "done":
                full_text = event.full_text
                if event.route is not None:
                    route = event.route
        assert route is not None
        return route, full_text
