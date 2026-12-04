"""Command-line interface for running the voice server or satellite client."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

import uvicorn

from voice_assistant.client import run_client
from voice_assistant.config import load_config
from voice_assistant.server import create_app


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-assistant",
        description="Local + Frontier Wi-Fi Voice Assistant",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # Server subcommand
    srv = sub.add_parser("server", help="Start the PC voice assistant brain server")
    srv.add_argument("--config", default=None, help="Path to config.yaml")
    srv.add_argument("--host", default=None, help="Bind host override")
    srv.add_argument("--port", type=int, default=None, help="Bind port override")
    srv.add_argument(
        "--preload",
        action="store_true",
        help="Preload STT and TTS models on startup instead of lazily on first turn",
    )

    # Client subcommand
    cli = sub.add_parser("client", help="Run the PC or Raspberry Pi satellite client")
    cli.add_argument(
        "--server",
        default="ws://127.0.0.1:8000",
        help="WebSocket base URL of the brain server (default: ws://127.0.0.1:8000)",
    )
    cli.add_argument(
        "--id",
        dest="satellite_id",
        default="pc-mic",
        help="Satellite identifier (default: pc-mic)",
    )
    cli.add_argument(
        "--mode",
        choices=["text", "ptt", "vad"],
        default="ptt",
        help="Input mode: text (keyboard), ptt (push-to-talk), vad (hands-free voice detection)",
    )
    cli.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable speaker audio playback (text output only)",
    )
    cli.add_argument(
        "--vad-threshold",
        type=float,
        default=0.018,
        help="RMS energy threshold for VAD mode (default: 0.018)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "server":
        cfg_path = args.config or "config/config.yaml"
        cfg = load_config(cfg_path)
        host = args.host or cfg.server.host
        port = args.port or cfg.server.port
        app = create_app(cfg, config_path=cfg_path, preload=args.preload, enable_wyoming=True)
        uvicorn.run(app, host=host, port=port, log_level=args.log_level.lower())
        return 0

    if args.command == "client":
        try:
            asyncio.run(
                run_client(
                    server_url=args.server,
                    satellite_id=args.satellite_id,
                    mode=args.mode,
                    play_audio=not args.no_audio,
                    vad_threshold=args.vad_threshold,
                )
            )
        except KeyboardInterrupt:
            print("\nDisconnected.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
