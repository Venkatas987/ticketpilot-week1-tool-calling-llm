"""Configuration loader for TicketPilot Week 1.

Reads GEMINI_API_KEY and GEMINI_MODEL from an optional local .env file
or existing system environment variables without ever printing secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "gemini-3.5-flash-lite"
PROJECT_ENV_PATH = Path(__file__).resolve().parent / ".env"
PLACEHOLDER_KEYS = {
    "paste_your_gemini_api_key_here",
    "your_gemini_api_key_here",
}


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime settings for the Gemini client."""

    api_key: str
    model: str


def load_config(api_key_override: str | None = None) -> AppConfig:
    """Load and validate application configuration.

    Args:
        api_key_override: Optional key used for testing error handling without
            modifying environment variables.

    Returns:
        An immutable AppConfig containing the API key and model name.

    Raises:
        ValueError: If GEMINI_API_KEY is missing or still a placeholder.
    """
    # override=False ensures an existing system GEMINI_API_KEY is never overwritten.
    load_dotenv(dotenv_path=PROJECT_ENV_PATH, override=False)

    api_key = api_key_override if api_key_override is not None else os.getenv("GEMINI_API_KEY", "")
    api_key = api_key.strip()

    if not api_key or api_key in PLACEHOLDER_KEYS:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it as an environment variable "
            "or copy .env.example to .env and add your key from "
            "https://aistudio.google.com/apikey"
        )

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return AppConfig(api_key=api_key, model=model)
