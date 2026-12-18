"""Settings for the shorts agent, read from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    provider_name: str
    temperature: float
    max_tokens: int
    timeout_s: float
    mode: str

    @classmethod
    def from_env(cls, mode: str = "v2") -> "Settings":
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
            api_key=os.environ.get("LLM_API_KEY", "ollama"),
            model=os.environ.get("LLM_MODEL", "qwen3:8b"),
            provider_name=os.environ.get("LLM_PROVIDER", "openai"),
            temperature=_float("LLM_TEMPERATURE", 0.2),
            max_tokens=_int("LLM_MAX_TOKENS", 900),
            timeout_s=_float("LLM_TIMEOUT", 120.0),
            mode=mode,
        )

    @property
    def is_local(self) -> bool:
        return any(host in self.base_url for host in ("localhost", "127.0.0.1", "0.0.0.0"))
