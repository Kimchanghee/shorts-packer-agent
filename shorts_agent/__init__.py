"""ShortsPacker — a product-shorts script agent traced with Sentry Agent Tracing."""

from .agent import ShortsPacker, RunResult
from .config import Settings
from .providers import OpenAICompatibleProvider

__all__ = ["ShortsPacker", "RunResult", "Settings", "OpenAICompatibleProvider"]
__version__ = "0.2.0"
