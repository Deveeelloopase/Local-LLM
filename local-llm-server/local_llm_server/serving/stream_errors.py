"""Typed, client-safe failure reporting for streams.

A stream's HTTP status is already sent when generation fails, so the outcome
travels in band as ``[⚡ERROR:<code>:tokens=<n>:ref=<id>]``.  Clients render it
as a notice with a Retry / Continue action; it is never stored as reply text
and never carries exception text (which can hold paths or internals).
"""
from __future__ import annotations

import asyncio
from typing import Tuple

__version__ = "1.0.0"

MESSAGES = {
    "busy": "The server is busy. Retry in a few seconds.",
    "prompt_too_long": "This conversation no longer fits the model's context. "
                       "Shorten the message or start a new chat.",
    "unsupported": "This request uses a feature that continuous batching does not support.",
    "memory": "The server is low on memory. Retry shortly.",
    "internal": "Generation stopped on the server. Retry or continue.",
}


def classify(exc: BaseException) -> Tuple[str, str]:
    """Map an exception to (code, user-facing message)."""
    name = type(exc).__name__
    if name == "PromptTooLongError" or name == "PromptTooLargeError":
        code = "prompt_too_long"
    elif name == "UnsupportedFeatureError":
        code = "unsupported"
    elif name == "PoolUnavailable" or isinstance(exc, asyncio.QueueFull):
        code = "busy"
    elif isinstance(exc, MemoryError):
        code = "memory"
    else:
        code = "internal"
    return code, MESSAGES[code]


def error_marker(code: str, tokens: int = 0, ref: str = "") -> str:
    code = code if code in MESSAGES else "internal"
    safe_ref = "".join(c for c in str(ref) if c.isalnum() or c in "-_")[:8]
    return f"[⚡ERROR:{code}:tokens={max(0, int(tokens))}:ref={safe_ref}]"
