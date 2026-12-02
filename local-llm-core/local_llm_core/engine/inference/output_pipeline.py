"""Text post-processing shared by every streaming path.

Order of work on each chunk:

1. forced-open reasoning: templates such as Granite end the prompt with
   ``<think>``, so the model only ever emits the closing tag.  The opening tag
   is put back (thinking shown) or the stripper starts inside the block
   (thinking hidden).
2. think stripping (``ThinkStripper``).
3. trailing artifact trim: marker-only tails such as a lone ``###`` or ``---``
   are held back and dropped if the reply ends there.
4. loop / solicitation guards.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from .stream_guards import LoopGuardV2, SolicitationGuard, ThinkStripper

__version__ = "1.0.0"

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"

DEFAULT_ARTIFACT_PATTERN = r"(?:(?:\n[ \t]*(?:#{1,6}|-{3,}|\*{3,}|_{3,})?[ \t]*)+|[ \t]+#{3,6}[ \t]*)$"
_HOLD_RE = re.compile(r"[\s#\-*_]+$")


def prompt_opens_think(prompt: str) -> bool:
    """True when the rendered prompt leaves a reasoning block open."""
    return (prompt or "").rstrip().endswith(OPEN_TAG)


def inside_think(text: str) -> bool:
    """True when ``text`` ends inside an unclosed reasoning block."""
    return text.rfind(OPEN_TAG) > text.rfind(CLOSE_TAG)


def join_prompt(prompt: str, text: str) -> str:
    """prompt + reply for a continuation, without doubling a reasoning tag the
    prompt already opened."""
    if prompt and prompt_opens_think(prompt) and text.lstrip().startswith(OPEN_TAG):
        text = text.lstrip()[len(OPEN_TAG):].lstrip("\n")
    return (prompt or "") + text


class TrailingTrimmer:
    """Hold back marker-only tails until we know whether more text follows."""

    def __init__(self, pattern: str = DEFAULT_ARTIFACT_PATTERN, max_hold: int = 64) -> None:
        self._re = re.compile(pattern) if pattern else None
        self._hold = ""
        self._max = max_hold
        self._fences = 0
        self._emitted_text = False

    def feed(self, chunk: str) -> str:
        if self._re is None:
            return chunk
        buf = self._hold + chunk
        m = _HOLD_RE.search(buf)
        cut = m.start() if m else len(buf)
        cut = max(cut, len(buf) - self._max)
        out, self._hold = buf[:cut], buf[cut:]
        self._fences += out.count("```")
        self._emitted_text = self._emitted_text or bool(out.strip())
        return out

    def flush(self) -> str:
        rest, self._hold = self._hold, ""
        if self._re is None or not rest or not self._emitted_text or self._fences % 2:
            return rest                        # inside a code block: keep as is
        cleaned = self._re.sub("", rest)
        return cleaned if cleaned.strip() else ""


class OutputPipeline:
    """feed() each model chunk, then flush().  ``stop_reason`` is set when a
    guard wants generation to end."""

    def __init__(
        self,
        *,
        strip_think: bool,
        forced_open: bool = False,
        announce_open: bool = True,
        artifact_pattern: str = DEFAULT_ARTIFACT_PATTERN,
        loop_guard: Optional[Any] = None,
        solicitation_guard: Optional[Any] = None,
    ) -> None:
        self._stripper = ThinkStripper(strip=strip_think)
        if forced_open and strip_think:
            self._stripper._in_think = True
        self._prefix = (OPEN_TAG + "\n") if (forced_open and not strip_think and announce_open) else ""
        self._trim = TrailingTrimmer(artifact_pattern)
        self._loop = loop_guard
        self._solicit = solicitation_guard
        self.stop_reason: Optional[str] = None

    @classmethod
    def from_request(cls, request: Any, inference_cfg: Mapping[str, Any]) -> "OutputPipeline":
        cfg = inference_cfg or {}
        prompt = str(getattr(request, "prompt", "") or "")
        resumed = bool(getattr(request, "is_resume", False))
        forced = inside_think(prompt) if resumed else prompt_opens_think(prompt)
        cleanup = cfg.get("output_cleanup") or {}
        pattern = cleanup.get("trailing_artifact_pattern", DEFAULT_ARTIFACT_PATTERN)
        if not cleanup.get("enabled", True):
            pattern = ""
        loop = LoopGuardV2(
            min_cover=int(cfg.get("loop_guard_min_cover", 800)),
            window=int(cfg.get("loop_guard_window", 8000)),
            check_every=int(cfg.get("loop_guard_check_every", 48)),
            heading_repeats=int(cfg.get("loop_guard_heading_repeats", 3)),
            shingle_n=int(cfg.get("loop_guard_shingle_n", 8)),
            shingle_window=int(cfg.get("loop_guard_shingle_window", 6000)),
            shingle_ratio=float(cfg.get("loop_guard_shingle_ratio", 0.45)),
            shingle_min_words=int(cfg.get("loop_guard_shingle_min_words", 600)),
        ) if cfg.get("loop_guard_enabled", True) else None
        solicit = SolicitationGuard(
            grace_tokens=int(cfg.get("solicitation_grace_tokens", 64)),
            min_arm_tokens=int(cfg.get("solicitation_min_arm_tokens", 256)),
            families=cfg.get("solicitation_families") or None,
        ) if cfg.get("solicitation_guard_enabled", True) else None
        return cls(
            strip_think=bool(getattr(request, "strip_think", True)),
            forced_open=forced,
            announce_open=not resumed,
            artifact_pattern=pattern,
            loop_guard=loop,
            solicitation_guard=solicit,
        )

    def _guard(self, text: str) -> None:
        if not text or self.stop_reason:
            return
        if self._loop is not None and self._loop.feed(text):
            self.stop_reason = f"loop: {getattr(self._loop, 'reason', 'repetition')}"
        elif self._solicit is not None and self._solicit.feed(text):
            self.stop_reason = "solicitation"

    def feed(self, chunk: str) -> str:
        text = self._trim.feed(self._stripper.feed(chunk))
        self._guard(text)
        if text and self._prefix:
            text, self._prefix = self._prefix + text, ""
        return text

    def flush(self) -> str:
        text = self._trim.feed(self._stripper.flush()) + self._trim.flush()
        if text and self._prefix:
            text, self._prefix = self._prefix + text, ""
        return text
