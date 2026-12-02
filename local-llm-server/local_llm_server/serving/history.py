"""Conversation history: cleaning, token-budgeted fitting, merging helpers.

The old fitter dropped whole messages, so one long answer that did not fit
left the model with only the newest line ("continue") and no memory.  This one
shortens long messages in the middle instead and keeps, in priority order:
system prompt, newest message, previous reply, the first request, then older
turns newest-first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

__version__ = "1.0.0"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_MARKER_RE = re.compile(r"\[⚡(?:TRUNCATED|INTERRUPTED|STALLED|ERROR):[^\]]*\]")
_LEGACY_ERROR_RE = re.compile(r"\[(?:Error|error):[^\]]*\]\s*$|\[Response interrupted[^\]]*\]\s*$")
OMISSION = "\n[... earlier part omitted to fit the context window ...]\n"


@dataclass
class HistorySettings:
    response_reserve_fraction: float = 0.25   # context kept free for the reply
    min_reply_tokens: int = 256
    safety_tokens: int = 64
    previous_reply_share: float = 0.6         # of what remains after newest msg
    anchor_share: float = 0.2                 # of what then remains
    truncate_head_fraction: float = 0.25      # of a shortened message kept from its start
    min_truncated_tokens: int = 48

    @classmethod
    def from_config(cls, inference_cfg: Optional[Mapping[str, Any]]) -> "HistorySettings":
        raw = dict((inference_cfg or {}).get("history") or {})
        out = cls()
        for name, default in vars(cls()).items():
            if raw.get(name) is None:
                continue
            try:
                setattr(out, name, type(default)(raw[name]))
            except (TypeError, ValueError):
                pass
        out.response_reserve_fraction = min(0.75, max(0.05, out.response_reserve_fraction))
        out.truncate_head_fraction = min(1.0, max(0.0, out.truncate_head_fraction))
        return out

    def prompt_budget(self, n_ctx: int, requested_max_tokens: int) -> int:
        reserve = int(n_ctx * self.response_reserve_fraction)
        if requested_max_tokens and requested_max_tokens > 0:
            reserve = min(requested_max_tokens, reserve)
        reserve = max(min(self.min_reply_tokens, n_ctx // 2), reserve)
        return max(64, n_ctx - reserve - self.safety_tokens)


def visible_text(content: str) -> str:
    """Reply text without reasoning, stream markers and error notices."""
    text = _MARKER_RE.sub("", content or "")
    text = _LEGACY_ERROR_RE.sub("", text)
    text = _THINK_BLOCK_RE.sub("", text)
    start = text.find("<think>")
    if start >= 0:                      # reasoning that was cut off
        text = text[:start]
    if "</think>" in text:              # orphan closer (forced-open template)
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def middle_truncate(content: str, keep_chars: int, head_fraction: float) -> str:
    if len(content) <= keep_chars:
        return content
    head = int(keep_chars * head_fraction)
    tail = max(0, keep_chars - head)
    out = content[:head] + OMISSION + (content[-tail:] if tail else "")
    # keep markdown code fences balanced after cutting the middle out
    if content[:head].count("```") % 2:
        out = content[:head] + "\n```" + OMISSION + (content[-tail:] if tail else "")
    return out


Counter = Callable[[str], Awaitable[int]]


async def fit_messages(
    messages: Sequence[Dict[str, str]],
    budget: int,
    render: Callable[[List[Dict[str, str]]], str],
    count: Counter,
    settings: HistorySettings,
) -> tuple:
    """Return (kept_messages, prompt, tokens, report)."""
    msgs = [dict(m) for m in messages]
    prompt = render(msgs)
    tokens = await count(prompt)
    report = {"dropped": 0, "shortened": 0}
    if tokens <= budget or not msgs:
        return msgs, prompt, tokens, report

    system = [m for m in msgs if m.get("role") == "system"]
    body = [m for m in msgs if m.get("role") != "system"]
    if not body:
        return msgs, prompt, tokens, report
    newest = body[-1]
    older = body[:-1]

    base = await count(render(system + [newest]))
    if base >= budget:
        return system + [newest], render(system + [newest]), base, {
            "dropped": len(older), "shortened": 0}
    remaining = budget - base

    kept: Dict[int, Dict[str, str]] = {}

    async def _cost(message: Dict[str, str]) -> int:
        return max(1, await count(message.get("content", ""))) + 8   # role framing

    async def _take(index: int, limit: int) -> int:
        """Keep older[index] using at most `limit` tokens; return tokens used."""
        message = dict(older[index])
        if message.get("role") == "assistant":
            message["content"] = visible_text(message.get("content", ""))
        cost = await _cost(message)
        if cost <= limit:
            kept[index] = message
            return cost
        if limit < settings.min_truncated_tokens:
            return 0
        content = message.get("content", "")
        keep_chars = int(len(content) * (limit / cost) * 0.9)
        while keep_chars > 0:
            candidate = dict(message, content=middle_truncate(
                content, keep_chars, settings.truncate_head_fraction))
            used = await _cost(candidate)
            if used <= limit:
                kept[index] = candidate
                report["shortened"] += 1
                return used
            keep_chars = int(keep_chars * 0.8) - 8
        return 0

    # 1. previous reply, 2. the first request, 3. the rest newest-first
    previous = next((i for i in range(len(older) - 1, -1, -1)
                     if older[i].get("role") == "assistant"), None)
    anchor = next((i for i, m in enumerate(older) if m.get("role") == "user"), None)
    if previous is not None:
        share = settings.previous_reply_share if len(older) > 1 else 1.0
        remaining -= await _take(previous, int(remaining * share))
    if anchor is not None and anchor not in kept:
        remaining -= await _take(anchor, max(settings.min_truncated_tokens,
                                             int(remaining * settings.anchor_share)))
    for i in range(len(older) - 1, -1, -1):
        if i in kept:
            continue
        used = await _take(i, remaining)
        if not used:
            break
        remaining -= used

    # per-message costs are estimates: verify and trim the oldest until it fits
    while True:
        chosen = system + [kept[i] for i in sorted(kept)] + [newest]
        prompt = render(chosen)
        tokens = await count(prompt)
        if tokens <= budget or not kept:
            break
        order = sorted(kept)
        victim = next((i for i in order if i not in (previous, anchor)), order[0])
        del kept[victim]
    report["dropped"] = len(older) - len(kept)
    return chosen, prompt, tokens, report


def restore_reasoning(merged: List[dict], stored: Sequence[dict]) -> List[dict]:
    """Clients may resend replies without their reasoning; keep the stored copy."""
    by_text = {}
    for message in stored or []:
        content = message.get("content", "")
        if message.get("role") == "assistant" and "<think>" in content:
            by_text[visible_text(content)] = content
    if not by_text:
        return merged
    out = []
    for message in merged:
        content = message.get("content", "")
        if message.get("role") == "assistant" and "<think>" not in content:
            kept = by_text.get(visible_text(content))
            if kept and visible_text(content):
                message = dict(message, content=kept)
        out.append(message)
    return out


def storable_reply(content: str, conversations_cfg: Optional[Mapping[str, Any]]) -> str:
    """What is written to the conversation store for an assistant reply."""
    cfg = conversations_cfg or {}
    text = _MARKER_RE.sub("", content or "")
    text = _LEGACY_ERROR_RE.sub("", text).rstrip()
    if not cfg.get("persist_reasoning", True):
        return visible_text(text)
    limit = int(cfg.get("persist_reasoning_max_chars", 0) or 0)
    if limit > 0:
        def _cap(match: "re.Match") -> str:
            block = match.group(0)
            if len(block) <= limit:
                return block
            return "<think>\n" + middle_truncate(
                block[7:block.rfind("</think>")], limit, 0.5) + "\n</think>\n\n"
        text = _THINK_BLOCK_RE.sub(_cap, text)
    return text
