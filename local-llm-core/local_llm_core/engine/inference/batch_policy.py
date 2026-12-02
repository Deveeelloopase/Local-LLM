"""Scheduling policy for the continuous-batching engine.

Pure Python (no llama.cpp import) so every rule here is unit-testable.

* ``BatchTuning``      - every tunable of the batched engine, read from
                         ``inference.continuous_batching`` in config.yaml.
* ``PrefillPacer``     - sizes prefill chunks so that a long prompt cannot
                         freeze the sequences that are already streaming.
* ``BatchCap``         - measures aggregate tokens/s per batch size and stops
                         admitting more sequences once adding one no longer
                         raises throughput (the measured form of the
                         compute/bandwidth crossover B*).
* ``PromptLookupDrafter`` / ``SpecController`` - n-gram speculative decoding
                         that switches itself off when it does not pay.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence

__version__ = "1.0.0"


class PromptTooLongError(ValueError):
    """The prompt cannot fit in the context window of one sequence."""

    def __init__(self, prompt_tokens: int, capacity: int) -> None:
        super().__init__(
            f"prompt is {prompt_tokens} tokens but the context holds "
            f"{capacity}; shorten the conversation or raise "
            f"model_loader.max_context_tokens"
        )
        self.prompt_tokens = prompt_tokens
        self.capacity = capacity


class UnsupportedFeatureError(ValueError):
    """The request needs something continuous batching does not implement."""


def require_batch_support(request: object) -> None:
    """Fail loudly instead of silently ignoring output constraints."""
    wanted = []
    if getattr(request, "grammar", None):
        wanted.append("grammar")
    fmt = getattr(request, "response_format", None)
    if fmt and str(fmt.get("type") or "").lower() not in ("", "text"):
        wanted.append("response_format")
    if wanted:
        raise UnsupportedFeatureError(
            f"{' and '.join(wanted)} not supported with continuous batching; "
            "set inference.continuous_batching.enabled: false to use it")


@dataclass
class RebuildNeed:
    """Memory a context rebuild still has to find, in MiB."""

    ram_mb: int
    device_mb: int
    weights_ram_mb: int
    weights_device_mb: int


def rebuild_memory_need(
    weights_mb: int,
    new_ctx_mb: int,
    margin_mb: int,
    gpu_fraction: float,
    mmap: bool,
    mlock: bool,
    count_resident: bool = False,
) -> RebuildNeed:
    """Memory needed to rebuild the context of an ALREADY LOADED model.

    The check runs against *currently available* memory, so weights that are
    already allocated (GPU buffers, mlock'd or non-mmap host copies) have
    been subtracted from it once and must not be counted again. Only the
    mmap'd CPU share is still reported as "available" by the kernel (it is
    reclaimable page cache) although decode needs it resident.
    ``count_resident=True`` restores the stricter weights-plus-context rule.
    """
    f = min(1.0, max(0.0, float(gpu_fraction)))
    if count_resident:
        w_ram = weights_mb
    else:
        w_ram = int(weights_mb * (1.0 - f)) if (mmap and not mlock) else 0
    w_dev = int(weights_mb * f)
    # The device budget is a capacity (not "free now"), so offloaded weights
    # do count against it. Nothing offloaded means no device requirement.
    return RebuildNeed(
        ram_mb=w_ram + new_ctx_mb + margin_mb,
        device_mb=(w_dev + new_ctx_mb) if f > 0.0 else 0,
        weights_ram_mb=w_ram,
        weights_device_mb=w_dev,
    )


@dataclass
class BatchTuning:
    """Tunables. Defaults apply only when config.yaml does not set a key."""

    # KV accounting
    kv_reserve_tokens: int = 16          # cells never handed out
    kv_admit_headroom_tokens: int = 256  # free cells wanted for a new reply
    context_end_reserve: int = 4         # stop a reply this close to n_ctx
    prefix_reuse_min_tokens: int = 8
    retain_fraction: float = 0.5         # share of n_ctx idle slots may keep
    decode_retry_limit: int = 4          # consecutive "no KV slot" retries
    # Prefill pacing
    prefill_slice_s: float = 2.0         # max pause a prefill may cause others
    min_prefill_chunk: int = 16
    # Reasoning
    reasoning_budget_tokens: int = 0     # 0 = unlimited
    reasoning_close_text: str = "\n</think>\n\n"
    # Batch cap (B*)
    auto_batch_cap: bool = True
    batch_cap_min: int = 2
    batch_cap_min_gain: float = 0.05
    batch_cap_min_samples: int = 24
    batch_cap_reprobe_s: float = 600.0
    # Prompt-lookup speculative decoding
    spec_enabled: bool = False
    spec_ngram_max: int = 3
    spec_ngram_min: int = 1
    spec_draft_tokens: int = 8
    spec_min_speedup: float = 1.08
    spec_probe_interval: int = 32
    # Context rebuild
    rebuild_margin_mb: int = 512
    rebuild_count_resident_weights: bool = False
    prefix_cache_reserved_slots: int = 2

    @classmethod
    def from_config(cls, cb_cfg: Optional[Mapping[str, Any]],
                    inference_cfg: Optional[Mapping[str, Any]] = None) -> "BatchTuning":
        cb = dict(cb_cfg or {})
        spec = dict(cb.get("prompt_lookup") or {})
        for key, val in spec.items():
            cb.setdefault(f"spec_{key}", val)
        inf = inference_cfg or {}
        if "reasoning_budget_tokens" not in cb and "reasoning_budget_tokens" in inf:
            cb["reasoning_budget_tokens"] = inf["reasoning_budget_tokens"]
        out: Dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in cb or cb[f.name] is None:
                continue
            default = f.default
            try:
                if isinstance(default, bool):
                    out[f.name] = bool(cb[f.name])
                elif isinstance(default, int):
                    out[f.name] = max(0, int(cb[f.name]))
                elif isinstance(default, float):
                    out[f.name] = max(0.0, float(cb[f.name]))
                else:
                    out[f.name] = str(cb[f.name])
            except (TypeError, ValueError):
                continue        # keep the default for an unparseable value
        return cls(**out)


class PrefillPacer:
    """Chunk size that keeps other streams responsive.

    The engine reports every step; the pacer keeps a running estimate of
    prompt tokens per second from steps that were mostly prefill.
    """

    def __init__(self, slice_s: float, min_chunk: int, alpha: float = 0.3) -> None:
        self.slice_s = slice_s
        self.min_chunk = max(1, min_chunk)
        self.alpha = alpha
        self.tps: float = 0.0

    def record(self, prefill_tokens: int, decode_tokens: int, seconds: float) -> None:
        if seconds <= 0 or prefill_tokens < self.min_chunk or prefill_tokens <= decode_tokens * 4:
            return
        sample = (prefill_tokens + decode_tokens) / seconds
        self.tps = sample if self.tps <= 0 else (1 - self.alpha) * self.tps + self.alpha * sample

    def chunk(self, requested: int, others_decoding: bool) -> int:
        if not others_decoding or self.slice_s <= 0:
            return requested
        if self.tps <= 0:
            return min(requested, self.min_chunk * 2)
        return min(requested, max(self.min_chunk, int(self.tps * self.slice_s)))


class BatchCap:
    """Largest batch size that still raises aggregate throughput."""

    def __init__(self, maximum: int, minimum: int, min_gain: float,
                 min_samples: int, reprobe_s: float) -> None:
        self.maximum = max(1, maximum)
        self.minimum = max(1, min(minimum, self.maximum))
        self.min_gain = min_gain
        self.min_samples = max(1, min_samples)
        self.reprobe_s = reprobe_s
        self._tokens: Dict[int, float] = {}
        self._seconds: Dict[int, float] = {}
        self._count: Dict[int, int] = {}
        self._capped_at: Optional[float] = None

    def record(self, batch: int, tokens: int, seconds: float) -> None:
        if batch < 1 or seconds <= 0:
            return
        self._tokens[batch] = self._tokens.get(batch, 0.0) + tokens
        self._seconds[batch] = self._seconds.get(batch, 0.0) + seconds
        self._count[batch] = self._count.get(batch, 0) + 1

    def throughput(self, batch: int) -> Optional[float]:
        if self._count.get(batch, 0) < self.min_samples:
            return None
        return self._tokens[batch] / self._seconds[batch]

    def cap(self, now: float) -> int:
        if self._capped_at is not None and now - self._capped_at >= self.reprobe_s:
            self._tokens.clear(); self._seconds.clear(); self._count.clear()
            self._capped_at = None
        for b in range(self.minimum, self.maximum):
            here, nxt = self.throughput(b), self.throughput(b + 1)
            if here is not None and nxt is not None and nxt < here * (1.0 + self.min_gain):
                if self._capped_at is None:
                    self._capped_at = now
                return b
        return self.maximum


class PromptLookupDrafter:
    """Propose the continuation that followed the same n-gram earlier."""

    def __init__(self, ngram_max: int, ngram_min: int, draft_tokens: int) -> None:
        self.ngram_max = max(1, ngram_max)
        self.ngram_min = max(1, min(ngram_min, self.ngram_max))
        self.draft_tokens = max(1, draft_tokens)

    def propose(self, history: Sequence[int], limit: Optional[int] = None) -> List[int]:
        want = self.draft_tokens if limit is None else min(self.draft_tokens, limit)
        n_hist = len(history)
        if want <= 0 or n_hist < self.ngram_min + 1:
            return []
        for n in range(min(self.ngram_max, n_hist - 1), self.ngram_min - 1, -1):
            tail = list(history[-n:])
            first = tail[0]
            # newest earlier occurrence wins
            for start in range(n_hist - n - 1, -1, -1):
                if history[start] == first and list(history[start:start + n]) == tail:
                    follow = list(history[start + n:start + n + want])
                    if follow:
                        return follow
        return []


@dataclass
class SpecController:
    """Use speculation only while it is measurably faster than plain decode."""

    min_speedup: float = 1.08
    probe_interval: int = 32
    alpha: float = 0.2
    plain_step_s: float = 0.0
    spec_tps: float = 0.0
    proposed: int = 0
    accepted: int = 0
    steps: int = 0
    _since_probe: int = field(default=0, repr=False)
    _warm: int = field(default=0, repr=False)

    def record_plain(self, seconds: float) -> None:
        if seconds > 0:
            self.plain_step_s = seconds if self.plain_step_s <= 0 else (
                (1 - self.alpha) * self.plain_step_s + self.alpha * seconds)

    def record_spec(self, proposed: int, accepted: int, produced: int, seconds: float) -> None:
        self.proposed += proposed
        self.accepted += accepted
        self.steps += 1
        self._warm += 1
        if seconds > 0:
            rate = produced / seconds
            self.spec_tps = rate if self.spec_tps <= 0 else (
                (1 - self.alpha) * self.spec_tps + self.alpha * rate)

    def should_try(self) -> bool:
        if self.plain_step_s <= 0:
            return False                      # need a baseline first
        if self._warm < 4:
            return True                       # warm-up sample
        if self.spec_tps * self.plain_step_s >= self.min_speedup:
            return True
        self._since_probe += 1
        if self._since_probe >= self.probe_interval:
            self._since_probe = 0
            return True
        return False

    @property
    def acceptance(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def speedup(self) -> float:
        return self.spec_tps * self.plain_step_s
