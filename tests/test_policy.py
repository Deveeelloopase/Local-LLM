"""Pure decision logic: tuning, batch caps, output cleanup, history fitting,
stream errors, alerts and config validation."""
import asyncio
from types import SimpleNamespace

import pytest

from local_llm_core.engine.inference import ctx_guard
from local_llm_core.engine.inference.batch_policy import (
    BatchCap, BatchTuning, PrefillPacer, PromptLookupDrafter, SpecController,
    UnsupportedFeatureError, require_batch_support,
)
from local_llm_core.engine.inference.output_pipeline import (
    OutputPipeline, TrailingTrimmer, join_prompt,
)
from local_llm_core.engine.utils.config_loader import (
    InferenceConfig, validate_keeping_valid,
)
from local_llm_server.monitoring.alerts import (
    ThresholdAlerter, merge_thresholds, percentile,
)
from local_llm_server.serving.history import (
    HistorySettings, fit_messages, storable_reply, visible_text,
)
from local_llm_server.serving.stream_errors import classify, error_marker


# ── batching policy ───────────────────────────────────────────────────────
def test_tuning_reads_config_and_ignores_bad_values():
    tuning = BatchTuning.from_config(
        {"kv_reserve_tokens": "32", "retain_fraction": "x",
         "prompt_lookup": {"enabled": True, "draft_tokens": 5}},
        {"reasoning_budget_tokens": 4000})
    assert tuning.kv_reserve_tokens == 32
    assert tuning.retain_fraction == BatchTuning().retain_fraction
    assert tuning.spec_enabled and tuning.spec_draft_tokens == 5
    assert tuning.reasoning_budget_tokens == 4000


def test_grammar_is_refused_by_the_batched_path():
    with pytest.raises(UnsupportedFeatureError):
        require_batch_support(SimpleNamespace(grammar="root ::= x", response_format=None))


def test_prefill_chunks_shrink_only_while_others_decode():
    pacer = PrefillPacer(slice_s=2.0, min_chunk=16)
    pacer.record(prefill_tokens=200, decode_tokens=1, seconds=2.0)
    assert pacer.chunk(512, others_decoding=False) == 512
    assert 16 <= pacer.chunk(512, others_decoding=True) < 512


def test_batch_cap_stops_where_throughput_stops_growing():
    cap = BatchCap(maximum=8, minimum=2, min_gain=0.05, min_samples=2, reprobe_s=10)
    for batch, rate in ((2, 10), (3, 14), (4, 14.1)):
        for _ in range(2):
            cap.record(batch, int(rate * 10), 10.0)
    assert cap.cap(now=0.0) == 3
    assert cap.cap(now=100.0) == 8          # measurements expire


def test_prompt_lookup_and_speculation_control():
    drafter = PromptLookupDrafter(ngram_max=3, ngram_min=1, draft_tokens=3)
    assert drafter.propose([1, 2, 3, 4, 5, 1, 2, 3]) == [4, 5, 1]
    assert drafter.propose([1, 2, 3]) == []
    control = SpecController(min_speedup=1.1, probe_interval=3)
    assert not control.should_try()
    control.record_plain(1.0)
    for _ in range(5):
        control.record_spec(proposed=8, accepted=0, produced=1, seconds=1.5)
    assert [control.should_try() for _ in range(3)] == [False, False, True]


def test_offloaded_layers_are_read_from_the_native_log():
    ctx_guard.reset_offload()
    ctx_guard.note_native_line("load_tensors: offloaded 21/41 layers to GPU\n")
    assert ctx_guard.last_offload() == (21, 41)
    ctx_guard.reset_offload()
    assert ctx_guard.last_offload() is None


# ── output cleanup ────────────────────────────────────────────────────────
@pytest.mark.parametrize("size", [1, 3, 7, 1000])
def test_trailing_marker_is_dropped_at_any_chunking(size):
    trimmer = TrailingTrimmer()
    text = "Here is the answer.\n\n###"
    out = "".join(trimmer.feed(text[i:i + size]) for i in range(0, len(text), size))
    assert (out + trimmer.flush()).rstrip() == "Here is the answer."


def test_trailing_marker_inside_open_code_block_is_kept():
    trimmer = TrailingTrimmer()
    text = "```python\n# header\n###"
    assert trimmer.feed(text) + trimmer.flush() == text


def test_forced_open_reasoning_is_shown_or_hidden():
    reply = "I should greet.</think>\n\nHello!"
    shown = OutputPipeline(strip_think=False, forced_open=True)
    assert (shown.feed(reply) + shown.flush()).startswith("<think>\nI should greet.")
    hidden = OutputPipeline(strip_think=True, forced_open=True)
    assert (hidden.feed(reply) + hidden.flush()).strip() == "Hello!"


def test_join_prompt_does_not_double_the_reasoning_tag():
    assert join_prompt("x<think>\n", "<think>\nplan") == "x<think>\nplan"


# ── history ───────────────────────────────────────────────────────────────
def _fit(messages, budget):
    render = lambda ms: "".join(f"{m['role']}:{m['content']}\n" for m in ms)

    async def count(text):
        return max(1, len(text) // 4)

    return asyncio.run(fit_messages(messages, budget, render, count, HistorySettings()))


def test_a_long_reply_is_shortened_instead_of_forgotten():
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "write a long story about a fox"},
        {"role": "assistant", "content": "<think>plan</think>" + "fox " * 3000},
        {"role": "user", "content": "continue"},
    ]
    kept, prompt, tokens, report = _fit(messages, budget=400)
    assert tokens <= 400
    assert [m["role"] for m in kept] == ["system", "user", "assistant", "user"]
    assert report["shortened"] >= 1 and "plan" not in prompt


def test_reasoning_storage_follows_config():
    reply = "<think>\nsecret plan\n</think>\n\nHi [⚡ERROR:internal:tokens=1:ref=ab]"
    assert "secret plan" in storable_reply(reply, {"persist_reasoning": True})
    assert storable_reply(reply, {"persist_reasoning": False}) == "Hi"
    assert visible_text(reply) == "Hi"


# ── stream errors ─────────────────────────────────────────────────────────
def test_errors_are_typed_and_never_leak_details():
    code, message = classify(MemoryError("/home/someone/model.gguf"))
    assert code == "memory" and "/home" not in message
    assert error_marker("nonsense", -5, "a]b/c" * 5) == "[⚡ERROR:internal:tokens=0:ref=abcabcab]"


# ── alerts ────────────────────────────────────────────────────────────────
def test_threshold_alert_fires_once_per_episode():
    clock = [0.0]
    seen = []
    alerter = ThresholdAlerter(repeat_s=100, hysteresis=0.05, sink=seen.append,
                               clock=lambda: clock[0])
    for value in (80, 90, 91, 86, 84):
        alerter.check("t", value, 85, "hot")
        clock[0] += 10
    assert len(seen) == 1 and alerter.active() == ["t"]     # 84 is within hysteresis
    alerter.check("t", 70, 85, "hot")
    assert alerter.active() == []
    alerter.check("t", 90, 85, "hot")
    clock[0] += 101
    alerter.check("t", 90, 85, "hot")
    assert len(seen) == 3


def test_idle_gpu_and_disabled_limits_do_not_alert():
    alerter = ThresholdAlerter()
    assert alerter.check("t", 99, 85, "hot", eligible=False) is None
    assert alerter.check("t", 99, 0, "hot") is None


def test_partial_thresholds_keep_the_other_defaults():
    merged = merge_thresholds({"gpu_temp_c": "80", "ram_utilization": "bad"})
    assert merged["gpu_temp_c"] == 80 and merged["ram_utilization"] == 0.95
    assert merged["latency_p99_ms"] == 0
    assert percentile([1, 2, 3, 4], 99) == 4 and percentile([], 99) == 0


# ── configuration ─────────────────────────────────────────────────────────
def test_unknown_inference_keys_reach_the_engine():
    cfg, problems = validate_keeping_valid(InferenceConfig, {
        "history": {"safety_tokens": 1}, "first_token_stall_s": 5,
        "continuous_batching": {"enabled": True, "pf_enabled": False}})
    dumped = cfg.model_dump()
    assert not problems
    assert dumped["history"] == {"safety_tokens": 1}
    assert dumped["first_token_stall_s"] == 5
    assert dumped["continuous_batching"]["pf_enabled"] is False


def test_one_bad_value_does_not_disable_batching():
    cfg, problems = validate_keeping_valid(InferenceConfig, {
        "continuous_batching": {"enabled": True, "n_seq_max": "many"}})
    assert problems and cfg.model_dump()["continuous_batching"]["enabled"] is True
