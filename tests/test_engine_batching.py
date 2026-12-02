"""Continuous batching against a real llama.cpp context (tiny random model).

Random weights make the text meaningless; the tests check scheduling, KV
accounting and recovery, which do not depend on what the model says.
"""
import asyncio
from types import SimpleNamespace

import pytest

llama_cpp = pytest.importorskip("llama_cpp")

from local_llm_core.engine.inference.batch_policy import BatchTuning
from local_llm_core.engine.inference.batched_engine import BatchedInferenceEngine
from local_llm_core.engine.inference.inference_engine import InferenceRequest

PROMPT = "The quick brown fox jumps over the lazy dog. "


def _llama(path, n_ctx):
    return llama_cpp.Llama(model_path=path, n_ctx=n_ctx, n_batch=64, n_ubatch=64,
                           n_threads=2, logits_all=False, verbose=False)


def _request(i, max_tokens=24, repeat=1, **kw):
    return InferenceRequest(prompt=f"{i}: " + PROMPT * repeat, model_id="tiny",
                            max_tokens=max_tokens, temperature=0.0, **kw)


async def _run(engine, request):
    return "".join([t async for t in engine.generate_stream(request)])


def _with_engine(path, body, *, n_ctx=1024, n_seq_max=4, tuning=None):
    async def main():
        llm = _llama(path, n_ctx)
        engine = BatchedInferenceEngine(
            llm, n_seq_max=n_seq_max, adaptive_n_seq_max=False,
            tuning=tuning or BatchTuning())
        await engine.start()
        try:
            return await asyncio.wait_for(body(engine), timeout=120)
        finally:
            await engine.shutdown()
            llm.close()
    return asyncio.run(main())


def test_concurrent_replies_equal_solo_replies(tiny_gguf):
    async def body(engine):
        solo = [await _run(engine, _request(i)) for i in range(3)]
        together = await asyncio.gather(*[_run(engine, _request(i)) for i in range(3)])
        return solo, list(together)

    solo, together = _with_engine(tiny_gguf, body)
    assert solo == together


def test_more_requests_than_kv_holds_all_finish(tiny_gguf):
    async def body(engine):
        requests = [_request(i, max_tokens=120, repeat=2) for i in range(4)]
        await asyncio.gather(*[_run(engine, r) for r in requests])
        return requests, engine

    requests, engine = _with_engine(tiny_gguf, body, n_ctx=320)
    assert all(r.finish_reason_out in ("stop", "length") for r in requests)
    assert all(r.tokens_out >= 0 for r in requests)
    assert not engine._active and not engine._pending


def test_recovers_when_llama_reports_no_kv_slot(tiny_gguf):
    """Disable the engine's own KV accounting so llama_decode really runs out."""
    async def body(engine):
        engine._total_cap = 10 ** 6
        requests = [_request(i, max_tokens=150, repeat=2) for i in range(4)]
        await asyncio.gather(*[_run(engine, r) for r in requests])
        return requests, engine._noslot_total

    requests, no_slot_events = _with_engine(tiny_gguf, body, n_ctx=320)
    assert no_slot_events > 0, "the test no longer provokes a full KV cache"
    assert all(r.finish_reason_out in ("stop", "length") for r in requests)


def test_oversized_prompt_is_a_typed_error(tiny_gguf):
    async def body(engine):
        with pytest.raises(ValueError) as caught:
            await _run(engine, _request(0, repeat=200))
        return type(caught.value).__name__

    assert _with_engine(tiny_gguf, body, n_ctx=256) == "PromptTooLongError"


def test_checkpoints_build_on_the_unslid_text(tiny_gguf):
    async def body(engine):
        seen = []

        async def keep(checkpoint):
            seen.append((checkpoint.accumulated_text, checkpoint.tokens_generated))

        request = _request(0, max_tokens=12)
        request.checkpoint_prompt = "ORIGINAL FULL TEXT|"
        request.checkpoint_token_base = 100
        out = "".join([t async for t in engine.generate_segmented(
            request, keep, segment_size=4)])
        return out, seen

    out, seen = _with_engine(tiny_gguf, body)
    assert seen
    text, tokens = seen[-1]
    assert text == "ORIGINAL FULL TEXT|" + out
    assert tokens > 100


def test_rebuild_check_does_not_count_loaded_weights_twice():
    from local_llm_core.engine.inference.batch_policy import rebuild_memory_need
    # the figures from a real log line that wrongly disabled batching
    args = dict(weights_mb=5282, new_ctx_mb=2305, margin_mb=512)
    offloaded = rebuild_memory_need(**args, gpu_fraction=1.0, mmap=True, mlock=False)
    assert offloaded.ram_mb == 2817 and offloaded.ram_mb < 7657
    cpu_mmap = rebuild_memory_need(**args, gpu_fraction=0.0, mmap=True, mlock=False)
    assert cpu_mmap.ram_mb == 8099 and cpu_mmap.device_mb == 0
    locked = rebuild_memory_need(**args, gpu_fraction=0.0, mmap=True, mlock=True)
    assert locked.ram_mb == 2817
    half = rebuild_memory_need(**args, gpu_fraction=0.5, mmap=True, mlock=False)
    assert half.ram_mb == 2817 + 2641 and half.device_mb == 2641 + 2305
    strict = rebuild_memory_need(**args, gpu_fraction=1.0, mmap=True, mlock=False,
                                 count_resident=True)
    assert strict.ram_mb == 8099


def test_weights_placement_reads_the_load_parameters():
    engine = BatchedInferenceEngine.__new__(BatchedInferenceEngine)
    engine._n_layer = 39
    engine.llm = SimpleNamespace(model_params=SimpleNamespace(
        use_mmap=False, use_mlock=True, n_gpu_layers=0))
    assert engine._weights_placement() == (0.0, False, True)
