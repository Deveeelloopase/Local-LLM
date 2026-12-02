"""Server helpers, conversation store and terminal client behaviour."""
import asyncio
from types import SimpleNamespace

import pytest

from local_llm_client.cli.commands.chat import ThinkParser
from local_llm_server.memory.conversation_store import SQLiteConversationStore
from local_llm_server.serving import api_server


def _request_context(cfg):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(ctx={"cfg": cfg})))


def _message(role, content):
    return SimpleNamespace(role=role, content=content)


def test_oversized_input_is_rejected():
    body = SimpleNamespace(prompt="x" * 11)
    with pytest.raises(api_server.HTTPException) as caught:
        api_server._enforce_request_limits(
            _request_context({"security": {"max_prompt_length": 10}}), body)
    assert caught.value.status_code == 413


def test_long_history_keeps_system_and_newest_turns():
    body = SimpleNamespace(messages=[_message("system", "s")] + [
        _message("user" if i % 2 == 0 else "assistant", str(i)) for i in range(10)])
    api_server._enforce_request_limits(
        _request_context({"security": {"max_messages": 4}}), body)
    assert [m.content for m in body.messages] == ["s", "7", "8", "9"]


def test_long_assistant_replies_do_not_trip_the_input_limit():
    body = SimpleNamespace(messages=[_message("assistant", "x" * 500),
                                     _message("user", "go on")])
    api_server._enforce_request_limits(
        _request_context({"security": {"max_prompt_length": 100}}), body)
    assert len(body.messages) == 2


def test_reads_wait_for_the_reply_still_being_saved():
    async def main():
        saved = []

        async def stream():
            yield b"a"
            api_server._spawn_persist("c1", save(), name="save")

        async def save():
            await asyncio.sleep(0.05)
            saved.append(True)

        async def consume():
            async for _ in api_server._tracked_stream("c1", stream()):
                await asyncio.sleep(0.05)

        consumer = asyncio.create_task(consume())
        await asyncio.sleep(0.01)
        await api_server._await_saves(_request_context({}), "c1", include_streams=True)
        assert saved == [True]
        await consumer
        assert not api_server._ACTIVE_STREAMS and not api_server._PENDING_SAVES

    asyncio.run(main())


def test_checkpoints_survive_message_saves_and_are_trimmed(tmp_path):
    pytest.importorskip("aiosqlite")

    async def main():
        store = SQLiteConversationStore(str(tmp_path / "c.db"))
        store.max_checkpoints = 3
        await store._init_pool()
        await store._create_tables()
        try:
            for i in range(6):
                await store.save_checkpoint("conv", {
                    "model_id": "m", "segment_id": i, "accumulated_text": "t" * i,
                    "tokens_generated": i, "status": "in_progress"})
                await asyncio.sleep(0.01)
            await store.create("conv", [{"role": "user", "content": "hi"}])
            latest = await store.get_latest_checkpoint("conv")
            assert latest and latest["segment_id"] == 5
            rows = await store._fetchone(
                "SELECT COUNT(*) FROM generation_checkpoints WHERE conv_id = ?", ("conv",))
            assert rows[0] == 3
        finally:
            await store.close()

    asyncio.run(main())


def test_postgres_parameters_lose_nul_characters():
    from local_llm_server.memory.conversation_store import PostgreSQLConversationStore
    assert PostgreSQLConversationStore._clean(("a\x00b", 1, None)) == ("ab", 1, None)


@pytest.mark.parametrize("size", [1, 2, 5, 100])
def test_reasoning_is_separated_from_the_answer(size):
    text = "<think>\nplan the reply\n</think>\n\nHello <think> is a tag."
    parser, thinking, answer = ThinkParser(), "", ""
    for i in range(0, len(text), size):
        t, a = parser.push(text[i:i + size])
        thinking, answer = thinking + t, answer + a
    t, a = parser.flush()
    assert (thinking + t).strip() == "plan the reply"
    assert (answer + a) == "Hello <think> is a tag."
