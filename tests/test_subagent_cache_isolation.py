"""Parent and subagent threads share a session key; the cache fallback must not cross them.

Regression: an interrupted parent turn (``response.incomplete``) is never cached,
so the next parent request chains on an unknown ``previous_response_id`` and the
shim falls back to the "latest" snapshot. Session-wide, that was the subagent's
conversation: the parent's history was replaced by the reviewer's.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from codex_shim.chatgpt_conversation_cache import ChatgptConversationCache, cache_scope_from_headers
from ws_test_support import (
    MockUpstreamWsState,
    install_chatgpt_auth,
    recv_until_terminal,
    start_shim_with_mock_chatgpt_ws,
)

_SESSION = "sess-shared"
_PARENT = {"session-id": _SESSION, "thread-id": "thread-parent"}
_CHILD = {"session-id": _SESSION, "thread-id": "thread-child"}


def _message_turn(resp_id: str, text: str) -> list[dict[str, Any]]:
    message = {
        "type": "message",
        "id": f"msg_{resp_id}",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }
    return [
        {"type": "response.created", "response": {"id": resp_id, "model": "gpt-5.5"}},
        {"type": "response.output_item.done", "response": {"id": resp_id}, "item": message},
        {"type": "response.completed", "response": {"id": resp_id, "model": "gpt-5.5", "status": "completed"}},
    ]


def _user(text: str) -> list[dict[str, Any]]:
    return [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}]


@pytest.mark.asyncio
async def test_parent_chain_break_falls_back_to_parent_history_not_subagent(monkeypatch, tmp_path):
    install_chatgpt_auth(monkeypatch, tmp_path)
    state = MockUpstreamWsState(
        response_sequences=[
            _message_turn("resp_parent_1", "parent answer"),
            _message_turn("resp_child_1", "child answer"),
        ]
    )
    shim_client, upstream_client = await start_shim_with_mock_chatgpt_ws(monkeypatch, tmp_path, state)
    try:
        parent = await shim_client.ws_connect("/v1/responses", headers=_PARENT)
        child = await shim_client.ws_connect("/v1/responses", headers=_CHILD)

        await parent.send_json(
            {"type": "response.create", "model": "codex-gpt-5-5", "input": _user("parent task"), "stream": True}
        )
        await recv_until_terminal(parent, 2)
        # The subagent's turn lands after the parent's: it is the session-wide latest snapshot.
        await child.send_json(
            {"type": "response.create", "model": "codex-gpt-5-5", "input": _user("child task"), "stream": True}
        )
        await recv_until_terminal(child, 2)

        # The parent chains on its interrupted (uncached) response: chain break + cache miss.
        await parent.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "previous_response_id": "resp_parent_interrupted",
                "input": _user("proceed"),
                "stream": True,
            }
        )
        await recv_until_terminal(parent, 2)
        await parent.close()
        await child.close()
    finally:
        await shim_client.close()
        await upstream_client.close()

    replayed = json.dumps(state.received_frames[-1]["input"])
    assert "parent task" in replayed
    assert "parent answer" in replayed
    assert "proceed" in replayed
    assert "child task" not in replayed
    assert "child answer" not in replayed
    assert "previous_response_id" not in state.received_frames[-1]


def test_cache_scope_from_headers_carries_session_and_thread():
    scope = cache_scope_from_headers(_PARENT)
    assert scope.session_key == _SESSION
    assert scope.thread_id == "thread-parent"


def test_latest_is_thread_scoped_in_memory_and_after_reload(tmp_path):
    cache = ChatgptConversationCache(tmp_path)
    parent_items = [{"type": "message", "role": "user", "content": "parent"}]
    child_items = [{"type": "message", "role": "user", "content": "child"}]
    cache.put(_SESSION, "resp_parent", parent_items, thread_id="thread-parent")
    cache.put(_SESSION, "resp_child", child_items, thread_id="thread-child")

    assert cache.latest(_SESSION) == child_items
    assert cache.latest(_SESSION, thread_id="thread-parent") == parent_items
    assert cache.latest(_SESSION, thread_id="thread-child") == child_items
    assert cache.latest(_SESSION, thread_id="thread-unknown") is None

    reloaded = ChatgptConversationCache(tmp_path)
    assert reloaded.latest(_SESSION, thread_id="thread-parent") == parent_items
    assert reloaded.latest(_SESSION, thread_id="thread-child") == child_items


def test_latest_thread_scope_skips_untagged_and_covers_memory_only_entries(tmp_path):
    cache = ChatgptConversationCache(tmp_path)
    legacy = [{"type": "message", "role": "user", "content": "legacy"}]
    cache.put(_SESSION, "resp_legacy", legacy)
    assert cache.latest(_SESSION, thread_id="thread-parent") is None
    assert cache.latest(_SESSION) == legacy

    partial = [{"type": "message", "role": "user", "content": "partial"}]
    cache.put(_SESSION, "resp_partial", partial, terminal=False, thread_id="thread-parent")
    assert cache.latest(_SESSION, thread_id="thread-parent") == partial


def test_memory_eviction_forgets_thread_tag_of_memory_only_entries(tmp_path):
    cache = ChatgptConversationCache(tmp_path, max_memory_entries=1)
    cache.put(_SESSION, "resp_a", [{"content": "a"}], terminal=False, thread_id="thread-a")
    cache.put(_SESSION, "resp_b", [{"content": "b"}], terminal=False, thread_id="thread-b")
    assert cache.latest(_SESSION, thread_id="thread-a") is None
    assert cache.latest(_SESSION, thread_id="thread-b") == [{"content": "b"}]


def test_thread_owner_is_read_from_file_head(tmp_path):
    cache = ChatgptConversationCache(tmp_path)
    cache.put(_SESSION, "resp_quoted", [{"content": "x" * 10_000}], thread_id='thread-"q"')
    path = next(tmp_path.rglob("resp_quoted.json"))
    assert path.read_text().startswith('{"version":1,"thread_id":"thread-\\"q\\"","items":')
    reloaded = ChatgptConversationCache(tmp_path)
    assert reloaded.latest(_SESSION, thread_id='thread-"q"') == [{"content": "x" * 10_000}]


def test_unreadable_snapshot_has_no_thread_owner(tmp_path):
    cache = ChatgptConversationCache(tmp_path)
    cache.put(_SESSION, "resp_gone", [{"content": "gone"}], thread_id="thread-parent")
    reloaded = ChatgptConversationCache(tmp_path)
    reloaded.stats()
    next(tmp_path.rglob("resp_gone.json")).unlink()
    assert reloaded.latest(_SESSION, thread_id="thread-parent") is None


def test_underscore_headers_and_prompt_cache_key_fallback():
    scope = cache_scope_from_headers({"session_id": "sess-under", "thread_id": "thr-under"})
    assert scope.session_key == "sess-under"
    assert scope.thread_id == "thr-under"

    fallback = cache_scope_from_headers({}, fallback_key="prompt-key-1")
    assert fallback.session_key == "prompt-key-1"
    assert fallback.thread_id is None


def test_latest_prefers_fresher_memory_partial_over_older_disk_snapshot(tmp_path):
    cache = ChatgptConversationCache(tmp_path)
    older = [{"type": "message", "role": "user", "content": "turn 1"}]
    partial = [{"type": "message", "role": "user", "content": "turn 2 interrupted"}]
    cache.put(_SESSION, "resp_1", older, terminal=True, thread_id="thread-parent")
    cache.put(_SESSION, "resp_2", partial, terminal=False, thread_id="thread-parent")
    assert cache.latest(_SESSION, thread_id="thread-parent") == partial


@pytest.mark.asyncio
async def test_unscoped_http_invalidation_does_not_nuke_unrelated_ws_threads(tmp_path):
    from unittest.mock import MagicMock
    from codex_shim.server import ShimServer
    from codex_shim.ws_passthrough import CHATGPT_WS_URL, WsPassthroughSession

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim = ShimServer(settings)

    root_lane = WsPassthroughSession(client_session=MagicMock(), client_ws=MagicMock())
    root_lane.note_thread_id("thread-root")
    root_lane.note_session_key("sess-root")
    root_lane.note_chained_response(CHATGPT_WS_URL, "resp_root_1")

    dot_lane = WsPassthroughSession(client_session=MagicMock(), client_ws=MagicMock())
    dot_lane.note_thread_id("thread-dot")
    dot_lane.note_session_key("sess-dot")
    dot_lane.note_chained_response(CHATGPT_WS_URL, "resp_dot_1")

    shim._register_ws_passthrough(root_lane)
    shim._register_ws_passthrough(dot_lane)

    # Unscoped HTTP request (e.g. Dot side-call without headers) must not wipe active chains.
    await shim._invalidate_chatgpt_ws_native_chains(thread_id=None, session_key="_unscoped")
    assert root_lane.last_upstream_chained_response_id(CHATGPT_WS_URL) == "resp_root_1"
    assert dot_lane.last_upstream_chained_response_id(CHATGPT_WS_URL) == "resp_dot_1"

    # Session-scoped invalidation only touches the matching session.
    await shim._invalidate_chatgpt_ws_native_chains(thread_id=None, session_key="sess-dot")
    assert root_lane.last_upstream_chained_response_id(CHATGPT_WS_URL) == "resp_root_1"
    assert dot_lane.last_upstream_chained_response_id(CHATGPT_WS_URL) is None


def test_cache_helpers_byte_limits_prune_and_metadata_headers(monkeypatch, tmp_path):
    from codex_shim.chatgpt_conversation_cache import (
        configured_max_memory_entries,
        max_cache_bytes,
        parse_cache_byte_limit,
        sanitize_path_segment,
        thread_id_from_headers,
    )

    assert parse_cache_byte_limit("") is None
    assert parse_cache_byte_limit("512") == 512
    assert parse_cache_byte_limit("2k") == 2048
    assert parse_cache_byte_limit("3m") == 3 * 1024**2
    assert parse_cache_byte_limit("1g") == 1024**3

    monkeypatch.setenv("CODEX_SHIM_CHATGPT_CACHE_MAX_BYTES", "16k")
    assert max_cache_bytes() == 16 * 1024
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_CACHE_MAX_MEMORY_ENTRIES", "bad")
    assert configured_max_memory_entries() == 1024
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_CACHE_MAX_MEMORY_ENTRIES", "42")
    assert configured_max_memory_entries() == 42

    assert len(sanitize_path_segment("a" * 300)) <= 200
    assert len(sanitize_path_segment("...")) == 32

    assert thread_id_from_headers({"x-codex-turn-metadata": '{"thread_id":"thr-meta"}'}) == "thr-meta"
    assert thread_id_from_headers({"x-codex-turn-metadata": "{bad"}) is None
    assert thread_id_from_headers({"x-codex-window-id": "thr-win:2"}) == "thr-win"

    cache = ChatgptConversationCache(tmp_path)
    cache.put(_SESSION, "resp_big_1", [{"text": "x" * 2000}], thread_id="t1")
    cache.put(_SESSION, "resp_big_2", [{"text": "y" * 2000}], thread_id="t2")
    assert cache.stats()["file_count"] == 2
    pruned = cache.prune_until(100)
    assert pruned["file_count"] == 0
    assert pruned["total_bytes"] == 0
