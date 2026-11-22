"""Partial (non-completed) responses live in memory so a continuation chained on them HITs.

Codex interrupts an in-flight response to deliver a subagent message, gets
``response.incomplete``, then sends its next request with
``previous_response_id`` = the interrupted id and only the new item as input.
The shim must replay the parent's history plus the partial output, not fall
back to some other snapshot, and must never persist the partial to disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from codex_shim.chatgpt_conversation_cache import ChatgptConversationCache
from codex_shim.server import ShimServer
from ws_test_support import (
    MockUpstreamWsState,
    install_chatgpt_auth,
    recv_until_terminal,
    start_mock_upstream_ws,
)

_SESSION = "sess-partial"
_PARENT = {"session-id": _SESSION, "thread-id": "thread-parent"}
_CHILD = {"session-id": _SESSION, "thread-id": "thread-child"}
_MODEL = "codex-gpt-5-5"


def _assistant(resp_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": f"msg_{resp_id}",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _turn(resp_id: str, items: list[dict[str, Any]], *, terminal: str = "response.completed") -> list[dict[str, Any]]:
    status = "completed" if terminal == "response.completed" else "incomplete"
    return [
        {"type": "response.created", "response": {"id": resp_id, "model": "gpt-5.5"}},
        *({"type": "response.output_item.done", "response": {"id": resp_id}, "item": item} for item in items),
        {"type": terminal, "response": {"id": resp_id, "model": "gpt-5.5", "status": status}},
    ]


def _user(text: str) -> list[dict[str, Any]]:
    return [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}]


def _create(input_items: list[dict[str, Any]], previous_response_id: str | None = None) -> dict[str, Any]:
    frame: dict[str, Any] = {"type": "response.create", "model": _MODEL, "input": input_items, "stream": True}
    if previous_response_id:
        frame["previous_response_id"] = previous_response_id
    return frame


async def _start_shim(monkeypatch, tmp_path: Path, state: MockUpstreamWsState) -> tuple[ShimServer, TestClient, TestClient]:
    _, upstream_client = await start_mock_upstream_ws(state)
    url = str(upstream_client.make_url("/v1/responses")).replace("http://", "ws://", 1)
    monkeypatch.setattr("codex_shim.ws_passthrough.CHATGPT_WS_URL", url)
    monkeypatch.setattr("codex_shim.server.CHATGPT_WS_URL", url)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    server = ShimServer(settings)
    shim_client = TestClient(TestServer(server.app()))
    await shim_client.start_server()
    return server, shim_client, upstream_client


def _disk_ids(tmp_path: Path) -> set[str]:
    return {path.stem for path in (tmp_path / "chatgpt-conversations").rglob("*.json")}


@pytest.mark.asyncio
async def test_interrupted_parent_continuation_hits_partial_snapshot(monkeypatch, tmp_path, capsys):
    install_chatgpt_auth(monkeypatch, tmp_path)
    tool_call = {
        "type": "function_call",
        "id": "fc_partial",
        "call_id": "call_partial",
        "name": "exec_command",
        "arguments": "{}",
    }
    state = MockUpstreamWsState(
        response_sequences=[
            _turn("resp_p1", [_assistant("resp_p1", "parent answer")]),
            _turn("resp_p2", [_assistant("resp_p2", "partial thought"), tool_call], terminal="response.incomplete"),
            _turn("resp_c1", [_assistant("resp_c1", "child answer")]),
            _turn("resp_p3", [_assistant("resp_p3", "resumed")]),
        ]
    )
    server, shim_client, upstream_client = await _start_shim(monkeypatch, tmp_path, state)
    try:
        parent = await shim_client.ws_connect("/v1/responses", headers=_PARENT)
        child = await shim_client.ws_connect("/v1/responses", headers=_CHILD)
        await parent.send_json(_create(_user("parent task")))
        await recv_until_terminal(parent, 2)
        await parent.send_json(_create(_user("keep going"), "resp_p1"))
        events = await recv_until_terminal(parent, 2)
        assert events[-1]["type"] == "response.incomplete"
        # The subagent finishes after the interrupt: session-wide it is the newest snapshot.
        await child.send_json(_create(_user("child task")))
        await recv_until_terminal(child, 2)

        cache = server._chatgpt_conversation_cache
        assert "resp_p2" not in _disk_ids(tmp_path)
        partial = cache.get(_SESSION, "resp_p2")
        assert partial is not None
        assert json.dumps(partial).count("partial thought") == 1

        await parent.send_json(_create(_user("proceed"), "resp_p2"))
        await recv_until_terminal(parent, 2)
        await parent.close()
        await child.close()
    finally:
        await shim_client.close()
        await upstream_client.close()

    out = capsys.readouterr().out
    assert "partial snapshot (memory-only) response_id=resp_p2" in out
    assert "MISS" not in out

    frame = state.received_frames[-1]
    assert "previous_response_id" not in frame
    replayed = frame["input"]
    text = json.dumps(replayed)
    for expected in ("parent task", "parent answer", "keep going", "partial thought", "proceed"):
        assert expected in text
    assert "child" not in text
    call_index = next(i for i, item in enumerate(replayed) if item.get("call_id") == "call_partial" and item["type"] == "function_call")
    assert replayed[call_index + 1]["type"] == "function_call_output"
    assert replayed[call_index + 1]["call_id"] == "call_partial"

    # The completed continuation is flushed and carries the partial history forward.
    assert {"resp_p1", "resp_c1", "resp_p3"} <= _disk_ids(tmp_path)
    assert "resp_p2" not in _disk_ids(tmp_path)
    persisted = ChatgptConversationCache(tmp_path / "chatgpt-conversations").get(_SESSION, "resp_p3")
    assert persisted is not None
    assert "partial thought" in json.dumps(persisted)
    assert "resumed" in json.dumps(persisted)


@pytest.mark.asyncio
async def test_interrupted_response_does_not_advance_native_chain(monkeypatch, tmp_path, capsys):
    install_chatgpt_auth(monkeypatch, tmp_path)
    state = MockUpstreamWsState(
        response_sequences=[
            _turn("resp_a", [_assistant("resp_a", "a")]),
            _turn("resp_b", [_assistant("resp_b", "b")], terminal="response.incomplete"),
            _turn("resp_c", [_assistant("resp_c", "c")]),
        ]
    )
    _, shim_client, upstream_client = await _start_shim(monkeypatch, tmp_path, state)
    try:
        ws = await shim_client.ws_connect("/v1/responses", headers=_PARENT)
        await ws.send_json(_create(_user("one")))
        await recv_until_terminal(ws, 2)
        await ws.send_json(_create(_user("two"), "resp_a"))
        await recv_until_terminal(ws, 2)
        await ws.send_json(_create(_user("three"), "resp_b"))
        await recv_until_terminal(ws, 2)
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()

    out = capsys.readouterr().out
    assert out.count("native passthrough (reused upstream connection)") == 1
    assert "expanding continuation reason=chain_break" in out
    assert state.received_frames[1]["previous_response_id"] == "resp_a"
    assert "previous_response_id" not in state.received_frames[2]


def test_partial_snapshots_are_memory_only_and_bounded(tmp_path):
    cache = ChatgptConversationCache(tmp_path, max_memory_entries=2)
    for index in range(3):
        cache.put(_SESSION, f"resp_partial_{index}", [{"content": index}], terminal=False, thread_id="thread-parent")
    assert not list(tmp_path.rglob("*.json"))
    assert cache.get(_SESSION, "resp_partial_0") is None
    assert cache.get(_SESSION, "resp_partial_2") == [{"content": 2}]
    assert cache.stats()["read_cache_entries"] == 2

    cache.put(_SESSION, "resp_done", [{"content": "done"}], terminal=True, thread_id="thread-parent")
    assert {path.stem for path in tmp_path.rglob("*.json")} == {"resp_done"}
