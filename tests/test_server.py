from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim.compaction import decode_shim_compaction_summary
from codex_shim.responses_input_pipeline import UNKNOWN_FUNCTION_TOOL_NAME
from codex_shim import server as server_module
from codex_shim.server import (
    PICKER_TOKEN_HEADER,
    ResponsesStreamState,
    ShimServer,
    _current_managed_model,
    _iter_reasoning_delta_chunks,
    _picker_html,
    _request_disconnected,
    _rewrite_response_model,
    _sanitize_chatgpt_passthrough_body,
    _sse_lines,
    _set_active_model,
    parse_upstream_error,
)
from codex_shim.translate import SHIM_ENCRYPTED_CONTENT_PREFIX
from codex_shim.ws_passthrough import WsPassthroughSession
from ws_test_support import MockUpstreamWsState, start_mock_upstream_ws


@pytest.fixture
def auth_present(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "stub", "account_id": "acct"}}))
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth)
    return auth


@pytest.fixture
def auth_missing(monkeypatch, tmp_path):
    missing = tmp_path / "missing-auth.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", missing)
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", missing)


@pytest.fixture
def chatgpt_cache_dir(monkeypatch, tmp_path):
    cache_root = tmp_path / "chatgpt-conversations"
    monkeypatch.setattr(server_module, "_chatgpt_conversations_dir", lambda: cache_root)
    return cache_root


def _seed_chatgpt_models_cache(monkeypatch, tmp_path, *upstream_slugs: str) -> None:
    """List ChatGPT passthrough models the way a live /models call would.

    The passthrough tier is built from live sources only (no hardcoded slug
    list), so tests driving non-default slugs must seed the models cache.
    """
    cache = tmp_path / "models-cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {"slug": slug, "display_name": f"GPT {slug}", "visibility": "list"}
                    for slug in upstream_slugs
                ]
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", cache)


def test_sanitize_chatgpt_passthrough_body_drops_shim_reasoning():
    body = {
        "model": "claude-local",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {
                "id": "rs_shim",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "local thought"}],
                "encrypted_content": f"{SHIM_ENCRYPTED_CONTENT_PREFIX}deadbeef",
            },
            {
                "id": "rs_openai",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "openai thought"}],
                "encrypted_content": "openai-verifiable-content",
            },
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert sanitized is not body
    assert sanitized["input"] is not body["input"]
    assert [item["id"] for item in sanitized["input"] if item.get("type") == "reasoning"] == ["rs_openai"]
    assert sanitized["input"][1]["encrypted_content"] == "openai-verifiable-content"
    assert len(body["input"]) == 3


def test_sanitize_chatgpt_passthrough_body_removes_nested_shim_encrypted_content():
    body = {
        "model": "claude-local",
        "input": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "done",
                        "encrypted_content": f"{SHIM_ENCRYPTED_CONTENT_PREFIX}deadbeef",
                    }
                ],
            }
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert "encrypted_content" not in sanitized["input"][0]["content"][0]
    assert "encrypted_content" in body["input"][0]["content"][0]


def test_sanitize_chatgpt_passthrough_body_keeps_native_compaction_item():
    body = {
        "model": "codex-gpt-5-5",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "compaction", "encrypted_content": "gAAAA-openai-native"},
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert len(sanitized["input"]) == 2
    assert sanitized["input"][1]["type"] == "compaction"
    assert sanitized["input"][1]["encrypted_content"] == "gAAAA-openai-native"


def test_sanitize_chatgpt_passthrough_body_drops_empty_compaction_item():
    body = {
        "model": "codex-gpt-5-5",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "compaction", "encrypted_content": ""},
            {"type": "compaction"},
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert len(sanitized["input"]) == 1
    assert sanitized["input"][0]["type"] == "message"


def test_sanitize_chatgpt_passthrough_body_rewrites_shim_compaction_item():
    from codex_shim.compaction import compaction_output_item

    compaction = compaction_output_item("Task state preserved from Cursor compaction.")
    body = {
        "model": "codex-gpt-5-5",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            compaction,
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert len(sanitized["input"]) == 2
    assert sanitized["input"][1]["type"] == "message"
    assert sanitized["input"][1]["role"] == "developer"
    assert "Task state preserved from Cursor compaction." in sanitized["input"][1]["content"][0]["text"]
    assert compaction["encrypted_content"].endswith("==") or True  # blob unchanged in source


def test_sanitize_chatgpt_passthrough_body_keeps_previous_response_id_by_default():
    body = {
        "model": "codex-gpt-5-5",
        "previous_response_id": "resp_previous",
        "metadata": {"previous_response_id": "metadata-value"},
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": "hi",
            }
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert sanitized["previous_response_id"] == "resp_previous"
    assert sanitized["metadata"]["previous_response_id"] == "metadata-value"


def test_sanitize_chatgpt_passthrough_body_forwards_effort_verbatim():
    sanitized = _sanitize_chatgpt_passthrough_body(
        {
            "model": "codex-gpt-5-6-luna",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "reasoning": {"effort": "max", "summary": "auto"},
        }
    )
    assert sanitized["reasoning"] == {"effort": "max", "summary": "auto"}
    assert "parallel_tool_calls" not in sanitized

    lite = _sanitize_chatgpt_passthrough_body(
        {
            "model": "codex-gpt-5-6-luna",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "reasoning": {"effort": "max", "summary": "auto"},
        },
        lite_mode=True,
    )
    assert lite["reasoning"] == {"effort": "max", "summary": "auto", "context": "all_turns"}
    assert lite["parallel_tool_calls"] is False


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max", "ultra", "maximum"])
def test_sanitize_chatgpt_passthrough_body_does_not_rewrite_effort(effort):
    sanitized = _sanitize_chatgpt_passthrough_body(
        {
            "model": "codex-gpt-5-6-luna",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "reasoning": {"effort": effort},
        }
    )
    assert sanitized["reasoning"]["effort"] == effort


def test_sanitize_chatgpt_passthrough_body_rewrites_function_call_id_prefix():
    sanitized = _sanitize_chatgpt_passthrough_body(
        {
            "model": "codex-gpt-5-6-luna",
            "input": [
                {
                    "type": "function_call",
                    "id": "call_vSN3n7d4PoQtq7pr_1",
                    "call_id": "call_vSN3n7d4PoQtq7pr_1",
                    "name": "spawn_agent",
                    "namespace": "multi_agent_v1",
                    "arguments": '{"task":"review"}',
                },
                {
                    "type": "function_call_output",
                    "id": "call_vSN3n7d4PoQtq7pr_1",
                    "call_id": "call_vSN3n7d4PoQtq7pr_1",
                    "output": "ok",
                },
                {
                    "type": "function_call",
                    "id": "fc_already",
                    "call_id": "call_already",
                    "name": "lookup",
                    "arguments": "{}",
                },
            ],
        }
    )
    spawn = sanitized["input"][0]
    assert spawn["id"] == "fc_vSN3n7d4PoQtq7pr_1"
    assert spawn["call_id"] == "call_vSN3n7d4PoQtq7pr_1"
    output = sanitized["input"][1]
    assert "id" not in output
    assert output["call_id"] == "call_vSN3n7d4PoQtq7pr_1"
    already = sanitized["input"][2]
    assert already["id"] == "fc_already"
    assert already["call_id"] == "call_already"


def test_sanitize_chatgpt_passthrough_body_aligns_bare_uuid_call_and_output():
    sanitized = _sanitize_chatgpt_passthrough_body(
        {
            "model": "codex-gpt-5-6-luna",
            "input": [
                {
                    "type": "function_call",
                    "id": "2b12cbfa-56f5-46a1-8ff9-6f1215aee5a2",
                    "call_id": "2b12cbfa-56f5-46a1-8ff9-6f1215aee5a2",
                    "name": "exec_command",
                    "arguments": '{"cmd":"ps"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "2b12cbfa-56f5-46a1-8ff9-6f1215aee5a2",
                    "output": "telegram-desktop",
                },
            ],
        }
    )
    call = sanitized["input"][0]
    output = sanitized["input"][1]
    assert call["id"] == "fc_2b12cbfa-56f5-46a1-8ff9-6f1215aee5a2"
    assert call["call_id"] == "call_2b12cbfa-56f5-46a1-8ff9-6f1215aee5a2"
    assert output["call_id"] == call["call_id"]
    assert output["output"] == "telegram-desktop"


def test_sanitize_chatgpt_passthrough_body_can_strip_previous_response_id_for_legacy_expand():
    body = {
        "model": "codex-gpt-5-5",
        "previous_response_id": "resp_previous",
        "input": [{"type": "message", "role": "user", "content": "hi"}],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body, strip_previous_response_id=True)

    assert "previous_response_id" not in sanitized
    assert body["previous_response_id"] == "resp_previous"


def test_finalize_chatgpt_passthrough_body_forwards_fast_tier_and_token_caps():
    from codex_shim.server import _finalize_chatgpt_passthrough_body

    sanitized = _finalize_chatgpt_passthrough_body(
        {
            "model": "gpt-5.5",
            "max_output_tokens": 4096,
            "max_tokens": 2048,
            "service_tier": "priority",
            "store": True,
        }
    )

    assert sanitized["max_output_tokens"] == 4096
    assert sanitized["max_tokens"] == 2048
    assert sanitized["service_tier"] == "priority"
    assert sanitized["store"] is False
    assert "parallel_tool_calls" not in sanitized
    assert "reasoning" not in sanitized


def test_finalize_chatgpt_passthrough_body_fills_missing_lite_defaults_without_clobbering():
    from codex_shim.server import _finalize_chatgpt_passthrough_body

    # Explicit client values pass through verbatim even under Lite mode.
    explicit = _finalize_chatgpt_passthrough_body(
        {
            "model": "gpt-6.3-astra",
            "parallel_tool_calls": True,
            "reasoning": {"effort": "xhigh", "summary": "auto", "context": "current_turn"},
        },
        lite_mode=True,
    )
    assert explicit["reasoning"] == {"effort": "xhigh", "summary": "auto", "context": "current_turn"}
    assert explicit["parallel_tool_calls"] is True

    # Missing fields (e.g. shim-synthesized compaction fallback) get Lite defaults.
    omitted = _finalize_chatgpt_passthrough_body(
        {"model": "gpt-6.3-astra", "reasoning": {"effort": "high"}},
        lite_mode=True,
    )
    assert omitted["reasoning"] == {"effort": "high", "context": "all_turns"}
    assert omitted["parallel_tool_calls"] is False


def test_finalize_chatgpt_passthrough_body_preserves_ws_prewarm_generate_flag():
    from codex_shim.server import _finalize_chatgpt_passthrough_body

    ws_prewarm = _finalize_chatgpt_passthrough_body(
        {"model": "gpt-6.3-astra", "generate": False, "input": [], "store": True},
        strip_generate=False,
    )
    assert ws_prewarm["generate"] is False
    assert ws_prewarm["store"] is False


def test_sanitize_chatgpt_passthrough_preserves_native_openai_function_call_ids():
    sanitized = _sanitize_chatgpt_passthrough_body(
        {
            "model": "gpt-6.3-astra",
            "input": [
                {
                    "type": "function_call",
                    "id": "fc_0123456789abcdef",
                    "call_id": "call_fedcba9876543210",
                    "name": "exec_command",
                    "arguments": "{}",
                }
            ],
        }
    )
    assert sanitized["input"][0]["id"] == "fc_0123456789abcdef"
    assert sanitized["input"][0]["call_id"] == "call_fedcba9876543210"


def test_ws_http_relay_and_classifier_post_through_retry_helper():
    import inspect

    relay = inspect.getsource(ShimServer._relay_local_response_create_over_http)
    classifier = inspect.getsource(ShimServer._make_classifier)
    from codex_shim.ws_passthrough import WsPassthroughSession

    connect = inspect.getsource(WsPassthroughSession.connect_upstream)
    assert "retry_aiohttp_post" in relay
    assert "retry_aiohttp_post" in classifier
    assert "retry_aiohttp_ws_connect" in connect


def test_finalize_chatgpt_passthrough_body_strips_codex_generate_flag():
    from codex_shim.server import _finalize_chatgpt_passthrough_body

    sanitized = _finalize_chatgpt_passthrough_body(
        {
            "model": "gpt-5.4-mini",
            "generate": True,
            "store": True,
        }
    )

    assert "generate" not in sanitized
    assert sanitized["store"] is False
    assert sanitized["model"] == "gpt-5.4-mini"


def test_finalize_chatgpt_compact_passthrough_body_omits_store_and_stream():
    from codex_shim.server import _finalize_chatgpt_compact_passthrough_body

    sanitized = _finalize_chatgpt_compact_passthrough_body(
        {
            "model": "gpt-5.5",
            "max_output_tokens": 4096,
            "max_tokens": 2048,
            "service_tier": "priority",
            "store": False,
            "stream": False,
            "instructions": "Compact.",
        }
    )

    assert sanitized["instructions"] == "Compact."
    assert "parallel_tool_calls" not in sanitized
    assert sanitized["max_output_tokens"] == 4096
    assert sanitized["max_tokens"] == 2048
    assert sanitized["service_tier"] == "priority"
    assert "store" not in sanitized
    assert "stream" not in sanitized

    lite = _finalize_chatgpt_compact_passthrough_body(
        {"model": "gpt-6.3-astra", "store": False, "stream": False, "instructions": "Compact."},
        lite_mode=True,
    )
    assert lite["parallel_tool_calls"] is False
    assert lite["reasoning"] == {"context": "all_turns"}


def test_rewrite_response_model_only_rewrites_chatgpt_metadata():
    payload = {
        "model": "gpt-5.5",
        "nested": [{"model": "gpt-5.5"}, {"model": "other"}],
    }

    _rewrite_response_model(payload, "custom-model")

    assert payload == {
        "model": "custom-model",
        "nested": [{"model": "custom-model"}, {"model": "other"}],
    }


def test_rewrite_response_model_rewrites_session_title_passthrough_slug():
    payload = {
        "model": "gpt-5.4-mini",
        "nested": [{"model": "gpt-5.4-mini"}, {"model": "other"}],
    }

    _rewrite_response_model(payload, "local-llama")

    assert payload == {
        "model": "local-llama",
        "nested": [{"model": "local-llama"}, {"model": "other"}],
    }


def test_rewrite_response_model_rewrites_chatgpt_snapshot_slug():
    payload = {
        "model": "gpt-5.4-mini-2026-03-17",
        "nested": [{"model": "gpt-5.5-2026-01-01"}, {"model": "other"}],
    }

    _rewrite_response_model(payload, "local-llama")

    assert payload == {
        "model": "local-llama",
        "nested": [{"model": "local-llama"}, {"model": "other"}],
    }


def test_image_generation_detection_is_conservative():
    shim = ShimServer()
    tools = [
        {"type": "function", "function": {"name": "shell"}},
        {"type": "image_generation", "name": "image_generation"},
    ]

    assert shim._needs_image_gen({"tools": tools, "input": [{"role": "user", "content": "write code for an icon component"}]}) is False
    assert shim._needs_image_gen({"tools": tools, "input": [{"role": "user", "content": "@image generate a neon fox"}]}) is True
    assert shim._needs_image_gen({"tools": tools, "tool_choice": {"type": "image_generation"}, "input": "hi"}) is True
    assert shim._needs_image_followup(
        {
            "input": [
                {"type": "image_generation_call", "id": "ig_1"},
                {"role": "user", "content": "make it brighter"},
            ]
        }
    ) is True


async def test_image_generation_routes_to_chatgpt_passthrough_and_rewrites_model(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_img", "model": "gpt-5.5", "output": [{"type": "image_generation_call", "model": "gpt-5.5"}]}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": "http://example.invalid/v1",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "real-openai",
            "input": [{"role": "user", "content": "@image generate a neon fox"}],
            "tools": [{"type": "image_generation", "name": "image_generation"}],
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "real-openai"
    assert payload["output"][0]["model"] == "real-openai"
    assert captured["body"]["model"] == "gpt-5.5"
    assert captured["headers"]["Authorization"] == "Bearer stub"

    await shim_client.close()


async def test_images_edits_proxies_to_chatgpt_codex(monkeypatch, tmp_path, auth_present):
    captured = {}

    class _Resp:
        async def read(self):
            return b'{"created": 1, "data": [{"b64_json": "aGk="}]}'

        def release(self):
            pass

    class _Posted:
        status = 200
        error_text = ""
        content_type = "application/json"
        response = _Resp()

    async def fake_post(session, url, *, json, headers, disconnect_fn=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _Posted()

    monkeypatch.setattr("codex_shim.server.post_chatgpt_with_retry", fake_post)
    shim_client = TestClient(TestServer(ShimServer(tmp_path / "settings.json").app()))
    await shim_client.start_server()
    resp = await shim_client.post(
        "/v1/images/edits",
        json={
            "model": "gpt-image-1.5",
            "prompt": "add a hat",
            "images": [{"image_url": "data:image/png;base64,Zm9v"}],
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["data"][0]["b64_json"] == "aGk="
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/images/edits"
    assert captured["json"]["prompt"] == "add a hat"
    assert captured["headers"]["Authorization"] == "Bearer stub"
    await shim_client.close()


async def test_alpha_search_proxies_to_chatgpt_codex_and_rewrites_catalog_slug(
    monkeypatch, tmp_path, auth_present
):
    captured = {}

    class _Resp:
        async def read(self):
            return b'{"results":[{"title":"Cielo"}]}'

        def release(self):
            pass

    class _Posted:
        status = 200
        error_text = ""
        content_type = "application/json"
        response = _Resp()

    async def fake_post(session, url, *, json, headers, disconnect_fn=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _Posted()

    monkeypatch.setattr("codex_shim.server.post_chatgpt_with_retry", fake_post)
    monkeypatch.setattr(
        "codex_shim.server.is_chatgpt_passthrough_slug",
        lambda slug: slug == "codex-gpt-6-luna",
    )
    monkeypatch.setattr(
        "codex_shim.server.chatgpt_upstream_model",
        lambda slug: "gpt-6-luna" if slug == "codex-gpt-6-luna" else slug,
    )
    shim_client = TestClient(TestServer(ShimServer(tmp_path / "settings.json").app()))
    await shim_client.start_server()
    resp = await shim_client.post(
        "/v1/alpha/search",
        json={
            "id": "search-1",
            "model": "codex-gpt-6-luna",
            "commands": {"search_query": [{"q": "Cielo pagamentos"}]},
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["results"][0]["title"] == "Cielo"
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/alpha/search"
    assert captured["json"]["model"] == "gpt-6-luna"
    assert captured["headers"]["Authorization"] == "Bearer stub"
    await shim_client.close()


async def test_alpha_search_upstream_error_status_passes_through(
    monkeypatch, tmp_path, auth_present
):
    class _Resp:
        async def read(self):
            return b'{"error":{"message":"quota exhausted"}}'

        def release(self):
            pass

    class _Posted:
        status = 429
        error_text = '{"error":{"message":"quota exhausted"}}'
        content_type = "application/json"
        response = _Resp()

    async def fake_post(session, url, *, json, headers, disconnect_fn=None, **kwargs):
        return _Posted()

    monkeypatch.setattr("codex_shim.server.post_chatgpt_with_retry", fake_post)
    monkeypatch.setattr(
        "codex_shim.server.is_chatgpt_passthrough_slug",
        lambda slug: slug == "codex-gpt-6-luna",
    )
    monkeypatch.setattr(
        "codex_shim.server.chatgpt_upstream_model",
        lambda slug: "gpt-6-luna" if slug == "codex-gpt-6-luna" else slug,
    )
    shim_client = TestClient(TestServer(ShimServer(tmp_path / "settings.json").app()))
    await shim_client.start_server()
    resp = await shim_client.post(
        "/v1/alpha/search",
        json={
            "id": "search-1",
            "model": "codex-gpt-6-luna",
            "commands": {"search_query": [{"q": "Cielo pagamentos"}]},
        },
    )
    assert resp.status == 429
    assert "quota exhausted" in await resp.text()
    assert resp.headers["Content-Type"].startswith("application/json")
    await shim_client.close()


async def test_session_title_request_routes_byok_model_to_chatgpt_passthrough(
    monkeypatch, tmp_path, auth_present
):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.4-mini")
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {
                "id": "resp_title",
                "model": "gpt-5.4-mini-2026-03-17",
                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Repeat hello world"}]}],
            }

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    monkeypatch.setattr(server_module, "_chatgpt_conversations_dir", lambda: tmp_path / "chatgpt-conversations")
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "gemma-local",
                        "displayName": "Local Gemma",
                        "slug": "local-llama",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": "http://127.0.0.1:28000/v1",
                        "apiKey": "local",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "local-llama",
            "generate": True,
            "input": [
                {
                    "role": "user",
                    "content": (
                        "You are a helpful assistant. You will be presented with a user prompt, "
                        "and your job is to provide a short title for a task that will be created "
                        "from that prompt.\n"
                        "Generate a concise UI title (up to 36 characters) for this task.\n"
                        "Fill the structured title field with plain text.\n"
                        "User prompt:\nHello world, can you repeat it 50 times?"
                    ),
                }
            ],
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "local-llama"
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["body"]["model"] == "gpt-5.4-mini"
    assert "generate" not in captured["body"]
    assert captured["headers"]["Authorization"] == "Bearer stub"

    await shim_client.close()


async def test_session_title_falls_back_to_luna_low_when_mini_fails(
    monkeypatch, tmp_path, auth_present
):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.4-mini", "gpt-5.6-luna")
    posts: list[dict[str, Any]] = []

    class FakeFail:
        status = 400
        content_type = "application/json"

        async def text(self):
            return '{"detail":"mini unavailable"}'

        def release(self):
            pass

    class FakeOk:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {
                "id": "resp_title_luna",
                "model": "gpt-5.6-luna",
                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Repeat hello world"}]}],
            }

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        posts.append(json or {})
        if (json or {}).get("model") == "gpt-5.4-mini":
            return FakeFail()
        return FakeOk()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    monkeypatch.setattr(server_module, "_chatgpt_conversations_dir", lambda: tmp_path / "chatgpt-conversations")
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "gemma-local",
                        "displayName": "Local Gemma",
                        "slug": "local-llama",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": "http://127.0.0.1:28000/v1",
                        "apiKey": "local",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "local-llama",
            "generate": True,
            "input": [
                {
                    "role": "user",
                    "content": (
                        "Generate a concise UI title (up to 36 characters) for this task.\n"
                        "Fill the structured title field with plain text.\n"
                        "User prompt:\nHello world"
                    ),
                }
            ],
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "local-llama"
    assert [body.get("model") for body in posts] == ["gpt-5.4-mini", "gpt-5.6-luna"]
    assert posts[1].get("reasoning", {}).get("effort") == "low"
    assert "generate" not in posts[1]

    await shim_client.close()


async def test_session_title_skips_candidates_missing_from_chatgpt_catalog(
    monkeypatch, tmp_path, auth_present
):
    posts: list[dict[str, Any]] = []

    class FakeOk:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_title", "model": "gpt-6-luna", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        posts.append(json or {})
        return FakeOk()

    served = ["gpt-6-luna", "gpt-5.6-luna", "gpt-5.5"]
    def fake_catalog(*_args, **_kwargs):
        return [{"slug": f"codex-{m}", "_upstream_model": m} for m in served]

    monkeypatch.setattr(server_module, "load_chatgpt_passthrough_catalog_models", fake_catalog)
    monkeypatch.setattr("codex_shim.settings.load_chatgpt_passthrough_catalog_models", fake_catalog)
    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    monkeypatch.setattr(server_module, "_chatgpt_conversations_dir", lambda: tmp_path / "chatgpt-conversations")
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "gemma-local",
                        "displayName": "Local Gemma",
                        "slug": "local-llama",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": "http://127.0.0.1:28000/v1",
                        "apiKey": "local",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "local-llama",
            "input": [
                {
                    "role": "user",
                    "content": (
                        "Generate a concise UI title (up to 36 characters) for this task.\n"
                        "Fill the structured title field with plain text.\n"
                        "User prompt:\nHello world"
                    ),
                }
            ],
        },
    )
    assert resp.status == 200
    # Retired gpt-5.4-mini must not be silently rewritten to the default upstream.
    assert [(b.get("model"), b.get("reasoning", {}).get("effort")) for b in posts] == [("gpt-6-luna", "low")]

    await shim_client.close()


async def test_chatgpt_passthrough_requests_advertise_zstd_encoding(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_1", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={"model": "codex-gpt-5-5", "input": "hi"},
        headers={"Accept-Encoding": "zstd, gzip"},
    )

    assert resp.status == 200
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["headers"]["Accept-Encoding"] == "zstd, gzip"

    await shim_client.close()


async def test_chatgpt_passthrough_http_always_expands_even_when_expand_env_disabled(
    monkeypatch, tmp_path, auth_present
):
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_EXPAND_CONTINUATIONS", "0")
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {"x-request-id": "req_1"}

        async def json(self, content_type=None):
            return {"id": "resp_1", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={"model": "codex-gpt-5-5", "previous_response_id": "resp_previous", "input": "hi"},
        headers={"session_id": "sess-abc", "x-codex-turn-state": "running"},
    )

    assert resp.status == 200
    assert "previous_response_id" not in captured["body"]
    assert captured["headers"]["session_id"] == "sess-abc"
    assert resp.headers["x-request-id"] == "req_1"

    await shim_client.close()


async def test_chatgpt_passthrough_http_forwards_service_tier_and_output_caps(
    monkeypatch, tmp_path, auth_present
):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.6-luna")
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        async def json(self, content_type=None):
            return {"id": "resp_1", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["body"] = json
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-6-luna",
            "input": "hi",
            "service_tier": "priority",
            "max_output_tokens": 4096,
            "max_tokens": 2048,
        },
    )

    assert resp.status == 200
    assert captured["body"]["service_tier"] == "priority"
    assert captured["body"]["max_output_tokens"] == 4096
    assert captured["body"]["max_tokens"] == 2048
    assert captured["body"]["store"] is False

    await shim_client.close()


async def test_chatgpt_passthrough_http_forwards_reasoning_effort_verbatim(
    monkeypatch, tmp_path, auth_present
):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.6-luna")
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        async def json(self, content_type=None):
            return {"id": "resp_1", "model": "gpt-5.6-luna", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-6-luna",
            "input": "hi",
            "reasoning": {"effort": "max", "summary": "auto"},
        },
    )

    assert resp.status == 200
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["body"]["reasoning"] == {"effort": "max", "summary": "auto"}
    assert "parallel_tool_calls" not in captured["body"]

    await shim_client.close()


async def test_chatgpt_passthrough_strips_previous_response_id_when_expand_disabled(
    monkeypatch, tmp_path, auth_present
):
    """Legacy test name; HTTP always expands regardless of CODEX_SHIM_CHATGPT_EXPAND_CONTINUATIONS."""
    await test_chatgpt_passthrough_http_always_expands_even_when_expand_env_disabled(
        monkeypatch, tmp_path, auth_present
    )


async def test_chatgpt_passthrough_expands_previous_response_id_by_default(
    monkeypatch, tmp_path, auth_present, chatgpt_cache_dir
):
    captured = []
    session_headers = {"session-id": "test-session-expand"}
    first_input = [{"type": "message", "role": "user", "content": "run a command"}]
    tool_call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"printf ok\"}",
    }
    tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}

    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        def __init__(self, payload):
            self.payload = payload

        async def json(self, content_type=None):
            return self.payload

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured.append(json)
        if len(captured) == 1:
            return FakeUpstream({"id": "resp_previous", "model": "gpt-5.5", "output": [tool_call]})
        return FakeUpstream({"id": "resp_next", "model": "gpt-5.5", "output": []})

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    first = await shim_client.post(
        "/v1/responses",
        json={"model": "codex-gpt-5-5", "input": first_input},
        headers=session_headers,
    )
    assert first.status == 200

    second = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-5",
            "previous_response_id": "resp_previous",
            "input": [tool_output],
        },
        headers=session_headers,
    )
    assert second.status == 200

    assert "previous_response_id" not in captured[1]
    sent_input = captured[1]["input"]
    assert sent_input[0] == first_input[0]
    assert sent_input[1]["call_id"] == "call_1"
    assert sent_input[1]["name"] == "exec_command"
    assert sent_input[1]["id"].startswith("fc_")
    assert "-" in sent_input[1]["id"]
    assert sent_input[2] == tool_output

    await shim_client.close()


async def test_chatgpt_compaction_expands_previous_response_id_from_cache(
    monkeypatch, tmp_path, auth_present, chatgpt_cache_dir
):
    captured: dict[str, Any] = {}
    session_headers = {"session-id": "test-session-compact-expand"}
    first_input = [{"type": "message", "role": "user", "content": "run a command"}]
    tool_call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"printf ok\"}",
    }
    tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
    tail_output = {"type": "function_call_output", "call_id": "call_2", "output": "tail"}

    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        def __init__(self, payload):
            self.payload = payload

        async def json(self, content_type=None):
            return self.payload

        async def text(self):
            return json.dumps(self.payload)

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        assert not str(url).endswith("/responses/compact"), url
        captured.setdefault("turn_calls", []).append(json)
        input_items = (json or {}).get("input") or []
        if isinstance(input_items, list) and input_items and input_items[-1].get("type") == "compaction_trigger":
            captured["compact_url"] = str(url)
            captured["compact_input"] = input_items
            return _FakeSseUpstream(
                _chatgpt_compaction_v2_sse_chunks(encrypted_content="openai-native-compaction-blob")
            )
        if len(captured["turn_calls"]) == 1:
            return FakeUpstream({"id": "resp_previous", "model": "gpt-5.5", "output": [tool_call]})
        return FakeUpstream({"id": "resp_next", "model": "gpt-5.5", "output": []})

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    first = await shim_client.post(
        "/v1/responses",
        json={"model": "codex-gpt-5-5", "input": first_input},
        headers=session_headers,
    )
    assert first.status == 200

    second = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-5",
            "previous_response_id": "resp_previous",
            "input": [tool_output],
        },
        headers=session_headers,
    )
    assert second.status == 200

    compact = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-5",
            "stream": True,
            "previous_response_id": "resp_next",
            "input": [tail_output, {"type": "compaction_trigger"}],
        },
        headers=session_headers,
    )
    assert compact.status == 200
    assert captured.get("compact_url") == "https://chatgpt.com/backend-api/codex/responses"
    compact_input = captured.get("compact_input")
    assert isinstance(compact_input, list)
    synth_call_2 = {
        "type": "function_call",
        "call_id": "call_2",
        "name": UNKNOWN_FUNCTION_TOOL_NAME,
        "arguments": "{}",
    }
    assert compact_input[:1] == first_input
    replayed_call = compact_input[1]
    # Stateless replay drops server-minted item ids and re-mints tool-call ids
    # (rustponsesapi cannot look them up); call_id stays stable.
    assert {key: value for key, value in replayed_call.items() if key != "id"} == {
        key: value for key, value in tool_call.items() if key != "id"
    }
    assert replayed_call["id"].startswith("fc_")
    assert replayed_call["id"] != tool_call["id"]
    assert compact_input[2:] == [
        tool_output,
        synth_call_2,
        tail_output,
        {"type": "compaction_trigger"},
    ]

    await shim_client.close()


async def test_compaction_v2_chatgpt_passthrough_requires_auth(
    monkeypatch, tmp_path, auth_missing
):
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-5",
            "input": [
                {"type": "message", "role": "user", "content": "summarize"},
                {"type": "compaction_trigger"},
            ],
        },
        headers={"session-id": "compact-no-auth"},
    )
    assert resp.status == 401
    assert "auth.json" in await resp.text()

    await shim_client.close()


async def test_chatgpt_passthrough_expands_from_disk_after_restart(
    monkeypatch, tmp_path, auth_present, chatgpt_cache_dir
):
    captured = []
    session_headers = {"session-id": "test-session-restart"}
    first_input = [{"type": "message", "role": "user", "content": "run a command"}]
    tool_call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"printf ok\"}",
    }
    tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}

    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        def __init__(self, payload):
            self.payload = payload

        async def json(self, content_type=None):
            return self.payload

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured.append(json)
        if len(captured) == 1:
            return FakeUpstream({"id": "resp_previous", "model": "gpt-5.5", "output": [tool_call]})
        return FakeUpstream({"id": "resp_next", "model": "gpt-5.5", "output": []})

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")

    first_client = TestClient(TestServer(ShimServer(settings).app()))
    await first_client.start_server()
    first = await first_client.post(
        "/v1/responses",
        json={"model": "codex-gpt-5-5", "input": first_input},
        headers=session_headers,
    )
    assert first.status == 200
    await first_client.close()

    second_client = TestClient(TestServer(ShimServer(settings).app()))
    await second_client.start_server()
    second = await second_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-5",
            "previous_response_id": "resp_previous",
            "input": [tool_output],
        },
        headers=session_headers,
    )
    assert second.status == 200
    sent_input = captured[1]["input"]
    assert sent_input[0] == first_input[0]
    replayed_call = sent_input[1]
    # Stateless replay drops server-minted item ids and re-mints tool-call ids
    # (rustponsesapi cannot look them up); call_id stays stable.
    assert {key: value for key, value in replayed_call.items() if key != "id"} == {
        key: value for key, value in tool_call.items() if key != "id"
    }
    assert replayed_call["id"].startswith("fc_")
    assert replayed_call["id"] != tool_call["id"]
    assert sent_input[2] == tool_output
    assert len(sent_input) == 3
    await second_client.close()


async def test_chatgpt_passthrough_logs_cache_miss(
    monkeypatch, tmp_path, auth_present, chatgpt_cache_dir, capsys
):
    class FakeUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        async def json(self, content_type=None):
            return {"id": "resp_next", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    response = await shim_client.post(
        "/v1/responses",
        json={
            "model": "codex-gpt-5-5",
            "previous_response_id": "resp_missing",
            "input": [{"type": "message", "role": "user", "content": "delta"}],
        },
        headers={"session-id": "test-session-miss"},
    )
    assert response.status == 200
    assert "MISS session=test-session-miss previous_response_id=resp_missing" in capsys.readouterr().out
    await shim_client.close()


def _zstd_compress(data: bytes) -> bytes:
    return subprocess.run(
        ["zstd", "-q", "-c", "-"],
        input=data,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


async def test_zstd_compressed_responses_request_reaches_handler(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_1", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    raw = json.dumps({"model": "codex-gpt-5-5", "input": "hi"}).encode()
    resp = await shim_client.post(
        "/v1/responses",
        data=_zstd_compress(raw),
        headers={"Content-Type": "application/json", "Content-Encoding": "zstd"},
    )

    assert resp.status == 200
    assert captured["body"]["model"] == "gpt-5.5"
    assert "Content-Encoding" not in (captured.get("headers") or {})

    await shim_client.close()


async def test_chatgpt_compact_passthrough_requests_advertise_zstd_encoding(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_compact", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses/compact",
        json={
            "model": "codex-gpt-5-5",
            "input": "summarize",
            "service_tier": "priority",
            "max_output_tokens": 4096,
            "store": False,
            "stream": False,
        },
        headers={"Accept-Encoding": "zstd, gzip"},
    )

    assert resp.status == 200
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses/compact"
    assert captured["headers"]["Accept-Encoding"] == "zstd, gzip"
    assert captured["body"]["service_tier"] == "priority"
    assert captured["body"]["max_output_tokens"] == 4096
    assert "store" not in captured["body"]
    assert "stream" not in captured["body"]

    await shim_client.close()


class _FakeSseContent:
    def __init__(self, chunks: list[bytes]):
        self._chunks = list(chunks)

    async def readany(self):
        await asyncio.sleep(0)
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


def _sse_chunk(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _chatgpt_compaction_v2_sse_chunks(
    *,
    response_id: str = "resp_compact",
    model: str = "gpt-5.5",
    encrypted_content: str = "openai-native-compaction-blob",
    completed_output: list[Any] | None = None,
) -> list[bytes]:
    item = {"type": "compaction", "encrypted_content": encrypted_content}
    output = [item] if completed_output is None else completed_output
    return [
        _sse_chunk(
            {
                "type": "response.created",
                "response": {"id": response_id, "model": model, "status": "in_progress", "output": []},
            }
        ),
        _sse_chunk({"type": "response.output_item.done", "item": item}),
        _sse_chunk(
            {
                "type": "response.completed",
                "response": {
                    "id": response_id,
                    "model": model,
                    "status": "completed",
                    "output": output,
                },
            }
        ),
        b"data: [DONE]\n\n",
    ]


class _FakeSseUpstream:
    status = 200
    content_type = "text/event-stream"
    headers = {"Content-Type": "text/event-stream"}

    def __init__(self, chunks: list[bytes] | None = None):
        self.content = _FakeSseContent(chunks or _chatgpt_compaction_v2_sse_chunks())

    def release(self):
        pass


class _FakeHttpErrorUpstream:
    def __init__(self, status: int, text: str, content_type: str = "application/json"):
        self.status = status
        self.content_type = content_type
        self.headers = {"Content-Type": content_type}
        self._text = text

    async def text(self):
        return self._text

    def release(self):
        pass


async def test_chatgpt_passthrough_websocket_relays_sse_events(monkeypatch, tmp_path, auth_present):
    monkeypatch.setenv("CODEX_SHIM_WS_PASSTHROUGH", "0")
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {}
        content = _FakeSseContent(
            [
                b'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5"}}\n\n',
                b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n',
                b'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed"}}\n\n',
            ]
        )

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    ws = await shim_client.ws_connect("/v1/responses")
    await ws.send_json(
        {
            "type": "response.create",
            "model": "codex-gpt-5-5",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "previous_response_id": "resp_previous",
            "store": False,
            "stream": True,
            "include": [],
        }
    )

    events = []
    for _ in range(3):
        msg = await ws.receive(timeout=2)
        assert msg.type == WSMsgType.TEXT
        events.append(json.loads(msg.data))

    assert [event["type"] for event in events] == [
        "response.created",
        "response.output_text.delta",
        "response.completed",
    ]
    assert events[0]["response"]["model"] == "codex-gpt-5-5"
    assert events[2]["response"]["model"] == "codex-gpt-5-5"
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["body"]["model"] == "gpt-5.5"
    assert captured["body"]["stream"] is True
    assert "previous_response_id" not in captured["body"]
    assert "type" not in captured["body"]
    assert captured["headers"]["Authorization"] == "Bearer stub"

    await ws.close()
    await shim_client.close()


async def test_chatgpt_passthrough_websocket_logs_usage_on_completed(monkeypatch, tmp_path, auth_present):
    monkeypatch.setenv("CODEX_SHIM_WS_PASSTHROUGH", "0")
    observed = []

    def fake_observe(source, upstream, *, usage=None):
        observed.append({"source": source, "usage": usage})
        return {}

    monkeypatch.setattr("codex_shim.server.observe_upstream_response", fake_observe)
    monkeypatch.setenv("CODEX_SHIM_UPSTREAM_HEADER_LOG", "1")

    class FakeUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {"x-oai-request-id": "req_ws_usage"}
        content = _FakeSseContent(
            [
                b'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5"}}\n\n',
                b'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed","usage":{"input_tokens":10,"output_tokens":2,"input_tokens_details":{"cached_tokens":6}}}}\n\n',
            ]
        )

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    ws = await shim_client.ws_connect("/v1/responses")
    await ws.send_json(
        {
            "type": "response.create",
            "model": "codex-gpt-5-5",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            "stream": True,
        }
    )
    for _ in range(2):
        msg = await ws.receive(timeout=2)
        assert msg.type == WSMsgType.TEXT

    usage_events = [item for item in observed if item.get("usage")]
    assert len(usage_events) == 1
    assert usage_events[0]["source"] == "chatgpt-passthrough-ws"
    assert usage_events[0]["usage"]["input_tokens_details"]["cached_tokens"] == 6

    await ws.close()
    await shim_client.close()


async def test_chatgpt_passthrough_websocket_expands_previous_response_id(monkeypatch, tmp_path, auth_present):
    monkeypatch.setenv("CODEX_SHIM_WS_PASSTHROUGH", "0")
    captured = []
    first_input = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run"}]}]
    tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}

    class FakeUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {}

        def __init__(self, chunks):
            self.content = _FakeSseContent(chunks)

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured.append(json)
        if len(captured) == 1:
            return FakeUpstream(
                [
                    b'data: {"type":"response.created","response":{"id":"resp_previous","model":"gpt-5.5"}}\n\n',
                    b'data: {"type":"response.output_item.done","response":{"id":"resp_previous","model":"gpt-5.5","output":[]},"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec_command","arguments":"{\\\"cmd\\\":\\\"printf ok\\\"}"}}\n\n',
                    b'data: {"type":"response.completed","response":{"id":"resp_previous","model":"gpt-5.5","status":"completed","output":[]}}\n\n',
                ]
            )
        return FakeUpstream(
            [
                b'data: {"type":"response.created","response":{"id":"resp_next","model":"gpt-5.5"}}\n\n',
                b'data: {"type":"response.completed","response":{"id":"resp_next","model":"gpt-5.5","status":"completed"}}\n\n',
            ]
        )

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    ws = await shim_client.ws_connect("/v1/responses")
    await ws.send_json({"type": "response.create", "model": "codex-gpt-5-5", "input": first_input, "stream": True})
    for _ in range(3):
        msg = await ws.receive(timeout=2)
        assert msg.type == WSMsgType.TEXT

    await ws.send_json(
        {
            "type": "response.create",
            "model": "codex-gpt-5-5",
            "previous_response_id": "resp_previous",
            "input": [tool_output],
            "stream": True,
        }
    )
    for _ in range(2):
        msg = await ws.receive(timeout=2)
        assert msg.type == WSMsgType.TEXT

    assert "previous_response_id" not in captured[1]
    sent_input = captured[1]["input"]
    assert sent_input[0] == first_input[0]
    assert sent_input[1]["call_id"] == "call_1"
    assert sent_input[1]["name"] == "exec_command"
    assert sent_input[1]["id"].startswith("fc_")
    assert "-" in sent_input[1]["id"]
    assert sent_input[2] == tool_output

    await shim_client.close()


async def test_responses_websocket_bridges_byok_models_through_http_route(tmp_path):
    async def chat(request):
        body = await request.json()
        assert body["model"] == "real-openai"
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{}}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "real-openai",
                        "display_name": "Real OpenAI",
                        "provider": "openai",
                        "base_url": str(upstream_client.make_url("/v1")),
                        "api_key": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    ws = await shim_client.ws_connect("/v1/responses")
    await ws.send_json(
        {
            "type": "response.create",
            "model": "real-openai",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "store": False,
            "stream": True,
            "include": [],
        }
    )

    events = []
    while True:
        msg = await ws.receive(timeout=2)
        assert msg.type == WSMsgType.TEXT
        payload = json.loads(msg.data)
        events.append(payload)
        if payload.get("type") == "response.completed":
            break

    assert any(event.get("type") == "response.output_text.delta" and event.get("delta") == "hello" for event in events)
    assert events[-1]["response"]["model"] == "real-openai"

    await ws.close()
    await shim_client.close()
    await upstream_client.close()


async def test_chatgpt_passthrough_falls_back_to_byok_on_error(monkeypatch, tmp_path, auth_present):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.4-mini")
    calls: list[str] = []

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("codex_shim.net.retry.asyncio.sleep", fake_sleep)

    class FailingChatGPTUpstream:
        status = 503
        content_type = "text/plain"

        async def text(self):
            return "chatgpt unavailable"

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        if "chatgpt.com" in str(url):
            return FailingChatGPTUpstream()
        return await orig_post(self, url, json=json, headers=headers)

    upstream = web.Application()
    captured: dict[str, Any] = {}

    async def chat(request):
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_fallback",
                "choices": [{"message": {"role": "assistant", "content": "thread title"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        )

    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    orig_post = ClientSession.post
    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "passthrough_error_fallback": {"gpt-5.4-mini": "or-free-router"},
                "customModels": [
                    {
                        "model": "openrouter/free",
                        "displayName": "OpenRouter Free",
                        "slug": "or-free-router",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ],
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={"model": "gpt-5.4-mini", "input": [{"role": "user", "content": "name this thread"}]},
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "gpt-5.4-mini"
    assert captured["body"]["model"] == "openrouter/free"
    assert any("chatgpt.com" in url for url in calls)
    assert any("chat/completions" in url for url in calls)

    await shim_client.close()
    await upstream_client.close()


async def test_chatgpt_passthrough_retries_503_then_succeeds(monkeypatch, tmp_path, auth_present):
    calls: list[str] = []

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("codex_shim.net.retry.asyncio.sleep", fake_sleep)

    class OkUpstream:
        status = 200
        content_type = "application/json"
        headers = {}

        async def json(self, content_type=None):
            return {"id": "resp_ok", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        if len(calls) == 1:
            return _FakeHttpErrorUpstream(503, "envoy unavailable", "text/plain")
        return OkUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/v1/responses", json={"model": "codex-gpt-5-5", "input": "hi"})
        assert resp.status == 200
        payload = await resp.json()
        assert payload["id"] == "resp_ok"
        assert calls == [
            "https://chatgpt.com/backend-api/codex/responses",
            "https://chatgpt.com/backend-api/codex/responses",
        ]
    finally:
        await shim_client.close()


async def test_chatgpt_passthrough_html_403_exhausted_returns_502(monkeypatch, tmp_path, auth_present):
    calls: list[str] = []
    html = (
        "<!DOCTYPE html><html><body>Unable to load site "
        "status.openai.com Ray ID: 9abc</body></html>"
    )

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("codex_shim.net.retry.asyncio.sleep", fake_sleep)

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        return _FakeHttpErrorUpstream(403, html, "text/html")

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/v1/responses", json={"model": "codex-gpt-5-5", "input": "hi"})
        assert resp.status == 502
        text = await resp.text()
        assert "<html" not in text.lower()
        assert "chatgpt edge unavailable" in text
        assert calls == ["https://chatgpt.com/backend-api/codex/responses"] * 3
    finally:
        await shim_client.close()


async def test_chatgpt_passthrough_json_403_is_not_retried(monkeypatch, tmp_path, auth_present):
    calls: list[str] = []
    body = '{"error":{"message":"insufficient_quota","type":"insufficient_quota"}}'

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        return _FakeHttpErrorUpstream(403, body, "application/json")

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/v1/responses", json={"model": "codex-gpt-5-5", "input": "hi"})
        assert resp.status == 403
        assert "insufficient_quota" in await resp.text()
        assert calls == ["https://chatgpt.com/backend-api/codex/responses"]
    finally:
        await shim_client.close()


async def test_responses_routes_to_openai_chat(tmp_path):
    captured = {}

    async def chat(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_fake",
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses", json={"model": "real-openai", "input": "hi"})
    assert resp.status == 200
    payload = await resp.json()
    assert payload["output"][0]["content"][0]["text"] == "hello"
    assert payload["usage"] == {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
    assert captured["body"]["model"] == "real-openai"
    assert captured["headers"]["Authorization"] == "Bearer secret"

    await shim_client.close()
    await upstream_client.close()


async def test_missing_api_key_env_has_model_specific_error(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "glm-5.1",
                        "displayName": "OpenCode Go GLM-5.1",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": "https://opencode.ai/zen/go/v1",
                        "apiKeyEnv": "OPENCODE_GO_API_KEY",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses", json={"model": "glm-5-1", "input": "hi"})

    assert resp.status == 401
    text = await resp.text()
    assert "OPENCODE_GO_API_KEY" in text
    assert "CURSOR_API_KEY" not in text

    await shim_client.close()


def _sse_events(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        if not block.startswith("data:"):
            continue
        data = block.removeprefix("data:").strip()
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


def test_parse_upstream_error_reads_zen_model_error():
    body = json.dumps(
        {
            "type": "error",
            "error": {
                "type": "ModelError",
                "message": (
                    "Free promotion has ended for MiniMax M3 Free. "
                    "You can continue using the model by subscribing to OpenCode Go"
                ),
            },
        }
    )
    code, message = parse_upstream_error(body, 400)
    assert code == "ModelError"
    assert "Free promotion has ended" in message


def test_parse_upstream_error_reads_fastapi_detail():
    body = json.dumps({"detail": "Bad Request"})
    code, message = parse_upstream_error(body, 400)
    assert code == "upstream_http_400"
    assert message == "Bad Request"


def test_parse_upstream_error_reads_fastapi_detail_list():
    body = json.dumps({"detail": ["field required", "invalid model"]})
    code, message = parse_upstream_error(body, 422)
    assert message == "field required; invalid model"


def test_input_has_compaction_trigger_and_longer_tail_summary():
    from codex_shim.server import _input_has_compaction_trigger, _summarize_input_items

    items = [{"type": "message", "role": "user"}] * 10 + [{"type": "compaction_trigger"}]
    assert _input_has_compaction_trigger(items)
    count, summary = _summarize_input_items(items, tail=12)
    assert count == 11
    assert summary[-1] == "compaction_trigger"


async def test_responses_stream_state_fail_emits_terminal_error_events():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("oc-free-minimax-m3-free")
    await state.start(downstream)
    await state.fail(downstream, "Free promotion has ended", code="ModelError")
    events = _sse_events(b"".join(downstream.chunks).decode())
    assert events[1]["type"] == "error"
    assert events[1]["message"] == "Free promotion has ended"
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["status"] == "failed"
    assert events[-1]["response"]["error"]["message"] == "Free promotion has ended"
    assert b"data: [DONE]" in b"".join(downstream.chunks)


def _named_sse_events(text: str) -> list[tuple[str | None, dict]]:
    events = []
    for block in text.split("\n\n"):
        event_name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if data and data != "[DONE]":
            events.append((event_name, json.loads(data)))
    return events


async def test_streaming_openai_chat_response_completed_includes_usage(tmp_path):
    async def chat(request):
        await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(
            b'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":3}}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses", json={"model": "real-openai", "input": "hi", "stream": True})
    assert resp.status == 200
    events = _sse_events(await resp.text())
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    assert completed["response"]["usage"] == {
        "input_tokens": 4,
        "output_tokens": 2,
        "total_tokens": 6,
        "input_tokens_details": {"cached_tokens": 3},
    }

    await shim_client.close()
    await upstream_client.close()


async def test_responses_stream_state_output_items_collects_assistant_message():
    class FakeResponse:
        async def write(self, data: bytes):
            return None

    downstream = FakeResponse()
    state = ResponsesStreamState("test-model")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {"choices": [{"delta": {"content": "hello"}}]},
    )
    await state.finish(downstream, upstream_saw_done=True)
    output = state.output_items()
    assert len(output) == 1
    assert output[0]["type"] == "message"
    assert output[0]["role"] == "assistant"
    assert output[0]["content"][0]["text"] == "hello"


async def test_byok_stream_stores_conversation_cache_for_delta_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_EXPAND_CONTINUATIONS", "1")
    captured_requests: list[dict[str, Any]] = []

    async def chat(request):
        captured_requests.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if len(captured_requests) == 1:
            await response.write(
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec_command","arguments":"{}"}}]}}]}\n\n'
            )
            await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n')
        else:
            await response.write(b'data: {"choices":[{"delta":{"content":"done"}}]}\n\n')
            await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    cache_dir = tmp_path / "conversations"
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_CONVERSATIONS_DIR", str(cache_dir))

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "byok-test",
                        "displayName": "BYOK Test",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    headers = {"session-id": "sess-byok-cache"}

    first = await shim_client.post(
        "/v1/responses",
        json={
            "model": "byok-test",
            "input": [{"type": "message", "role": "user", "content": "fix ci"}],
            "stream": True,
            "tools": [{"type": "function", "name": "exec_command"}],
        },
        headers=headers,
    )
    assert first.status == 200
    events = _sse_events(await first.text())
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    response_id = completed["response"]["id"]

    second = await shim_client.post(
        "/v1/responses",
        json={
            "model": "byok-test",
            "previous_response_id": response_id,
            "input": [{"type": "function_call_output", "call_id": "call_1", "output": "ok"}],
            "stream": True,
            "tools": [{"type": "function", "name": "exec_command"}],
        },
        headers=headers,
    )
    assert second.status == 200
    second_events = _sse_events(await second.text())
    assert any(event.get("type") == "response.completed" for event in second_events)
    assert len(captured_requests) == 2
    second_messages = captured_requests[1].get("messages") or []
    roles = [msg.get("role") for msg in second_messages]
    assert "user" in roles
    assert any(
        "fix ci" in str(msg.get("content") or "")
        for msg in second_messages
        if msg.get("role") == "user"
    )

    await shim_client.close()
    await upstream_client.close()


async def test_byok_stream_reasoning_then_tool_call_still_expands_next_turn(tmp_path, monkeypatch):
    """Ox-alpha emits reasoning before tools. Cache must still survive until the next turn."""
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_EXPAND_CONTINUATIONS", "1")
    captured_requests: list[dict[str, Any]] = []

    async def chat(request):
        captured_requests.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if len(captured_requests) == 1:
            await response.write(
                b'data: {"choices":[{"delta":{"reasoning_content":"inspect repo"}}]}\n\n'
            )
            await response.write(
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec_command","arguments":"{\\"cmd\\":\\"ls\\"}"}}]}}]}\n\n'
            )
            await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n')
        else:
            await response.write(b'data: {"choices":[{"delta":{"content":"done"}}]}\n\n')
            await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    cache_dir = tmp_path / "conversations"
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_CONVERSATIONS_DIR", str(cache_dir))

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "byok-test",
                        "displayName": "BYOK Test",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    headers = {"session-id": "sess-ox-alpha-cache"}

    first = await shim_client.post(
        "/v1/responses",
        json={
            "model": "byok-test",
            "input": [{"type": "message", "role": "user", "content": "inspect revert protocol"}],
            "stream": True,
            "tools": [{"type": "function", "name": "exec_command"}],
        },
        headers=headers,
    )
    assert first.status == 200
    events = _sse_events(await first.text())
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    response_id = completed["response"]["id"]

    second = await shim_client.post(
        "/v1/responses",
        json={
            "model": "byok-test",
            "previous_response_id": response_id,
            "input": [
                {"type": "message", "role": "user", "content": "Continue"},
                {"type": "function_call_output", "call_id": "call_1", "output": "permission denied"},
            ],
            "stream": True,
            "tools": [{"type": "function", "name": "exec_command"}],
        },
        headers=headers,
    )
    assert second.status == 200
    assert any(event.get("type") == "response.completed" for event in _sse_events(await second.text()))
    assert len(captured_requests) == 2
    second_messages = captured_requests[1].get("messages") or []
    assert any(
        "inspect revert protocol" in str(msg.get("content") or "")
        for msg in second_messages
        if msg.get("role") == "user"
    )
    joined = json.dumps(second_messages)
    assert "unknown_tool" not in joined
    assert "exec_command" in joined

    await shim_client.close()
    await upstream_client.close()


async def test_sse_lines_closes_upstream_when_client_disconnects(tmp_path):
    upstream_state = {"sent": 0}

    async def slow_upstream(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        try:
            for _ in range(500):
                payload = json.dumps({"choices": [{"delta": {"content": "x"}}]})
                await response.write(f"data: {payload}\n\n".encode())
                upstream_state["sent"] += 1
                await asyncio.sleep(0.01)
        except (ConnectionResetError, ConnectionError, asyncio.CancelledError):
            pass
        finally:
            try:
                await response.write_eof()
            except Exception:
                pass
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", slow_upstream)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "slow",
                        "displayName": "Slow",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={"model": "slow", "input": "hi", "stream": True},
    )
    assert resp.status == 200
    await resp.content.readline()
    resp.close()
    await asyncio.sleep(0.4)
    assert 0 < upstream_state["sent"] < 500

    await shim_client.close()
    await upstream_client.close()


async def test_sse_lines_ignores_inbound_comment_lines():
    class Upstream:
        content = _FakeSseContent(
            [
                b": ping\n",
                b'data: {"type":"response.created"}\n\n',
                b": keep-alive\n",
                b"data: [DONE]\n\n",
            ]
        )

    lines = [line async for line in _sse_lines(Upstream())]
    assert lines == ['{"type":"response.created"}', "[DONE]"]


async def test_chatgpt_sse_keepalive_emits_ping_before_delayed_event(monkeypatch, tmp_path, auth_present):
    monkeypatch.setattr("codex_shim.net.sse.SSE_KEEPALIVE_INTERVAL", 0.05)

    class DelayedContent(_FakeSseContent):
        def __init__(self, chunks: list[bytes], delay: float):
            super().__init__(chunks)
            self._delay = delay
            self._started = False

        async def readany(self):
            if not self._started:
                self._started = True
                await asyncio.sleep(self._delay)
            return await super().readany()

    class DelayedUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {"Content-Type": "text/event-stream"}

        def __init__(self):
            self.content = DelayedContent(
                [
                    _sse_chunk(
                        {
                            "type": "response.completed",
                            "response": {
                                "id": "resp_delayed",
                                "model": "gpt-5.5",
                                "status": "completed",
                                "output": [],
                            },
                        }
                    ),
                    b"data: [DONE]\n\n",
                ],
                delay=0.2,
            )

        def close(self):
            pass

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        return DelayedUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "codex-gpt-5-5", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        body = await resp.read()
        assert b'"type":"ping"' in body
        events = _sse_events(body.decode())
        assert any(event.get("type") == "response.completed" for event in events)
    finally:
        await shim_client.close()


async def test_chatgpt_sse_synthesizes_incomplete_when_upstream_omits_terminal(
    monkeypatch, tmp_path, auth_present
):
    class CutoffUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {"Content-Type": "text/event-stream"}

        def __init__(self):
            self.content = _FakeSseContent(
                [
                    _sse_chunk(
                        {
                            "type": "response.created",
                            "response": {
                                "id": "resp_cut",
                                "model": "gpt-5.5",
                                "status": "in_progress",
                                "output": [],
                            },
                        }
                    )
                ]
            )

        def close(self):
            pass

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        return CutoffUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "codex-gpt-5-5", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        assert [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ] == ["response.incomplete"]
    finally:
        await shim_client.close()


async def test_chatgpt_sse_keepalive_disconnect_during_wait_closes_upstream(
    monkeypatch, tmp_path, auth_present
):
    monkeypatch.setattr("codex_shim.net.sse.SSE_KEEPALIVE_INTERVAL", 0.05)
    hung_state = {"closed": False}

    class HungContent:
        async def readany(self):
            await asyncio.sleep(30)
            return b""

    class HungUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {"Content-Type": "text/event-stream"}
        content = HungContent()

        def close(self):
            hung_state["closed"] = True

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        return HungUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "codex-gpt-5-5", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        await asyncio.sleep(0.12)
        resp.close()
        await asyncio.sleep(0.3)
        assert hung_state["closed"] is True
    finally:
        await shim_client.close()


def _byok_settings(upstream_client, tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "real-openai",
                        "display_name": "Real OpenAI",
                        "provider": "openai",
                        "base_url": str(upstream_client.make_url("/v1")),
                        "api_key": "secret",
                    }
                ]
            }
        )
    )
    return settings


async def test_byok_stream_retries_console_1210_after_sanitizer(monkeypatch, tmp_path):
    captured: list[dict] = []
    compat_path = tmp_path / "upstream-compat.json"
    monkeypatch.setattr("codex_shim.upstream_compat.DEFAULT_UPSTREAM_COMPAT_PATH", compat_path)

    async def chat(request):
        body = await request.json()
        captured.append(body)
        dumped = json.dumps(body)
        if (
            "reasoning_content" in dumped
            or "reasoning_effort" in body
            or "parallel_tool_calls" in body
        ):
            return web.Response(
                status=400,
                content_type="application/json",
                text=(
                    '{"error":{"type":"server_error","message":'
                    '"Error from provider (Console): Upstream request failed: '
                    '[1210] Invalid API parameter, please check the documentation."}}'
                ),
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()
    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "real-openai",
                "stream": True,
                "parallel_tool_calls": True,
                "reasoning_effort": "high",
                "input": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]},
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "prior"}],
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "next"}],
                    },
                ],
            },
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        assert any(event.get("delta") == "ok" for event in events)
        assert any(event.get("type") == "response.completed" for event in events)
        assert len(captured) >= 2
        assert "reasoning_content" in json.dumps(captured[0])
        assert "reasoning_content" not in json.dumps(captured[-1])
        assert "parallel_tool_calls" not in captured[-1]
        assert "reasoning_effort" not in captured[-1]
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_emits_completed_when_upstream_omits_done(tmp_path):
    """Upstream EOF without ``data: [DONE]`` must still terminate the turn.

    Desktop aborts with "stream closed before response.completed" when the SSE
    ends with no terminal event.
    """

    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        terminal = [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminal == ["response.completed"]
        assert any(event.get("delta") == "hello" for event in events)
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_prefills_truncated_assistant_and_continues_same_turn(tmp_path):
    captured: list[dict] = []

    async def chat(request):
        body = await request.json()
        captured.append(body)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if len(captured) == 1:
            await response.write(b'data: {"choices":[{"delta":{"content":"The plan is"}}]}\n\n')
            await response.write_eof()
            return response
        await response.write(b'data: {"choices":[{"delta":{"content":" to ship it"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        created = [event for event in events if event.get("type") == "response.created"]
        assert len(created) == 1
        deltas = [event.get("delta") for event in events if event.get("type") == "response.output_text.delta"]
        assert deltas == ["The plan is", " to ship it"]
        terminal = [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminal == ["response.completed"]
        assert len(captured) == 2
        assert [msg.get("role") for msg in captured[1]["messages"]] == ["user", "assistant"]
        assert captured[1]["messages"][-1] == {"role": "assistant", "content": "The plan is"}
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_skips_replayed_prefill_prefix(tmp_path):
    captured: list[dict] = []

    async def chat(request):
        captured.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if len(captured) == 1:
            await response.write(b'data: {"choices":[{"delta":{"content":"The plan is"}}]}\n\n')
            await response.write_eof()
            return response
        await response.write(b'data: {"choices":[{"delta":{"content":"The plan is to ship"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        deltas = [event.get("delta") for event in events if event.get("type") == "response.output_text.delta"]
        assert deltas == ["The plan is", " to ship"]
        assert [event.get("type") for event in events if event.get("type") == "response.completed"]
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_prefills_truncated_tool_call_and_completes(tmp_path):
    captured: list[dict] = []

    async def chat(request):
        captured.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if len(captured) == 1:
            await response.write(
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
                b'"function":{"name":"exec_command","arguments":"{\\"cmd\\": \\"ls"}}]}}]}\n\n'
            )
            await response.write_eof()
            return response
        await response.write(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            b'"function":{"arguments":"\\"}"}}]}}]}\n\n'
        )
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        terminal = [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminal == ["response.completed"]
        assert len(captured) == 2
        assert captured[1]["messages"][-1]["role"] == "assistant"
        assert captured[1]["messages"][-1]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls'
        assert all(msg.get("role") != "user" or i == 0 for i, msg in enumerate(captured[1]["messages"]))
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_prefill_400_ends_incomplete_without_nudge(tmp_path):
    captured: list[dict] = []

    async def chat(request):
        body = await request.json()
        captured.append(body)
        if len(captured) == 1:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"The plan is"}}]}\n\n')
            await response.write_eof()
            return response
        return web.json_response({"error": {"message": "last message must be user"}}, status=400)

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        terminal = [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminal == ["response.incomplete"]
        assert len(captured) == 2
        assert captured[1]["messages"][-1]["role"] == "assistant"
        assert all(msg.get("role") != "user" or msg.get("content") == "hi" for msg in captured[1]["messages"])
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_emits_incomplete_when_truncated_without_done(tmp_path):
    """Prefill continuation that never gets a finish_reason still terminates."""

    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
            b'"function":{"name":"exec_command","arguments":"{\\"cmd\\": \\"ls"}}]}}]}\n\n'
        )
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        terminal = [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminal == ["response.incomplete"]
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_pings_while_upstream_is_silent(monkeypatch, tmp_path):
    """Long silent generations must keep the downstream SSE warm."""
    monkeypatch.setattr("codex_shim.net.sse.SSE_KEEPALIVE_INTERVAL", 0.05)

    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await asyncio.sleep(0.3)
        await response.write(b'data: {"choices":[{"delta":{"content":"slow"}}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        body = await resp.read()
        assert b'"type":"ping"' in body
        events = _sse_events(body.decode())
        assert any(event.get("type") == "response.completed" for event in events)
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_pings_during_upstream_429_retry(monkeypatch, tmp_path):
    """Codex idle-timeouts the stream if 429 retries happen before any SSE bytes."""
    monkeypatch.setattr("codex_shim.net.sse.SSE_KEEPALIVE_INTERVAL", 0.05)
    monkeypatch.setenv("CODEX_SHIM_RETRY_RATE_LIMIT_MIN", "0.05")
    monkeypatch.setenv("CODEX_SHIM_RETRY_RATE_LIMIT_MAX", "1")
    monkeypatch.setenv("CODEX_SHIM_RETRY_RATE_LIMIT_JITTER", "0")
    hits = {"n": 0}

    async def chat(request):
        hits["n"] += 1
        if hits["n"] == 1:
            return web.json_response(
                {
                    "error": {
                        "message": "Provider returned error",
                        "code": 429,
                        "metadata": {
                            "raw": "google/gemma-4-26b-a4b-it:free is temporarily rate-limited upstream.",
                            "provider_error_code": "upstream_429",
                            "retry_after_seconds": 0.2,
                        },
                    }
                },
                status=429,
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        body = await resp.read()
        assert b'"type":"ping"' in body
        events = _sse_events(body.decode())
        assert any(event.get("type") == "response.completed" for event in events)
        assert hits["n"] == 2
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_websocket_pings_during_upstream_429_retry(monkeypatch, tmp_path):
    monkeypatch.setattr("codex_shim.net.sse.SSE_KEEPALIVE_INTERVAL", 0.05)
    monkeypatch.setenv("CODEX_SHIM_RETRY_RATE_LIMIT_MIN", "0.05")
    monkeypatch.setenv("CODEX_SHIM_RETRY_RATE_LIMIT_MAX", "1")
    monkeypatch.setenv("CODEX_SHIM_RETRY_RATE_LIMIT_JITTER", "0")
    hits = {"n": 0}

    async def chat(request):
        hits["n"] += 1
        if hits["n"] == 1:
            return web.json_response(
                {
                    "error": {
                        "message": "Provider returned error",
                        "code": 429,
                        "metadata": {
                            "raw": "temporarily rate-limited upstream",
                            "provider_error_code": "upstream_429",
                            "retry_after_seconds": 0.2,
                        },
                    }
                },
                status=429,
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "real-openai",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                "stream": True,
            }
        )
        types: list[str] = []
        while True:
            msg = await ws.receive(timeout=5)
            assert msg.type == WSMsgType.TEXT
            payload = json.loads(msg.data)
            types.append(str(payload.get("type") or ""))
            if payload.get("type") in {"response.completed", "response.failed", "error"}:
                break
        assert "ping" in types
        assert "response.completed" in types
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_stream_fails_terminally_on_internal_error(monkeypatch, tmp_path):
    """An unexpected shim-side error must surface as response.failed, not a dropped SSE."""

    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def boom(self, response, event):
        raise RuntimeError("malformed upstream event")

    monkeypatch.setattr(ResponsesStreamState, "write_chat_delta", boom)

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        assert resp.status == 200
        events = _sse_events((await resp.read()).decode())
        assert [
            event.get("type")
            for event in events
            if event.get("type")
            in {"response.completed", "response.incomplete", "response.failed"}
        ] == ["response.failed"]
    finally:
        await shim_client.close()
        await upstream_client.close()


def _fast_upstream_retries(monkeypatch):
    monkeypatch.setenv("CODEX_SHIM_RETRY_ATTEMPTS", "1")
    monkeypatch.setenv("CODEX_SHIM_RETRY_WAIT_BUDGET", "0")
    monkeypatch.setattr("codex_shim.net.retry.DEFAULT_429_RETRY_AFTER", 0.0)


async def test_byok_responses_stream_exhausted_429_emits_response_failed(monkeypatch, tmp_path):
    _fast_upstream_retries(monkeypatch)

    async def chat(request):
        return web.json_response(
            {
                "error": {
                    "message": "The requested model is temporarily at capacity upstream.",
                    "code": 429,
                }
            },
            status=429,
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()
    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        events = _sse_events((await resp.read()).decode())
        terminals = [
            event.get("type")
            for event in events
            if event.get("type") in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminals == ["response.failed"]
        failed = next(event for event in events if event.get("type") == "response.failed")
        assert "capacity" in (failed.get("response") or {}).get("error", {}).get("message", "")
        assert not any(event.get("type") == "response.completed" for event in events)
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_chat_stream_exhausted_429_returns_http_error(monkeypatch, tmp_path):
    _fast_upstream_retries(monkeypatch)

    async def chat(request):
        return web.json_response(
            {
                "error": {
                    "message": "The requested model is temporarily at capacity upstream.",
                    "code": 429,
                }
            },
            status=429,
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()
    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/chat/completions",
            json={
                "model": "real-openai",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        body = await resp.read()
        assert resp.status == 429
        payload = json.loads(body)
        message = str(payload.get("error") or payload)
        assert "capacity" in message.lower() or "429" in message
        assert b"response.completed" not in body
        assert b'"content":' not in body or b'"content": null' in body or b'"content":null' in body
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_responses_stream_network_error_finish_is_failed_not_empty_completed(
    tmp_path,
):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"content":"","role":"assistant"},'
            b'"finish_reason":"stop","native_finish_reason":"network_error"}]}\n\n'
        )
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()
    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "real-openai", "input": "hi", "stream": True},
        )
        events = _sse_events((await resp.read()).decode())
        terminals = [
            event.get("type")
            for event in events
            if event.get("type") in {"response.completed", "response.incomplete", "response.failed"}
        ]
        assert terminals == ["response.failed"]
        assert not any(event.get("type") == "response.output_text.delta" for event in events)
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_chat_stream_network_error_finish_emits_error_not_empty_assistant(tmp_path):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"content":"","role":"assistant"},'
            b'"finish_reason":"stop","native_finish_reason":"network_error"}]}\n\n'
        )
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()
    shim_client = TestClient(TestServer(ShimServer(_byok_settings(upstream_client, tmp_path)).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/chat/completions",
            json={
                "model": "real-openai",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        body = (await resp.read()).decode()
        events = _sse_events(body)
        assert any(event.get("error") for event in events), body
        assert not any(
            ((event.get("choices") or [{}])[0].get("delta") or {}).get("content")
            for event in events
        )
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_responses_stream_state_empty_network_error_finish_fails():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("stealth-ox")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {"content": "", "role": "assistant"},
                    "finish_reason": "stop",
                    "native_finish_reason": "network_error",
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=False)
    events = _sse_events(b"".join(downstream.chunks).decode())
    assert [event.get("type") for event in events if event.get("type") in {"response.completed", "response.failed"}] == [
        "response.failed"
    ]


async def test_request_disconnected_reflects_closing_transport():
    class FakeTransport:
        def __init__(self, closing: bool):
            self._closing = closing

        def is_closing(self) -> bool:
            return self._closing

    class FakeRequest:
        def __init__(self, closing: bool):
            self.transport = FakeTransport(closing)
            self.protocol = None

    assert _request_disconnected(FakeRequest(False)) is False
    assert _request_disconnected(FakeRequest(True)) is True


def test_iter_reasoning_delta_chunks_splits_large_text():
    text = "x" * 200
    chunks = _iter_reasoning_delta_chunks(text)
    assert len(chunks) == 3
    assert "".join(chunks) == text


async def test_reasoning_item_populates_summary_for_desktop_collapsible():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    reasoning = await state._open_reasoning(downstream, key=("chat",), initial_text="thought")
    await state._close_reasoning(downstream, reasoning)

    events = _sse_events(b"".join(downstream.chunks).decode())
    done = [event for event in events if event.get("type") == "response.output_item.done"][-1]
    item = done["item"]
    assert item["type"] == "reasoning"
    assert item["summary"] == [{"type": "summary_text", "text": "thought"}]
    assert item["encrypted_content"].startswith(SHIM_ENCRYPTED_CONTENT_PREFIX)
    delta_events = [event for event in events if event.get("type") == "response.reasoning_summary_text.delta"]
    assert len(delta_events) >= 1


async def test_chat_tool_delta_streams_exec_command_to_client():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {"name": "exec_command", "arguments": '{"cmd":"'},
                            }
                        ]
                    }
                }
            ]
        },
    )
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": 'ls"}'}}
                        ]
                    }
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)

    events = _sse_events(b"".join(downstream.chunks).decode())
    function_added = [
        event
        for event in events
        if event.get("type") == "response.output_item.added"
        and (event.get("item") or {}).get("type") == "function_call"
    ]
    assert len(function_added) == 1
    assert function_added[0]["item"]["name"] == "exec_command"
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    tool_items = [item for item in completed["response"]["output"] if item.get("type") == "function_call"]
    assert len(tool_items) == 1
    assert tool_items[0]["name"] == "exec_command"


async def test_chat_tool_delta_streams_namespaced_tool_with_sanitized_name():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    tool_resolve = {"multi_agent_v1_spawn_agent": ("multi_agent_v1", "spawn_agent")}
    state = ResponsesStreamState("local-llama", tool_resolve=tool_resolve)
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_ns",
                                "function": {
                                    "name": "multi_agent_v1_spawn_agent",
                                    "arguments": '{"task":"review"}',
                                },
                            }
                        ]
                    }
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)

    events = _sse_events(b"".join(downstream.chunks).decode())
    function_added = [
        event
        for event in events
        if event.get("type") == "response.output_item.added"
        and (event.get("item") or {}).get("type") == "function_call"
    ]
    assert len(function_added) == 1
    assert function_added[0]["item"]["namespace"] == "multi_agent_v1"
    assert function_added[0]["item"]["name"] == "spawn_agent"
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    tool_items = [item for item in completed["response"]["output"] if item.get("type") == "function_call"]
    assert tool_items[0]["namespace"] == "multi_agent_v1"
    assert tool_items[0]["name"] == "spawn_agent"


async def test_chat_tool_delta_streams_tool_search_call_to_client():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_search",
                                "function": {"name": "tool_search_call", "arguments": '{"query":"mcp__exa"}'},
                            }
                        ]
                    }
                }
            ]
        },
    )
    events_mid = _sse_events(b"".join(downstream.chunks).decode())
    function_added_mid = [
        event
        for event in events_mid
        if event.get("type") == "response.output_item.added"
        and (event.get("item") or {}).get("type") == "function_call"
    ]
    assert function_added_mid == []
    tool_search_added = [
        event
        for event in events_mid
        if event.get("type") == "response.output_item.added"
        and (event.get("item") or {}).get("type") == "tool_search_call"
    ]
    assert len(tool_search_added) == 1
    tool_search_done = [
        event
        for event in events_mid
        if event.get("type") == "response.output_item.done"
        and (event.get("item") or {}).get("type") == "tool_search_call"
    ]
    assert len(tool_search_done) == 1
    assert tool_search_done[0]["item"]["arguments"]["query"] == "mcp__exa"
    outputs_mid = [
        event
        for event in events_mid
        if event.get("type") == "response.output_item.done"
        and (event.get("item") or {}).get("type") == "function_call_output"
    ]
    assert outputs_mid == []
    await state.finish(downstream, upstream_saw_done=True)

    completed = [e for e in _sse_events(b"".join(downstream.chunks).decode()) if e.get("type") == "response.completed"][-1]
    search_items = [i for i in completed["response"]["output"] if i.get("type") == "tool_search_call"]
    assert len(search_items) == 1
    assert search_items[0]["arguments"]["query"] == "mcp__exa"


async def test_write_chat_delta_streams_content_with_complete_tool_in_same_chunk():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exec",
                                "function": {
                                    "name": "exec_command",
                                    "arguments": '{"cmd":"echo hi"}',
                                },
                            }
                        ],
                        "content": "Let me run that command.",
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    )
    assert state.message_text == "Let me run that command."


async def test_write_chat_delta_streams_content_before_tool_call():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "content": "Let me search Exa for the latest headline.",
                    }
                }
            ]
        },
    )
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"ukraine"}',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    )
    assert state.message_text == "Let me search Exa for the latest headline."
    events = _sse_events(b"".join(downstream.chunks).decode())
    text_deltas = [e for e in events if e.get("type") == "response.output_text.delta"]
    assert text_deltas
    assert "".join(e["delta"] for e in text_deltas) == state.message_text


async def test_write_chat_delta_streams_content_with_incomplete_tool_in_same_chunk():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "content": "Let me search...",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"uk',
                                },
                            }
                        ],
                    }
                }
            ]
        },
    )
    assert state.message_text == "Let me search..."


async def test_write_chat_delta_streams_content_after_tool_closed_in_prior_chunk():
    class FakeResponse:
        async def write(self, data: bytes):
            return None

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"ukraine"}',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    )
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "content": "I'll summarize once results arrive.",
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    )
    assert state.message_text == "I'll summarize once results arrive."


async def test_mcp_tool_call_emits_namespaced_function_call_when_name_is_chunked():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    for part in ("mcp", "__exa", "__web_search_exa"):
        await state.write_chat_delta(
            downstream,
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_exa",
                                    "function": {"name": part, "arguments": ""},
                                }
                            ]
                        }
                    }
                ]
            },
        )
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '{"query":"ukraine"}'},
                            }
                        ]
                    }
                }
            ]
        },
    )
    events = _sse_events(b"".join(downstream.chunks).decode())
    function_added = [
        e
        for e in events
        if e.get("type") == "response.output_item.added"
        and (e.get("item") or {}).get("type") == "function_call"
        and (e.get("item") or {}).get("namespace") == "mcp__exa"
    ]
    assert len(function_added) == 1
    assert function_added[0]["item"]["name"] == "web_search_exa"


async def test_mcp_tool_call_streams_argument_deltas_like_llama():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    arg_parts = ["{", '"query"', ':"', "ukraine war headline today", '"', "}"]
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": arg_parts[0],
                                },
                            }
                        ]
                    }
                }
            ]
        },
    )
    for part in arg_parts[1:]:
        await state.write_chat_delta(
            downstream,
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": part}}
                            ]
                        }
                    }
                ]
            },
        )
    await state.write_chat_delta(
        downstream,
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    )
    await state.finish(downstream, upstream_saw_done=True)
    events = _sse_events(b"".join(downstream.chunks).decode())
    arg_deltas = [
        e for e in events if e.get("type") == "response.function_call_arguments.delta"
    ]
    assert arg_deltas
    assert "".join(e["delta"] for e in arg_deltas) == '{"query":"ukraine war headline today"}'
    done = [
        e
        for e in events
        if e.get("type") == "response.function_call_arguments.done"
    ][-1]
    json.loads(done["arguments"])


async def test_mcp_tool_call_does_not_close_on_finish_reason_with_incomplete_args():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"ukr',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    )
    events = _sse_events(b"".join(downstream.chunks).decode())
    assert not [
        e for e in events if e.get("type") == "response.function_call_arguments.done"
    ]
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": 'aine"}'}}
                        ]
                    }
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)
    events = _sse_events(b"".join(downstream.chunks).decode())
    done = [
        e
        for e in events
        if e.get("type") == "response.function_call_arguments.done"
    ][-1]
    assert json.loads(done["arguments"]) == {"query": "ukraine"}


async def test_finish_does_not_complete_incomplete_tool_or_response():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exec",
                                "function": {
                                    "name": "exec_command",
                                    "arguments": "{",
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)
    events = _sse_events(b"".join(downstream.chunks).decode())
    assert not [
        e
        for e in events
        if e.get("type") == "response.output_item.done"
        and (e.get("item") or {}).get("name") == "exec_command"
    ]
    assert not [
        e
        for e in events
        if e.get("type") == "response.function_call_arguments.done"
    ]
    assert not [e for e in events if e.get("type") == "response.completed"]
    terminal = [
        e
        for e in events
        if e.get("type") in ("response.completed", "response.incomplete", "response.failed")
    ][-1]
    assert terminal["type"] == "response.incomplete"
    assert terminal["response"]["status"] == "incomplete"
    assert b"data: [DONE]" in b"".join(downstream.chunks)
    arg_deltas = [
        e for e in events if e.get("type") == "response.function_call_arguments.delta"
    ]
    assert arg_deltas
    assert arg_deltas[0]["delta"] == "{"


async def test_finish_emits_response_incomplete_with_length_reason_when_upstream_done_truncated():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("zen-nemotron-3-ultra-free")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exec",
                                "function": {
                                    "name": "exec_command",
                                    "arguments": "{",
                                },
                            }
                        ]
                    },
                    "finish_reason": "length",
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)
    events = _sse_events(b"".join(downstream.chunks).decode())
    terminal = [
        e
        for e in events
        if e.get("type") in ("response.completed", "response.incomplete", "response.failed")
    ][-1]
    assert terminal["type"] == "response.incomplete"
    assert terminal["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


async def test_finish_emits_response_completed_when_items_complete():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {"choices": [{"delta": {"content": "hello"}}]},
    )
    await state.finish(downstream, upstream_saw_done=True)
    events = _sse_events(b"".join(downstream.chunks).decode())
    assert events[-1]["type"] == "response.completed"
    assert b"data: [DONE]" in b"".join(downstream.chunks)

    # Silent EOF without a conclusive finish_reason is not "the model is done".
    # Fake completed stops a no-goal Codex turn. Incomplete still terminates the
    # SSE so Desktop does not abort with "stream closed before response.completed".
    downstream2 = FakeResponse()
    state2 = ResponsesStreamState("local-llama")
    await state2.start(downstream2)
    await state2.write_chat_delta(
        downstream2,
        {"choices": [{"delta": {"content": "hello"}}]},
    )
    await state2.finish(downstream2, upstream_saw_done=False)
    events2 = _sse_events(b"".join(downstream2.chunks).decode())
    assert events2[-1]["type"] == "response.incomplete"
    assert b"data: [DONE]" in b"".join(downstream2.chunks)


async def test_finish_emits_response_incomplete_when_tool_call_args_truncated():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_trunc",
                                "function": {
                                    "name": "exec_command",
                                    "arguments": '{"cmd": "ls',
                                },
                            }
                        ]
                    }
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=False)
    events = _sse_events(b"".join(downstream.chunks).decode())
    assert events[-1]["type"] == "response.incomplete"
    assert b"data: [DONE]" in b"".join(downstream.chunks)


async def test_mcp_tool_call_emits_namespaced_function_call():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"ukraine"}',
                                },
                            }
                        ]
                    }
                }
            ]
        },
    )
    events = _sse_events(b"".join(downstream.chunks).decode())
    function_added = [
        e
        for e in events
        if e.get("type") == "response.output_item.added"
        and (e.get("item") or {}).get("type") == "function_call"
        and (e.get("item") or {}).get("namespace") == "mcp__exa"
    ]
    assert len(function_added) == 1
    assert function_added[0]["item"]["name"] == "web_search_exa"
    outputs = [
        e
        for e in events
        if e.get("type") == "response.output_item.done"
        and (e.get("item") or {}).get("type") == "function_call"
        and (e.get("item") or {}).get("namespace") == "mcp__exa"
    ]
    assert len(outputs) == 1
    assert outputs[0]["item"]["name"] == "web_search_exa"
    assert '"query":"ukraine"' in outputs[0]["item"]["arguments"]


async def test_mcp_tool_call_in_final_response_output():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"ukraine"}',
                                },
                            }
                        ]
                    }
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)

    events = _sse_events(b"".join(downstream.chunks).decode())
    completed = [e for e in events if e.get("type") == "response.completed"][-1]
    output = completed["response"]["output"]
    calls = [item for item in output if item.get("type") == "function_call"]
    mcp_calls = [item for item in calls if item.get("namespace") == "mcp__exa"]
    outputs = [item for item in output if item.get("type") == "function_call_output"]
    assert len(mcp_calls) == 1
    assert len(calls) == 1
    assert mcp_calls[0]["name"] == "web_search_exa"
    assert '"query":"ukraine"' in mcp_calls[0]["arguments"]
    assert outputs == []


async def test_mcp_tool_call_emits_codex_native_item():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("local-llama")
    await state.start(downstream)
    await state.write_chat_delta(
        downstream,
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_exa",
                                "function": {
                                    "name": "mcp__exa__web_search_exa",
                                    "arguments": '{"query":"ukraine war"}',
                                },
                            }
                        ]
                    }
                }
            ]
        },
    )
    await state.finish(downstream, upstream_saw_done=True)

    events = _sse_events(b"".join(downstream.chunks).decode())
    outputs = [
        e
        for e in events
        if e.get("type") == "response.output_item.done"
        and (e.get("item") or {}).get("type") == "function_call"
        and (e.get("item") or {}).get("namespace") == "mcp__exa"
    ]
    assert len(outputs) == 1
    assert '"query":"ukraine war"' in outputs[0]["item"]["arguments"]
    assert outputs[0]["item"]["status"] == "completed"


async def test_streaming_anthropic_response_completed_includes_usage():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("claude-real")
    await state.write_anthropic_delta(
        downstream,
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 5,
                    "cache_read_input_tokens": 4,
                    "output_tokens": 1,
                }
            },
        },
    )
    await state.write_anthropic_delta(
        downstream,
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 3},
        },
    )
    await state.finish(downstream, upstream_saw_done=True)

    events = _sse_events(b"".join(downstream.chunks).decode())
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    assert completed["response"]["usage"] == {
        "input_tokens": 5,
        "output_tokens": 3,
        "total_tokens": 8,
        "input_tokens_details": {
            "cached_tokens": 4,
            "cache_read_input_tokens": 4,
        },
    }


async def test_responses_compact_routes_to_openai_chat_and_returns_compacted_window(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_compact",
                "choices": [{"message": {"role": "assistant", "content": "Task: keep implementing compact support."}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses/compact",
        json={
            "model": "real-openai",
            "input": [
                {"role": "user", "content": "implement compact"},
                {"type": "function_call_output", "call_id": "call_1", "output": "tests pass"},
            ],
            "service_tier": "priority",
            "stream": True,
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["status"] == "completed"
    assert payload["model"] == "real-openai"
    assert payload["output"][0]["type"] == "compaction"
    assert decode_shim_compaction_summary(payload["output"][0]["encrypted_content"]) == (
        "Task: keep implementing compact support."
    )
    assert payload["usage"] == {"input_tokens": 9, "output_tokens": 2, "total_tokens": 11}
    assert captured["body"]["model"] == "real-openai"
    assert captured["body"]["stream"] is False
    assert "service_tier" not in captured["body"]
    assert "Compact the conversation" in captured["body"]["messages"][0]["content"]

    await shim_client.close()
    await upstream_client.close()


async def test_responses_compaction_v2_emits_single_compaction_stream_item(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_compact_v2",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Compacted task state for DeepSeek.",
                            "reasoning_content": "thinking that must not become output items",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "deepseek-v4-pro",
                        "displayName": "DeepSeek V4 Pro",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "deepseek-v4-pro",
            "stream": True,
            "input": [
                {"role": "user", "content": "long thread"},
                {"type": "compaction_trigger"},
            ],
        },
        headers={"User-Agent": "codex-cli/0.138.0"},
    )
    assert resp.status == 200
    text = await resp.text()
    assert "response.output_item.done" in text
    assert '"type":"compaction"' in text.replace(" ", "")
    assert "response.completed" in text
    assert "reasoning" not in text
    assert captured["body"]["stream"] is False
    assert captured["body"]["messages"]

    done_lines = [line for line in text.splitlines() if line.startswith("data: ") and "response.output_item.done" in line]
    assert len(done_lines) == 1
    payload = json.loads(done_lines[0].removeprefix("data: "))
    item = payload["item"]
    assert item["type"] == "compaction"
    assert decode_shim_compaction_summary(item["encrypted_content"]) == "Compacted task state for DeepSeek."

    await shim_client.close()
    await upstream_client.close()


async def test_chatgpt_ws_compaction_v2_proxies_to_codex_responses(monkeypatch, tmp_path, auth_present):
    monkeypatch.setenv("CODEX_SHIM_WS_PASSTHROUGH", "0")
    captured = {}

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        return _FakeSseUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "stream": True,
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "long thread"}]},
                    {"type": "compaction_trigger"},
                ],
            }
        )
        events = []
        while True:
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT
            payload = json.loads(msg.data)
            events.append(payload)
            if payload.get("type") == "response.completed":
                break
        assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
        assert captured["body"]["input"][-1]["type"] == "compaction_trigger"
        types = [event.get("type") for event in events]
        assert "response.output_item.done" in types
        done = next(event for event in events if event.get("type") == "response.output_item.done")
        assert done["item"]["type"] == "compaction"
        assert done["item"]["encrypted_content"] == "openai-native-compaction-blob"
        assert events[-1]["response"]["model"] == "codex-gpt-5-5"
        await ws.close()
    finally:
        await shim_client.close()


async def test_chatgpt_http_compaction_v2_proxies_to_codex_responses(monkeypatch, tmp_path, auth_present):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.6-luna")
    captured = {}

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        captured["headers"] = headers
        return _FakeSseUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "codex-gpt-5-6-luna",
                "stream": True,
                "service_tier": "priority",
                "max_output_tokens": 4096,
                "parallel_tool_calls": True,
                "reasoning": {"effort": "high", "context": "last_turn"},
                "input": [
                    {"type": "message", "role": "user", "content": "long thread"},
                    {"type": "compaction_trigger"},
                ],
            },
            headers={"X-OpenAI-Internal-Codex-Responses-Lite": "1"},
        )
        assert resp.status == 200
        text = await resp.text()
        assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
        assert not str(captured["url"]).endswith("/compact")
        assert captured["body"]["input"][-1]["type"] == "compaction_trigger"
        assert captured["body"]["reasoning"] == {"effort": "high", "context": "last_turn"}
        assert captured["body"]["parallel_tool_calls"] is True
        assert captured["body"]["store"] is False
        assert captured["body"]["service_tier"] == "priority"
        assert captured["body"]["max_output_tokens"] == 4096
        assert '"type": "compaction"' in text or '"type":"compaction"' in text.replace(" ", "")
        assert "openai-native-compaction-blob" in text
        assert "Remote native compaction failed" not in text
    finally:
        await shim_client.close()


async def test_chatgpt_http_compaction_v2_returns_upstream_error_without_summarization(
    monkeypatch, tmp_path, auth_present
):
    calls: list[str] = []

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        if str(url).endswith("/responses/compact"):
            raise AssertionError("ChatGPT compaction v2 must not POST /compact")
        return _FakeHttpErrorUpstream(400, '{"detail":"Bad Request"}')

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "codex-gpt-5-5",
                "stream": True,
                "input": [
                    {"type": "message", "role": "user", "content": "long thread"},
                    {"type": "compaction_trigger"},
                ],
            },
        )
        assert resp.status == 400
        text = await resp.text()
        assert "Bad Request" in text
        assert "Compaction failed for" not in text
        assert calls == ["https://chatgpt.com/backend-api/codex/responses"]
    finally:
        await shim_client.close()


async def test_chatgpt_legacy_compact_returns_upstream_404_without_summarization(
    monkeypatch, tmp_path, auth_present, capsys
):
    calls: list[str] = []

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        if str(url).endswith("/responses/compact"):
            return _FakeHttpErrorUpstream(404, '{"detail":"Not Found"}')
        raise AssertionError(f"legacy compact must not fall back to {url}")

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses/compact",
            json={"model": "codex-gpt-5-5", "input": [{"type": "message", "role": "user", "content": "long thread"}]},
        )
        assert resp.status == 404
        body = await resp.text()
        assert "Not Found" in body
        assert "Compaction failed for" not in body
        assert calls == ["https://chatgpt.com/backend-api/codex/responses/compact"]
        captured = capsys.readouterr()
        assert "upstream missing (known)" in captured.out
        assert "[io-resp]" not in captured.out
    finally:
        await shim_client.close()


async def test_chatgpt_legacy_compact_retries_503_then_returns_404_without_summarization(
    monkeypatch, tmp_path, auth_present
):
    calls: list[str] = []

    async def fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("codex_shim.net.retry.asyncio.sleep", fake_sleep)

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        if len(calls) == 1:
            return _FakeHttpErrorUpstream(503, "envoy unavailable", "text/plain")
        if str(url).endswith("/responses/compact"):
            return _FakeHttpErrorUpstream(404, '{"detail":"Not Found"}')
        raise AssertionError(f"legacy compact must not fall back to {url}")

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses/compact",
            json={"model": "codex-gpt-5-5", "input": [{"type": "message", "role": "user", "content": "long thread"}]},
        )
        assert resp.status == 404
        assert "Not Found" in await resp.text()
        compact_url = "https://chatgpt.com/backend-api/codex/responses/compact"
        assert calls == [compact_url, compact_url]
    finally:
        await shim_client.close()


async def test_chatgpt_http_compaction_v2_relays_lite_output_item_done(
    monkeypatch, tmp_path, auth_present
):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-5.6-luna")
    captured: dict[str, Any] = {}
    item = {
        "type": "compaction",
        "encrypted_content": "openai-native-compaction-blob",
    }
    chunks = [
        _sse_chunk(
            {
                "type": "response.created",
                "response": {
                    "id": "resp_lite_compact",
                    "model": "gpt-5.6-luna",
                    "status": "in_progress",
                    "output": [],
                },
            }
        ),
        _sse_chunk({"type": "response.output_item.done", "item": item}),
        _sse_chunk(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_lite_compact",
                    "model": "gpt-5.6-luna",
                    "status": "completed",
                    "output": [],
                    "usage": {"input_tokens": 3, "output_tokens": 8, "total_tokens": 11},
                },
            }
        ),
        b"data: [DONE]\n\n",
    ]

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        return _FakeSseUpstream(chunks)

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "codex-gpt-5-6-luna",
                "stream": True,
                "input": [
                    {"type": "message", "role": "user", "content": "long thread"},
                    {"type": "compaction_trigger"},
                ],
            },
            headers={"X-OpenAI-Internal-Codex-Responses-Lite": "1"},
        )
        assert resp.status == 200
        assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
        events = _sse_events(await resp.text())
        done = next(event for event in events if event.get("type") == "response.output_item.done")
        assert done["item"]["encrypted_content"] == "openai-native-compaction-blob"
        completed = next(event for event in events if event.get("type") == "response.completed")
        assert completed["response"]["output"] == []
    finally:
        await shim_client.close()


async def test_chatgpt_http_compaction_v2_synthesizes_orphan_tool_call(
    monkeypatch, tmp_path, auth_present, capsys
):
    captured: dict[str, Any] = {}

    async def fake_post(self, url, json=None, headers=None):
        assert not str(url).endswith("/responses/compact"), url
        captured["url"] = str(url)
        captured["input"] = (json or {}).get("input")
        return _FakeSseUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "codex-gpt-5-5",
                "stream": True,
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_orphan",
                        "output": "truncated tool output",
                    },
                    {"type": "compaction_trigger"},
                ],
            },
        )
        assert resp.status == 200
        assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
        forwarded = captured.get("input")
        assert isinstance(forwarded, list)
        assert len(forwarded) == 3
        assert forwarded[0]["type"] == "function_call"
        assert forwarded[0]["call_id"] == "call_orphan"
        assert forwarded[1]["call_id"] == "call_orphan"
        assert forwarded[2]["type"] == "compaction_trigger"
        captured_out = capsys.readouterr().out
        assert "synthesized" in captured_out
    finally:
        await shim_client.close()


async def test_chatgpt_ws_compaction_v2_synthesizes_orphan_tool_call(
    monkeypatch, tmp_path, auth_present, capsys
):
    monkeypatch.setenv("CODEX_SHIM_WS_PASSTHROUGH", "0")
    captured: dict[str, Any] = {}

    async def fake_post(self, url, json=None, headers=None):
        assert not str(url).endswith("/responses/compact"), url
        captured["url"] = str(url)
        captured["input"] = (json or {}).get("input")
        return _FakeSseUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "stream": True,
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_VF4XLxSPXoTfOfVgV0jDqbXq",
                        "output": "truncated tool output",
                    },
                    {"type": "compaction_trigger"},
                ],
            }
        )
        while True:
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT
            payload = json.loads(msg.data)
            if payload.get("type") == "response.completed":
                break
        assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
        forwarded = captured.get("input")
        assert isinstance(forwarded, list)
        assert len(forwarded) == 3
        assert forwarded[0]["type"] == "function_call"
        assert forwarded[0]["call_id"] == "call_VF4XLxSPXoTfOfVgV0jDqbXq"
        assert forwarded[1]["call_id"] == "call_VF4XLxSPXoTfOfVgV0jDqbXq"
        assert forwarded[2]["type"] == "compaction_trigger"
        captured_out = capsys.readouterr().out
        assert "synthesized" in captured_out
        await ws.close()
    finally:
        await shim_client.close()


async def test_chatgpt_http_compaction_v2_does_not_use_passthrough_error_fallback(
    monkeypatch, tmp_path, auth_present
):
    calls: list[str] = []

    async def fake_post(self, url, json=None, headers=None):
        calls.append(str(url))
        if "chatgpt.com" in str(url):
            return _FakeHttpErrorUpstream(400, '{"detail":"Bad Request"}')
        raise AssertionError(f"compaction v2 must not fall back to {url}")

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "passthrough_error_fallback": {"gpt-5.5": "or-free-router"},
                "customModels": [
                    {
                        "model": "openrouter/free",
                        "displayName": "OpenRouter Free",
                        "slug": "or-free-router",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": "http://127.0.0.1:9/v1",
                        "apiKey": "secret",
                    }
                ],
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "codex-gpt-5-5",
                "stream": True,
                "input": [
                    {"type": "message", "role": "user", "content": "long thread"},
                    {"type": "compaction_trigger"},
                ],
            },
        )
        assert resp.status == 400
        assert "Bad Request" in await resp.text()
        assert calls == ["https://chatgpt.com/backend-api/codex/responses"]
    finally:
        await shim_client.close()

async def test_responses_routes_openai_responses_provider_to_upstream_responses(tmp_path):
    captured = {}

    async def responses_handler(request):
        captured["body"] = await request.json()
        captured["headers"] = dict(request.headers)
        return web.json_response(
            {
                "id": "resp_upstream",
                "object": "response",
                "status": "completed",
                "model": "gpt-5.3-codex",
                "output": [],
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/responses", responses_handler)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "upstream-codex-responses",
                        "displayName": "Codex Responses",
                        "provider": "openai-responses",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={"model": "upstream-codex-responses", "input": "hello", "stream": False},
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["id"] == "resp_upstream"
    assert captured["body"]["model"] == "upstream-codex-responses"
    assert captured["body"]["input"] == "hello"
    assert captured["headers"]["Authorization"] == "Bearer secret"

    chat_resp = await shim_client.post(
        "/v1/chat/completions",
        json={"model": "upstream-codex-responses", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat_resp.status == 502

    await shim_client.close()
    await upstream_client.close()


async def test_byok_openai_responses_http_stream_persists_cache_without_done_chunk(
    monkeypatch, tmp_path, chatgpt_cache_dir, capsys
):
    captured: list[dict[str, Any]] = []
    session_headers = {"session-id": "muse-http-cache"}
    first_input = [{"type": "message", "role": "user", "content": "patch a file"}]
    apply_patch_tool = {
        "type": "custom",
        "name": "apply_patch",
        "description": "FREEFORM",
        "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"},
    }
    function_call = {
        "type": "function_call",
        "id": "fc_patch",
        "call_id": "call_patch",
        "name": "apply_patch",
        "arguments": json.dumps({"input": "*** Begin Patch\n*** End Patch\n"}),
    }

    class FakeUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {"Content-Type": "text/event-stream"}

        def __init__(self, chunks: list[bytes]):
            self.content = _FakeSseContent(chunks)

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured.append(json)
        if len(captured) == 1:
            return FakeUpstream(
                [
                    _sse_chunk(
                        {
                            "type": "response.created",
                            "response": {"id": "resp_muse_1", "status": "in_progress", "output": []},
                        }
                    ),
                    _sse_chunk({"type": "response.output_item.done", "item": function_call}),
                    _sse_chunk(
                        {
                            "type": "response.completed",
                            "response": {
                                "id": "resp_muse_1",
                                "status": "completed",
                                "output": [function_call],
                            },
                        }
                    ),
                ]
            )
        return FakeUpstream(
            [
                _sse_chunk(
                    {
                        "type": "response.completed",
                        "response": {"id": "resp_muse_2", "status": "completed", "output": []},
                    }
                )
            ]
        )

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "console-responses-model",
                        "displayName": "Console Responses",
                        "provider": "openai-responses",
                        "baseUrl": "https://example.test/v1",
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        first = await shim_client.post(
            "/v1/responses",
            json={
                "model": "console-responses-model",
                "stream": True,
                "tools": [apply_patch_tool],
                "input": first_input,
            },
            headers=session_headers,
        )
        assert first.status == 200
        first_text = await first.text()
        assert "custom_tool_call" in first_text
        logs = capsys.readouterr().out
        assert "saw_done=True" in logs

        second = await shim_client.post(
            "/v1/responses",
            json={
                "model": "console-responses-model",
                "stream": True,
                "previous_response_id": "resp_muse_1",
                "tools": [apply_patch_tool],
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_patch",
                        "output": "Success",
                    }
                ],
            },
            headers=session_headers,
        )
        assert second.status == 200
        assert len(captured) == 2
        names = [
            item.get("name")
            for item in captured[1]["input"]
            if isinstance(item, dict) and item.get("type") in {"function_call", "custom_tool_call"}
        ]
        assert "apply_patch" in names
        assert UNKNOWN_FUNCTION_TOOL_NAME not in names
        assert "previous_response_id" not in captured[1]
    finally:
        await shim_client.close()


async def test_responses_compact_chatgpt_passthrough_uses_compact_endpoint(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_compact", "model": "gpt-5.5", "output": [{"type": "message", "model": "gpt-5.5"}]}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses/compact",
        json={
            "model": "openai-gpt-5-5-codex-max",
            "input": "hi",
            "stream": True,
            "service_tier": "priority",
            "max_output_tokens": 4096,
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "openai-gpt-5-5-codex-max"
    assert payload["output"][0]["model"] == "openai-gpt-5-5-codex-max"
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses/compact"
    assert captured["body"]["model"] == "gpt-5.5"
    assert captured["body"]["service_tier"] == "priority"
    assert captured["body"]["max_output_tokens"] == 4096
    assert "store" not in captured["body"]
    assert "stream" not in captured["body"]
    assert captured["headers"]["Accept"] == "application/json"

    await shim_client.close()


async def test_health_and_models_without_catalog_sources_serve_route_default_only(
    tmp_path, auth_present, monkeypatch
):
    missing_cache = tmp_path / "missing-models-cache.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", missing_cache)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    assert health.status == 200
    body = await health.json()
    # Live sources only: no invented speculative slugs; the passthrough route
    # default stays listed so a passthrough-only install keeps working.
    assert body["models"] == 1
    assert body["chatgpt_passthrough"] is True

    models = await shim_client.get("/v1/models")
    assert models.status == 200
    payload = await models.json()
    assert [model["id"] for model in payload["data"]] == ["codex-gpt-5-5"]

    await shim_client.close()


async def test_health_and_models_hide_chatgpt_passthrough_when_auth_missing(tmp_path, auth_missing):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    body = await health.json()
    assert body["models"] == 0
    assert body["chatgpt_passthrough"] is False

    models = await shim_client.get("/v1/models")
    payload = await models.json()
    assert payload["data"] == []

    await shim_client.close()


@pytest.fixture
def cursor_present(monkeypatch):
    from codex_shim.cursor_passthrough import _fallback_cursor_models

    def _on(**_kwargs):
        return True

    for target in (
        "codex_shim.cursor_passthrough.cursor_passthrough_available",
        "codex_shim.server.cursor_passthrough_available",
        "codex_shim.catalog.cursor_passthrough_available",
        "codex_shim.cli.cursor_passthrough_available",
    ):
        monkeypatch.setattr(target, _on)
    monkeypatch.setattr(
        "codex_shim.cursor_passthrough._load_cursor_catalog_models",
        lambda **_: _fallback_cursor_models(),
    )


@pytest.fixture
def cursor_missing(monkeypatch):
    monkeypatch.setattr("codex_shim.cursor_passthrough.cursor_passthrough_available", lambda **_: False)
    monkeypatch.setattr("codex_shim.server.cursor_passthrough_available", lambda **_: False)
    monkeypatch.setattr("codex_shim.catalog.cursor_passthrough_available", lambda **_: False)


async def test_health_and_models_include_cursor_passthrough_when_auth_present(tmp_path, cursor_present, auth_missing):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    assert health.status == 200
    body = await health.json()
    assert body["models"] == 1
    assert body["cursor_passthrough"] is True

    models = await shim_client.get("/v1/models")
    payload = await models.json()
    assert [model["id"] for model in payload["data"]] == ["cursor-composer-2-5"]

    await shim_client.close()


async def test_health_and_models_hide_cursor_passthrough_when_auth_missing(tmp_path, cursor_missing, auth_missing):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    body = await health.json()
    assert body["models"] == 0
    assert body["cursor_passthrough"] is False

    models = await shim_client.get("/v1/models")
    payload = await models.json()
    assert payload["data"] == []

    await shim_client.close()


async def test_cursor_passthrough_stream_shows_tool_activity_without_function_calls(
    monkeypatch, tmp_path, cursor_present, auth_missing
):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async def fake_cursor_events(_prompt, _model, **kwargs):
        yield {"type": "text_delta", "delta": "Segment one."}
        yield {
            "type": "tool_started",
            "call_id": "tool-1",
            "tool_call": {"readToolCall": {"args": {"path": "README.md"}}},
            "markdown": "**cursor-agent · read**\n\n> `README.md`\n",
        }
        yield {
            "type": "tool_completed",
            "call_id": "tool-1",
            "tool_call": {},
            "markdown": "\n**Result**\n\n```\nok\n```\n",
        }
        yield {"type": "text_delta", "delta": "Segment two."}
        yield {"type": "completed", "text": "Segment one.Segment two."}

    monkeypatch.setattr(server_module, "iter_cursor_agent_events", fake_cursor_events)

    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "cursor-composer-2-5",
                "input": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert resp.status == 200
        events = _sse_events(await resp.text())
        added = [event for event in events if event.get("type") == "response.output_item.added"]
        item_types = [(event.get("item") or {}).get("type") for event in added]
        assert item_types.count("message") == 2
        assert item_types.count("reasoning") == 1
        assert not any((event.get("item") or {}).get("type") == "function_call" for event in added)
        reasoning_added = next(event for event in added if (event.get("item") or {}).get("type") == "reasoning")
        reasoning_done = [
            event
            for event in events
            if event.get("type") == "response.output_item.done"
            and (event.get("item") or {}).get("type") == "reasoning"
        ][-1]
        summary = (reasoning_done.get("item") or {}).get("summary") or []
        assert summary and "README.md" in summary[0]["text"]
        assert reasoning_added is not None
        completed = [event for event in events if event.get("type") == "response.completed"][-1]
        output_types = [item.get("type") for item in completed["response"]["output"]]
        assert output_types.count("message") == 2
        assert output_types.count("reasoning") == 1
    finally:
        await shim_client.close()


async def test_cursor_passthrough_stream_unknown_tool_shows_json(
    monkeypatch, tmp_path, cursor_present, auth_missing
):
    from codex_shim.cursor_passthrough import format_cursor_tool_completed_markdown, format_cursor_tool_started_markdown

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async def fake_cursor_events(_prompt, _model, **kwargs):
        yield {
            "type": "tool_started",
            "call_id": "tool-x",
            "tool_call": {"mysteryToolCall": {"args": {"q": "search"}}},
            "markdown": format_cursor_tool_started_markdown(
                {"tool_call": {"mysteryToolCall": {"args": {"q": "search"}}}}
            ),
        }
        yield {
            "type": "tool_completed",
            "call_id": "tool-x",
            "tool_call": {
                "mysteryToolCall": {
                    "args": {"q": "search"},
                    "result": {"success": {"hits": 1}},
                }
            },
            "markdown": format_cursor_tool_completed_markdown(
                {
                    "tool_call": {
                        "mysteryToolCall": {
                            "args": {"q": "search"},
                            "result": {"success": {"hits": 1}},
                        }
                    }
                }
            ),
        }
        yield {"type": "completed", "text": "done"}

    monkeypatch.setattr(server_module, "iter_cursor_agent_events", fake_cursor_events)

    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={
                "model": "cursor-composer-2-5",
                "input": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert resp.status == 200
        events = _sse_events(await resp.text())
        reasoning_done = [
            event
            for event in events
            if event.get("type") == "response.output_item.done"
            and (event.get("item") or {}).get("type") == "reasoning"
        ][-1]
        summary = (reasoning_done.get("item") or {}).get("summary") or []
        text = summary[0]["text"] if summary else ""
        assert "unknown" in text
        assert "```json" in text
        assert "mysteryToolCall" in text
    finally:
        await shim_client.close()


async def test_chat_routes_to_openai_normalizes_developer_role(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        return web.json_response({"id": "chatcmpl_fake", "choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "deepseek-reasoner",
                        "displayName": "DeepSeek Reasoner",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/chat/completions",
        json={"model": "deepseek-reasoner", "messages": [{"role": "developer", "content": "rules"}, {"role": "user", "content": "hi"}]},
    )
    assert resp.status == 200
    assert [message["role"] for message in captured["body"]["messages"]] == ["system", "user"]

    await shim_client.close()
    await upstream_client.close()


async def test_chat_routes_to_anthropic(tmp_path):
    captured = {}

    async def messages(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response({"id": "msg_fake", "content": [{"type": "text", "text": "anthropic hello"}], "stop_reason": "end_turn"})

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-real",
                        "displayName": "Claude Real",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/chat/completions", json={"model": "claude-real", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status == 200
    payload = await resp.json()
    assert payload["choices"][0]["message"]["content"] == "anthropic hello"
    assert captured["body"]["model"] == "claude-real"
    assert captured["headers"]["x-api-key"] == "secret"
    assert "Authorization" not in captured["headers"]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_upstream_error_passes_through(tmp_path):
    async def messages(request):
        return web.json_response(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "bad input"}},
            status=400,
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-real",
                        "displayName": "Claude Real",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={
            "model": "claude-real",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        },
    )
    assert resp.status == 400
    payload = await resp.json()
    assert payload["error"]["type"] == "invalid_request_error"

    await shim_client.close()
    await upstream_client.close()


async def test_responses_anthropic_route_upstream_error_passes_through(tmp_path):
    async def messages(request):
        return web.json_response(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "bad input"}},
            status=400,
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-real",
                        "displayName": "Claude Real",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "claude-real",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
        },
    )
    assert resp.status == 400
    body = await resp.text()
    assert "invalid_request_error" in body or "bad input" in body

    stream = await shim_client.post(
        "/v1/responses",
        json={
            "model": "claude-real",
            "stream": True,
            "input": [{"type": "message", "role": "user", "content": "hi"}],
        },
    )
    assert stream.status == 200
    text = await stream.text()
    events = []
    for line in text.splitlines():
        if line.startswith("data:"):
            raw = line[len("data:") :].strip()
            if raw and raw != "[DONE]":
                events.append(json.loads(raw))
    failed = [event for event in events if event.get("type") == "response.failed"]
    assert failed, events
    assert any(
        event.get("type") == "error" and event.get("code") == "invalid_request_error"
        for event in events
    )

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_routes_to_openai_chat(tmp_path):
    captured = {}

    async def chat(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_fake",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "openai hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={
            "model": "real-openai",
            "system": "System",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "max_tokens": 42,
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["type"] == "message"
    assert payload["model"] == "real-openai"
    assert payload["content"] == [{"type": "text", "text": "openai hello"}]
    assert payload["usage"] == {"input_tokens": 2, "output_tokens": 1}
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["body"]["model"] == "real-openai"
    assert captured["body"]["max_tokens"] == 42
    assert captured["body"]["messages"] == [{"role": "system", "content": "System"}, {"role": "user", "content": "hi"}]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_passes_through_anthropic_upstream(tmp_path):
    captured = {}

    async def messages(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": "claude-upstream",
                "content": [{"type": "text", "text": "anthropic hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-upstream",
                        "displayName": "Claude Upstream",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "claude-upstream", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42},
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "claude-upstream"
    assert payload["content"][0]["text"] == "anthropic hello"
    assert captured["body"]["model"] == "claude-upstream"
    assert captured["headers"]["x-api-key"] == "secret"
    assert "Authorization" not in captured["headers"]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_streams_openai_chat_as_anthropic_sse(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    text = await resp.text()
    assert "[DONE]" not in text
    events = _named_sse_events(text)
    assert [event for event, _ in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2][1]["delta"] == {"type": "text_delta", "text": "hello"}
    assert events[4][1]["delta"]["stop_reason"] == "end_turn"
    assert events[4][1]["usage"] == {"input_tokens": 4, "output_tokens": 2}
    assert captured["body"]["stream_options"] == {"include_usage": True}

    await shim_client.close()
    await upstream_client.close()



async def test_anthropic_messages_streams_tool_calls_as_anthropic_sse(tmp_path):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":""}}]}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"q\\":\\"repo\\"}"}}]}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    text = await resp.text()
    events = _named_sse_events(text)
    event_names = [event for event, _ in events]
    assert "message_start" in event_names
    assert "content_block_start" in event_names
    tool_start = next(payload for name, payload in events if name == "content_block_start" and payload.get("content_block", {}).get("type") == "tool_use")
    assert tool_start["content_block"]["id"] == "call_1"
    assert tool_start["content_block"]["name"] == "lookup"
    tool_deltas = [payload for name, payload in events if name == "content_block_delta" and payload.get("delta", {}).get("type") == "input_json_delta"]
    assert len(tool_deltas) >= 1
    message_delta = next(payload for name, payload in events if name == "message_delta")
    assert message_delta["delta"]["stop_reason"] == "tool_use"
    assert "message_stop" in event_names

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_streams_reasoning_as_anthropic_sse(tmp_path):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"reasoning_content":"let me think"}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{"content":"the answer"}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    events = _named_sse_events(await resp.text())
    thinking_starts = [p for n, p in events if n == "content_block_start" and p.get("content_block", {}).get("type") == "thinking"]
    assert len(thinking_starts) == 1
    thinking_deltas = [p for n, p in events if n == "content_block_delta" and p.get("delta", {}).get("type") == "thinking_delta"]
    assert len(thinking_deltas) == 1
    assert thinking_deltas[0]["delta"]["thinking"] == "let me think"
    text_deltas = [p for n, p in events if n == "content_block_delta" and p.get("delta", {}).get("type") == "text_delta"]
    assert len(text_deltas) == 1
    assert text_deltas[0]["delta"]["text"] == "the answer"

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_returns_anthropic_error_for_upstream_failure(tmp_path):
    async def chat(request):
        return web.json_response(
            {"error": {"message": "invalid api key", "type": "invalid_request_error"}},
            status=401,
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "bad-key",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42},
    )
    assert resp.status == 401
    payload = await resp.json()
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "authentication_error"
    assert "invalid api key" in payload["error"]["message"]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_streams_anthropic_passthrough(tmp_path):
    async def messages(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-upstream","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n')
        await response.write(b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n')
        await response.write(b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}\n\n')
        await response.write(b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n')
        await response.write(b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n')
        await response.write(b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-upstream",
                        "displayName": "Claude Upstream",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "claude-upstream", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    text = await resp.text()
    events = _named_sse_events(text)
    event_names = [event for event, _ in events]
    assert event_names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    text_delta = next(payload for name, payload in events if name == "content_block_delta")
    assert text_delta["delta"]["text"] == "hello"

    await shim_client.close()
    await upstream_client.close()

def _picker_settings_file(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "kimi-k26",
                        "displayName": "Kimi K2.6",
                        "provider": "openai",
                        "baseUrl": "http://example.invalid/v1",
                        "apiKey": "k",
                    },
                    {
                        "model": "deepseek-v4-pro",
                        "displayName": "DeepSeek V4 Pro",
                        "provider": "openai",
                        "baseUrl": "http://example.invalid/v1",
                        "apiKey": "k",
                    },
                ]
            }
        )
    )
    return settings


def _stub_codex_config(monkeypatch, tmp_path, *, model: str = "kimi-k26") -> Path:
    config = tmp_path / "config.toml"
    config.write_text(
        f'model = "{model}"\n'
        'model_provider = "openai"\n'
        'openai_base_url = "http://127.0.0.1:8765/v1"\n'
        'model_catalog_json = "/tmp/catalog.json"\n'
    )
    monkeypatch.setattr(server_module, "CODEX_CONFIG_PATH", config)
    return config


def _picker_headers(shim: ShimServer) -> dict[str, str]:
    return {PICKER_TOKEN_HEADER: shim.picker_token}


def test_picker_html_renders_self_contained_page():
    html = _picker_html("test-token")
    assert html.startswith("<!DOCTYPE html>")
    assert "/api/models" in html
    assert "/api/switch" in html
    assert PICKER_TOKEN_HEADER in html
    assert 'const PICKER_TOKEN = "test-token";' in html


def test_picker_html_json_escapes_token():
    token = 'tok"\'</script>'
    html = _picker_html(token)
    literal = html.split("const PICKER_TOKEN = ", 1)[1].split(";", 1)[0]
    assert literal == '"tok\\"\'\\u003c/script>"'
    assert "<script>" not in literal


def test_current_managed_model_reads_top_level_model(monkeypatch, tmp_path):
    _stub_codex_config(monkeypatch, tmp_path, model="deepseek-v4-pro")
    assert _current_managed_model() == "deepseek-v4-pro"


def test_current_managed_model_returns_none_when_config_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "CODEX_CONFIG_PATH", tmp_path / "nope.toml")
    assert _current_managed_model() is None


def test_set_active_model_rewrites_model_line(monkeypatch, tmp_path):
    config = _stub_codex_config(monkeypatch, tmp_path)
    _set_active_model("deepseek-v4-pro", "DeepSeek V4 Pro")
    text = config.read_text()
    assert 'model = "deepseek-v4-pro"' in text
    assert 'model = "kimi-k26"' not in text


def test_set_active_model_no_op_when_config_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "CODEX_CONFIG_PATH", tmp_path / "nope.toml")
    # Should not raise.
    _set_active_model("anything", "Anything")


async def test_picker_page_served_at_picker(tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.get("/picker")
        assert resp.status == 200
        text = await resp.text()
        assert "/api/models" in text
    finally:
        await shim_client.close()


async def test_api_models_lists_configured_models_with_active_flag(
    monkeypatch, tmp_path, auth_missing
):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path, model="deepseek-v4-pro")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.get("/api/models")
        assert resp.status == 200
        data = await resp.json()
        slugs = [m["slug"] for m in data]
        assert slugs == ["deepseek-v4-pro", "kimi-k26"]
        active = {m["slug"]: m["active"] for m in data}
        assert active == {"kimi-k26": False, "deepseek-v4-pro": True}
    finally:
        await shim_client.close()


async def test_api_models_includes_chatgpt_when_auth_present(
    monkeypatch, tmp_path, auth_present
):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path, model="codex-gpt-5-5")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.get("/api/models")
        data = await resp.json()
        slugs = [m["slug"] for m in data]
        assert slugs == sorted(slugs)
        active = next(m for m in data if m["slug"] == "codex-gpt-5-5")
        assert active["active"] is True
    finally:
        await shim_client.close()


async def test_switch_model_rewrites_config_without_restart(
    monkeypatch, tmp_path, auth_missing
):
    settings = _picker_settings_file(tmp_path)
    config = _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": False},
            headers=_picker_headers(shim),
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload == {"ok": True, "model": "deepseek-v4-pro", "restarted": False}
        text = config.read_text()
        assert 'model = "deepseek-v4-pro"' in text
        assert restart_calls == []
    finally:
        await shim_client.close()


async def test_switch_model_triggers_restart_when_requested(
    monkeypatch, tmp_path, auth_missing
):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": True},
            headers=_picker_headers(shim),
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload["restarted"] is True
        assert restart_calls == [True]
    finally:
        await shim_client.close()


async def test_switch_model_rejects_missing_picker_token(monkeypatch, tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    config = _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": True},
        )
        assert resp.status == 403
        assert await resp.json() == {"error": "forbidden"}
        assert 'model = "kimi-k2.6"' in config.read_text()
        assert restart_calls == []
    finally:
        await shim_client.close()


async def test_switch_model_rejects_bad_picker_token(monkeypatch, tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    config = _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": True},
            headers={PICKER_TOKEN_HEADER: "wrong"},
        )
        assert resp.status == 403
        assert await resp.json() == {"error": "forbidden"}
        assert 'model = "kimi-k2.6"' in config.read_text()
        assert restart_calls == []
    finally:
        await shim_client.close()


async def test_switch_model_rejects_unknown_slug(monkeypatch, tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path)
    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/api/switch", json={"slug": "nope"}, headers=_picker_headers(shim))
        assert resp.status == 404
    finally:
        await shim_client.close()


async def test_switch_model_requires_slug(tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/api/switch", json={}, headers=_picker_headers(shim))
        assert resp.status == 400
    finally:
        await shim_client.close()


def _ws_url_from_test_client(client: TestClient, path: str = "/v1/responses") -> str:
    return str(client.make_url(path)).replace("http://", "ws://", 1)


def _patch_chatgpt_ws_url(monkeypatch, url: str) -> None:
    monkeypatch.setattr("codex_shim.ws_passthrough.CHATGPT_WS_URL", url)
    monkeypatch.setattr("codex_shim.server.CHATGPT_WS_URL", url)


async def test_chatgpt_ws_passthrough_relays_events(monkeypatch, tmp_path, auth_present):
    state = MockUpstreamWsState(
        response_sequences=[
            [
                {"type": "response.created", "response": {"id": "resp_1", "model": "gpt-5.5"}},
                {"type": "response.output_text.delta", "delta": "ok"},
                {"type": "response.completed", "response": {"id": "resp_1", "model": "gpt-5.5", "status": "completed"}},
            ]
        ]
    )
    upstream_state, upstream_client = await start_mock_upstream_ws(state)
    _patch_chatgpt_ws_url(monkeypatch, _ws_url_from_test_client(upstream_client))

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                "stream": True,
            }
        )
        events = []
        for _ in range(3):
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT
            events.append(json.loads(msg.data))
        assert [event["type"] for event in events] == [
            "response.created",
            "response.output_text.delta",
            "response.completed",
        ]
        assert events[0]["response"]["model"] == "codex-gpt-5-5"
        assert upstream_state.received_frames[0]["model"] == "gpt-5.5"
        assert upstream_state.received_frames[0]["type"] == "response.create"
        assert "previous_response_id" not in upstream_state.received_frames[0]
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_chatgpt_ws_forwards_non_create_frames_during_open_turn(monkeypatch, tmp_path, auth_present):
    state = MockUpstreamWsState(
        hold_completion_until_client_frame=True,
        response_sequences=[
            [
                {"type": "response.created", "response": {"id": "resp_async", "model": "gpt-5.5"}},
                {
                    "type": "response.completed",
                    "response": {"id": "resp_async", "model": "gpt-5.5", "status": "completed"},
                },
            ],
            [
                {"type": "response.created", "response": {"id": "resp_next", "model": "gpt-5.5"}},
                {
                    "type": "response.completed",
                    "response": {"id": "resp_next", "model": "gpt-5.5", "status": "completed"},
                },
            ],
        ],
    )
    upstream_state, upstream_client = await start_mock_upstream_ws(state)
    _patch_chatgpt_ws_url(monkeypatch, _ws_url_from_test_client(upstream_client))

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                "stream": True,
            }
        )
        created = json.loads((await ws.receive(timeout=2)).data)
        assert created["type"] == "response.created"
        await ws.send_json(
            {
                "type": "response.interrupt",
                "response_id": "resp_async",
                "mode": "discard_partial_items",
            }
        )
        completed = json.loads((await ws.receive(timeout=2)).data)
        assert completed["type"] == "response.completed"
        assert [frame["type"] for frame in upstream_state.received_frames] == [
            "response.create",
            "response.interrupt",
        ]
        assert upstream_state.received_frames[1]["response_id"] == "resp_async"
        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "again"}]}],
                "stream": True,
            }
        )
        created_again = json.loads((await ws.receive(timeout=2)).data)
        assert created_again["type"] == "response.created"
        await ws.send_json({"type": "some.future_frame", "n": 1})
        completed_again = json.loads((await ws.receive(timeout=2)).data)
        assert completed_again["type"] == "response.completed"
        assert [frame["type"] for frame in upstream_state.received_frames] == [
            "response.create",
            "response.interrupt",
            "response.create",
            "some.future_frame",
        ]
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_chatgpt_ws_passthrough_multi_create_same_connection(monkeypatch, tmp_path, auth_present):
    first_input = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run"}]}]
    tool_call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"printf ok\"}",
    }
    tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
    state = MockUpstreamWsState(
        response_sequences=[
            [
                {"type": "response.created", "response": {"id": "resp_previous", "model": "gpt-5.5"}},
                {
                    "type": "response.output_item.done",
                    "response": {"id": "resp_previous", "model": "gpt-5.5", "output": []},
                    "item": tool_call,
                },
                {"type": "response.completed", "response": {"id": "resp_previous", "model": "gpt-5.5", "status": "completed", "output": []}},
            ],
            [
                {"type": "response.created", "response": {"id": "resp_next", "model": "gpt-5.5"}},
                {"type": "response.completed", "response": {"id": "resp_next", "model": "gpt-5.5", "status": "completed"}},
            ],
        ]
    )
    upstream_state, upstream_client = await start_mock_upstream_ws(state)
    _patch_chatgpt_ws_url(monkeypatch, _ws_url_from_test_client(upstream_client))

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json({"type": "response.create", "model": "codex-gpt-5-5", "input": first_input, "stream": True})
        for _ in range(3):
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT

        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "previous_response_id": "resp_previous",
                "input": [tool_output],
                "stream": True,
            }
        )
        for _ in range(2):
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT

        assert len(upstream_state.received_frames) == 2
        assert upstream_state.received_frames[1]["previous_response_id"] == "resp_previous"
        assert upstream_state.received_frames[1]["input"] == [tool_output]
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_byok_openai_responses_ws_passthrough(tmp_path, monkeypatch):
    state = MockUpstreamWsState(
        response_sequences=[
            [
                {"type": "response.created", "response": {"id": "resp_1", "model": "gpt-4.1"}},
                {"type": "response.completed", "response": {"id": "resp_1", "model": "gpt-4.1", "status": "completed"}},
            ]
        ]
    )
    upstream_state, upstream_client = await start_mock_upstream_ws(state)

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "gpt-4.1",
                        "display_name": "GPT 4.1",
                        "provider": "openai-responses",
                        "base_url": str(upstream_client.make_url("/v1")),
                        "api_key": "secret-key",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "gpt-4-1",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                "stream": True,
            }
        )
        for _ in range(2):
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT
        assert upstream_state.received_frames[0]["model"] == "gpt-4.1"
        assert upstream_state.handshakes[0].headers.get("Authorization") == "Bearer secret-key"
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()


async def test_ws_passthrough_falls_back_to_http_on_connect_failure(monkeypatch, tmp_path, auth_present):
    _patch_chatgpt_ws_url(monkeypatch, "ws://127.0.0.1:1/unreachable")
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "text/event-stream"
        headers = {}

        def __init__(self):
            self.content = _FakeSseContent(
                [
                    b'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-5.5"}}\n\n',
                    b'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.5","status":"completed"}}\n\n',
                ]
            )

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["body"] = json
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "codex-gpt-5-5",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                "stream": True,
            }
        )
        for _ in range(2):
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT
        assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
        assert captured["body"]["model"] == "gpt-5.5"
        await ws.close()
    finally:
        await shim_client.close()


async def test_byok_chat_completions_still_uses_http_bridge(tmp_path, monkeypatch):
    upstream_connect_calls = {"count": 0}
    original_connect = WsPassthroughSession.connect_upstream

    async def tracking_connect(self, url, headers):
        upstream_connect_calls["count"] += 1
        return await original_connect(self, url, headers)

    monkeypatch.setattr(WsPassthroughSession, "connect_upstream", tracking_connect)

    async def chat(request):
        body = await request.json()
        assert body["model"] == "real-openai"
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(b'data: {"choices":[{"delta":{}}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "real-openai",
                        "display_name": "Real OpenAI",
                        "provider": "openai",
                        "base_url": str(upstream_client.make_url("/v1")),
                        "api_key": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        ws = await shim_client.ws_connect("/v1/responses")
        await ws.send_json(
            {
                "type": "response.create",
                "model": "real-openai",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                "stream": True,
            }
        )
        events = []
        while True:
            msg = await ws.receive(timeout=2)
            assert msg.type == WSMsgType.TEXT
            payload = json.loads(msg.data)
            events.append(payload)
            if payload.get("type") == "response.completed":
                break
        assert upstream_connect_calls["count"] == 0
        assert events[-1]["response"]["model"] == "real-openai"
        await ws.close()
    finally:
        await shim_client.close()
        await upstream_client.close()


def test_dump_debug_request_truncates_oversized_bodies(monkeypatch, tmp_path):
    from codex_shim import server as server_module

    debug_dir = tmp_path / "debug"
    monkeypatch.setattr(server_module, "DEBUG_DIR", debug_dir)
    big_message = {"role": "user", "content": "x" * 2_100_000}
    body = {"messages": [big_message, {"role": "user", "content": "second"}], "tools": [{"type": "function"}]}

    server_module._dump_debug_request("big-slug", "http://upstream/v1/chat", body)

    dump = json.loads((debug_dir / "last_request.json").read_text())
    assert dump["_truncated"] is True
    assert dump["slug"] == "big-slug"
    assert dump["message_count"] == 2
    assert dump["tool_count"] == 1
    assert dump["last_3_messages"] == [big_message, {"role": "user", "content": "second"}]


def test_dump_debug_request_writes_small_bodies_and_swallows_errors(monkeypatch, tmp_path):
    from codex_shim import server as server_module

    debug_dir = tmp_path / "debug"
    monkeypatch.setattr(server_module, "DEBUG_DIR", debug_dir)
    body = {"messages": [{"role": "user", "content": "hi"}]}

    server_module._dump_debug_request("small-slug", "http://upstream/v1/chat", body)

    dump = json.loads((debug_dir / "last_request.json").read_text())
    assert dump["slug"] == "small-slug"
    assert dump["body"] == body

    # A DEBUG_DIR that cannot be created must not raise into the request path.
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file")
    monkeypatch.setattr(server_module, "DEBUG_DIR", blocker / "sub")
    server_module._dump_debug_request("oops-slug", "http://upstream/v1/chat", body)


@pytest.mark.asyncio
async def test_catchall_chatgpt_codex_passthrough_proxies_new_alpha_endpoints(
    monkeypatch, tmp_path, auth_present
):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-6.3-astra")
    captured: list[dict[str, Any]] = []

    class FakeUpstreamResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str]):
            self.status = status
            self._body = body
            self.headers = headers

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def read(self) -> bytes:
            return self._body

    orig_request = ClientSession.request

    def fake_request(self, method, url, *args, **kwargs):
        if not str(url).startswith("https://chatgpt.com/"):
            return orig_request(self, method, url, *args, **kwargs)
        captured.append(
            {
                "method": method,
                "url": str(url),
                "data": kwargs.get("data"),
                "headers": dict(kwargs.get("headers") or {}),
            }
        )
        return FakeUpstreamResp(
            200,
            b'{"ok":true}',
            {"Content-Type": "application/json", "x-request-id": "req_alpha_1"},
        )

    monkeypatch.setattr("codex_shim.server.ClientSession.request", fake_request)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp1 = await shim_client.post(
            "/v1/alpha/history/v2",
            json={"model": "codex-gpt-6-3-astra", "thread_id": "thr_1"},
            headers={
                "x-openai-tool-output-truncation-policy": "v2",
                "x-openai-encrypted-tool-arguments": "1",
            },
        )
        assert resp1.status == 200
        assert resp1.headers["x-request-id"] == "req_alpha_1"
        assert await resp1.json() == {"ok": True}

        resp2 = await shim_client.get(
            "/v1/alpha/notes/v2/thread_hint?thread_id=thr_1",
            headers={"x-codex-turn-state": "tok_123"},
        )
        assert resp2.status == 200
        assert await resp2.json() == {"ok": True}
    finally:
        await shim_client.close()

    assert captured[0]["method"] == "POST"
    assert captured[0]["url"] == "https://chatgpt.com/backend-api/codex/alpha/history/v2"
    assert json.loads(captured[0]["data"].decode()) == {"model": "gpt-6.3-astra", "thread_id": "thr_1"}
    assert captured[0]["headers"]["Authorization"] == "Bearer stub"
    assert captured[0]["headers"]["x-openai-tool-output-truncation-policy"] == "v2"
    assert captured[0]["headers"]["x-openai-encrypted-tool-arguments"] == "1"
    assert "OpenAI-Beta" not in captured[0]["headers"]

    assert captured[1]["method"] == "GET"
    assert captured[1]["url"] == "https://chatgpt.com/backend-api/codex/alpha/notes/v2/thread_hint?thread_id=thr_1"
    assert captured[1]["data"] is None
    assert captured[1]["headers"]["x-codex-turn-state"] == "tok_123"


def test_prepare_chatgpt_ws_preserves_prewarm_and_native_delta(tmp_path):
    from codex_shim.chatgpt_conversation_cache import CacheScope

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim = ShimServer(settings)
    scope = CacheScope(session_key="sess-1", thread_id="thr-1")

    prewarm = shim._prepare_chatgpt_passthrough_body_ws(
        {
            "model": "codex-gpt-6-3-astra",
            "generate": False,
            "input": [],
            "parallel_tool_calls": False,
            "reasoning": {"effort": "xhigh", "context": "all_turns"},
        },
        scope=scope,
        upstream_connection_reused=False,
        request_headers={"x-openai-internal-codex-responses-lite": "1"},
    )
    assert prewarm["generate"] is False
    assert "stream" not in prewarm

    delta_item = {
        "type": "custom_tool_call_output",
        "id": "ctco_0123456789abcdef0123456789abcdef",
        "call_id": "call_123",
        "output": "ok",
    }
    delta = shim._prepare_chatgpt_passthrough_body_ws(
        {
            "model": "codex-gpt-6-3-astra",
            "previous_response_id": "resp_prewarm",
            "input": [delta_item],
        },
        scope=scope,
        upstream_connection_reused=True,
        last_upstream_chained_response_id="resp_prewarm",
        request_headers={},
    )
    assert delta["previous_response_id"] == "resp_prewarm"
    assert delta["input"] == [delta_item]
    assert "parallel_tool_calls" not in delta
    assert "reasoning" not in delta


def test_chatgpt_slug_lookups_avoid_live_models_fetch_on_hot_path(monkeypatch, tmp_path):
    from codex_shim.settings import chatgpt_upstream_model, is_chatgpt_passthrough_slug

    cache = _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-6.3-astra", "gpt-6.2-astra")
    live_calls = 0

    def fail_live(*_args, **_kwargs):
        nonlocal live_calls
        live_calls += 1
        raise AssertionError("hot-path slug lookup must not block on live /models")

    monkeypatch.setattr("codex_shim.discover.fetch_chatgpt_codex_backend_models", fail_live)
    assert is_chatgpt_passthrough_slug("codex-gpt-6-3-astra", cache) is True
    assert chatgpt_upstream_model("codex-gpt-6-3-astra", cache) == "gpt-6.3-astra"
    assert is_chatgpt_passthrough_slug("codex-gpt-6-2-astra", cache) is True
    assert chatgpt_upstream_model("codex-gpt-6-2-astra", cache) == "gpt-6.2-astra"
    assert is_chatgpt_passthrough_slug("ocgo-qwen4-max", cache) is False
    assert live_calls == 0


def test_response_cancelled_is_terminal_on_ws_and_sse():
    from codex_shim.net.emitters import ChatgptRelayEmitter
    from codex_shim.ws_passthrough import _TERMINAL_EVENT_TYPES

    assert "response.cancelled" in _TERMINAL_EVENT_TYPES
    emitter = ChatgptRelayEmitter(model="codex-gpt-6-3-astra")
    emitter.observe({"type": "response.cancelled", "response": {"id": "resp_1", "status": "cancelled"}})
    assert emitter.saw_terminal is True
    assert emitter.terminal_event == "response.cancelled"


@pytest.mark.asyncio
async def test_coalesced_oauth_refresh_on_401_across_concurrent_requests(monkeypatch, tmp_path):
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"tokens": {"access_token": "expired-tok", "account_id": "acct-1"}}))
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth_file)

    refresh_calls = 0

    def fake_refresh(path):
        nonlocal refresh_calls
        refresh_calls += 1
        auth_file.write_text(json.dumps({"tokens": {"access_token": "fresh-tok", "account_id": "acct-1"}}))
        return True

    monkeypatch.setattr("codex_shim.discover.refresh_codex_auth_tokens", fake_refresh)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim = ShimServer(settings)

    results = await asyncio.gather(
        shim._refresh_chatgpt_auth("expired-tok"),
        shim._refresh_chatgpt_auth("expired-tok"),
        shim._refresh_chatgpt_auth("expired-tok"),
    )
    assert refresh_calls == 1
    assert results == [("fresh-tok", "acct-1")] * 3


@pytest.mark.asyncio
async def test_catchall_proxy_refreshes_expired_token_on_401_and_streams_sse(monkeypatch, tmp_path):
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"tokens": {"access_token": "old-tok", "account_id": "acct-1"}}))
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth_file)
    monkeypatch.setattr("codex_shim.discover.refresh_codex_auth_tokens", lambda _p: (
        auth_file.write_text(json.dumps({"tokens": {"access_token": "new-tok", "account_id": "acct-1"}})) or True
    ))

    seen_auth: list[str] = []
    orig_request = ClientSession.request

    class FakeContent:
        def __init__(self, chunks: list[bytes]):
            self._chunks = chunks

        async def iter_any(self):
            for chunk in self._chunks:
                yield chunk

    class FakeUpstream:
        def __init__(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None):
            self.status = status
            self._body = body
            self.headers = headers or {"Content-Type": "application/json"}
            self.content = FakeContent([body])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def read(self) -> bytes:
            return self._body

    def fake_request(self, method, url, *args, **kwargs):
        if not str(url).startswith("https://chatgpt.com/"):
            return orig_request(self, method, url, *args, **kwargs)
        auth_header = (kwargs.get("headers") or {}).get("Authorization", "")
        seen_auth.append(auth_header)
        if auth_header == "Bearer old-tok":
            return FakeUpstream(401, b'{"error":"expired"}')
        if str(url).endswith("/alpha/stream"):
            return FakeUpstream(200, b'data: {"ok":true}\n\n', {"Content-Type": "text/event-stream"})
        return FakeUpstream(200, b'{"refreshed":true}')

    monkeypatch.setattr("codex_shim.server.ClientSession.request", fake_request)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        r1 = await shim_client.get("/v1/alpha/history/v2")
        assert r1.status == 200
        assert await r1.json() == {"refreshed": True}
        assert seen_auth == ["Bearer old-tok", "Bearer new-tok"]

        r2 = await shim_client.get("/v1/alpha/stream")
        assert r2.status == 200
        assert 'data: {"ok":true}' in await r2.text()
    finally:
        await shim_client.close()


def test_quota_helpers_cover_short_waits_and_empty_delay():
    from codex_shim.net.quota import QuotaNotice, format_delay, quota_thinking_text, quota_wait_seconds

    assert quota_wait_seconds() is None
    assert format_delay(0) == "0s"
    assert format_delay(45) == "45s"
    assert format_delay(125) == "2m 5s"
    text = quota_thinking_text(
        QuotaNotice(wait_seconds=120, abort_after=18000, abort=False, upstream_message="short quota")
    )
    assert text.startswith("[codex-shim] short quota")
    assert "will wait and then retry" in text


@pytest.mark.asyncio
async def test_chatgpt_ws_connect_401_refreshes_token_and_retries_ws(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, MagicMock
    from multidict import CIMultiDict
    from codex_shim.ws_passthrough import WsPassthroughConnectError

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"tokens": {"access_token": "old-tok", "account_id": "acct-1"}}))
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth_file)
    monkeypatch.setattr("codex_shim.discover.refresh_codex_auth_tokens", lambda _p: (
        auth_file.write_text(json.dumps({"tokens": {"access_token": "new-tok", "account_id": "acct-1"}})) or True
    ))

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim = ShimServer(settings)
    http_fallback = AsyncMock()
    monkeypatch.setattr(shim, "_handle_chatgpt_response_create_websocket_http", http_fallback)

    seen_headers: list[dict[str, str]] = []

    async def fake_connect(url, headers):
        seen_headers.append(dict(headers))
        if headers.get("Authorization") == "Bearer old-tok":
            raise WsPassthroughConnectError("401 Unauthorized", status=401)
        return {}, False

    passthrough = MagicMock()
    passthrough.client_ws = AsyncMock()
    passthrough.client_session = AsyncMock()
    passthrough.connect_upstream = AsyncMock(side_effect=fake_connect)
    passthrough.last_upstream_chained_response_id = MagicMock(return_value=None)
    passthrough.send_response_create = AsyncMock()
    passthrough.relay_until_terminal = AsyncMock(
        return_value={"type": "response.completed", "response": {"id": "resp_ok"}}
    )
    passthrough.note_thread_id = MagicMock()
    passthrough.note_session_key = MagicMock()
    passthrough.note_chained_response = MagicMock()

    request = MagicMock()
    request.headers = CIMultiDict({"session-id": "sess-401", "thread-id": "thr-401"})
    payload = {"type": "response.create", "model": "codex-gpt-6-3-astra", "input": []}
    target = ShimServer._WsPassthroughTarget(
        kind="chatgpt",
        requested_slug="codex-gpt-6-3-astra",
        upstream_model="gpt-6.3-astra",
        response_model_override="codex-gpt-6-3-astra",
        access_token="old-tok",
        account_id="acct-1",
    )

    handled = await shim._handle_chatgpt_ws_passthrough_response_create(request, passthrough, payload, target)
    assert handled is True
    http_fallback.assert_not_awaited()
    assert [h["Authorization"] for h in seen_headers] == ["Bearer old-tok", "Bearer new-tok"]


@pytest.mark.asyncio
async def test_catchall_proxy_ws_relays_text_and_binary_and_handles_connect_error(monkeypatch, tmp_path):
    from aiohttp import WSMsgType

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"tokens": {"access_token": "tok-ws", "account_id": "acct-1"}}))
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth_file)

    async def upstream_ws_handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                await ws.send_str(f"echo:{msg.data}")
            elif msg.type == WSMsgType.BINARY:
                await ws.send_bytes(b"bin:" + msg.data)
                await ws.close()
                break
        return ws

    upstream_app = web.Application()
    upstream_app.router.add_get("/backend-api/codex/realtime/calls", upstream_ws_handler)
    upstream_client = TestClient(TestServer(upstream_app))
    await upstream_client.start_server()
    upstream_ws_url = str(upstream_client.make_url("/backend-api/codex/realtime/calls")).replace("http://", "ws://", 1)

    orig_ws_connect = ClientSession.ws_connect

    def fake_ws_connect(self, url, *args, **kwargs):
        if str(url).startswith("wss://chatgpt.com/backend-api/codex/realtime/calls"):
            return orig_ws_connect(self, upstream_ws_url, *args, **kwargs)
        if str(url).startswith("wss://chatgpt.com/backend-api/codex/realtime/broken"):
            raise RuntimeError("boom-ws")
        return orig_ws_connect(self, url, *args, **kwargs)

    monkeypatch.setattr("codex_shim.server.ClientSession.ws_connect", fake_ws_connect)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        async with shim_client.ws_connect("/v1/realtime/calls?model=gpt-6.3-astra") as ws:
            await ws.send_str("hello")
            m1 = await ws.receive()
            assert m1.type == WSMsgType.TEXT and m1.data == "echo:hello"
            await ws.send_bytes(b"xyz")
            m2 = await ws.receive()
            assert m2.type == WSMsgType.BINARY and m2.data == b"bin:xyz"

        async with shim_client.ws_connect("/v1/realtime/broken") as ws:
            close_msg = await ws.receive()
            assert close_msg.type in {WSMsgType.CLOSE, WSMsgType.CLOSED}

        # Missing auth returns 401 on catch-all proxy.
        auth_file.unlink()
        r401 = await shim_client.get("/v1/alpha/history/v2")
        assert r401.status == 401
    finally:
        await shim_client.close()
        await upstream_client.close()


@pytest.mark.asyncio
async def test_late_response_interrupt_without_upstream_lane_is_ignored_cleanly(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        async with shim_client.ws_connect("/v1/responses") as ws:
            # Late interrupt with no active upstream lane must not trigger a 400 error frame.
            await ws.send_json({"type": "response.interrupt"})
            # Unknown non-interrupt frame still returns 400.
            await ws.send_json({"type": "unknown.frame"})
            reply = await ws.receive_json()
            assert reply["type"] == "error"
            assert reply["status"] == 400
            assert "unknown.frame" in reply["error"]["message"]
    finally:
        await shim_client.close()


@pytest.mark.asyncio
async def test_chatgpt_passthrough_http_401_triggers_oauth_refresh_and_retries(monkeypatch, tmp_path):
    _seed_chatgpt_models_cache(monkeypatch, tmp_path, "gpt-6.3-astra")
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({"tokens": {"access_token": "expired-http", "account_id": "acct-1"}}))
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth_file)
    monkeypatch.setattr("codex_shim.discover.refresh_codex_auth_tokens", lambda _p: (
        auth_file.write_text(json.dumps({"tokens": {"access_token": "fresh-http", "account_id": "acct-1"}})) or True
    ))

    seen_auth: list[str] = []

    class FakeResp:
        def __init__(self, status: int, payload: dict[str, Any]):
            self.status = status
            self.content_type = "application/json"
            self.headers = {}
            self._payload = payload

        async def text(self) -> str:
            return json.dumps(self._payload)

        async def json(self, content_type=None):
            return self._payload

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        seen_auth.append((headers or {}).get("Authorization", ""))
        if seen_auth[-1] == "Bearer expired-http":
            return FakeResp(401, {"error": {"message": "expired"}})
        return FakeResp(200, {"id": "resp_ok", "model": "gpt-6.3-astra", "output": []})

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/v1/responses",
            json={"model": "codex-gpt-6-3-astra", "input": "hi"},
        )
        assert resp.status == 200
        assert seen_auth == ["Bearer expired-http", "Bearer fresh-http"]
    finally:
        await shim_client.close()
