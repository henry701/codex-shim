from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import local_servers
from codex_shim.local_servers import (
    DEFAULT_LOCAL_ENDPOINTS,
    LocalEndpoint,
    LocalReasoning,
    apply_local_servers,
    chat_reasoning_efforts,
    local_display_name,
    local_routes_signature,
    parse_local_servers_config,
    parse_models_payload,
    probe_local_server,
    probe_local_servers,
    props_context,
    props_reasoning,
    props_vision,
)
from codex_shim.server import ShimServer
from codex_shim.settings import ModelSettings, ShimModel
from codex_shim.translate import responses_to_chat
from llama_server_fake import FakeLlamaServer, FakeLlamaState, closed_port_url, load_fixture

pytestmark = pytest.mark.local_servers

INKLING_ID = "/models/Inkling-2-Mini-UD-IQ3_XXS.gguf"
INKLING_EFFORTS = ["minimal", "low", "medium", "high", "max"]


def _settings(*endpoints: str, **extra: Any) -> dict[str, Any]:
    return {"models": [], "local_servers": {"endpoints": list(endpoints), "cache_ttl_sec": 0, **extra}}


def _explicit_local(base_url: str, **overrides: Any) -> ShimModel:
    fields: dict[str, Any] = dict(
        slug="local-llama",
        model="stale.gguf",
        display_name="Stale",
        provider="generic-chat-completion-api",
        base_url=base_url,
        api_key="local",
        max_context_limit=131072,
        raw={"slug": "local-llama"},
    )
    fields.update(overrides)
    return ShimModel(**fields)


# --- config -----------------------------------------------------------------


def test_config_defaults_probe_both_local_ports():
    config = parse_local_servers_config(None)
    assert config.enabled
    assert [endpoint.base_url for endpoint in config.endpoints] == list(DEFAULT_LOCAL_ENDPOINTS)
    assert config.slug == "local-llama"
    assert 0 < config.probe_timeout_sec <= 1


@pytest.mark.parametrize(
    "settings_data",
    [
        {"discover": False},
        {"discover": {"local": False}},
        {"local_servers": False},
        {"local_servers": {"enabled": False}},
    ],
)
def test_config_disable_switches(settings_data):
    assert not parse_local_servers_config(settings_data).enabled


def test_config_parses_endpoint_forms_and_numbers():
    config = parse_local_servers_config(
        {
            "local_servers": {
                "endpoints": [
                    "http://127.0.0.1:9000/v1/",
                    {"base_url": "http://10.0.0.2:8080/v1", "api_key": "sk-x"},
                    {"base_url": ""},
                    "",
                    7,
                ],
                "slug": "My Local",
                "probe_timeout_sec": "0.2",
                "cache_ttl_sec": -5,
                "poll_interval_sec": "bad",
            }
        }
    )
    assert config.endpoints == (
        LocalEndpoint("http://127.0.0.1:9000/v1"),
        LocalEndpoint("http://10.0.0.2:8080/v1", "sk-x"),
    )
    assert config.slug == "my-local"
    assert config.probe_timeout_sec == pytest.approx(0.2)
    assert config.cache_ttl_sec == 0.0
    assert config.poll_interval_sec == local_servers.DEFAULT_POLL_INTERVAL_SEC


def test_endpoint_root_and_port_label():
    assert LocalEndpoint("http://127.0.0.1:28100/v1").root_url == "http://127.0.0.1:28100"
    assert LocalEndpoint("http://127.0.0.1:28100").root_url == "http://127.0.0.1:28100"
    assert LocalEndpoint("http://127.0.0.1:28100/v1").port_label == "28100"
    assert LocalEndpoint("http://gpu-box/v1").port_label == "gpu-box"


# --- payload parsing (recorded llama-server payloads) -------------------------


def test_models_payload_prefers_served_context_over_training_window():
    [served] = parse_models_payload(load_fixture("inkling2-mini-models.json"))
    assert served.model_id == INKLING_ID
    assert served.max_context_limit == 92160
    assert served.input_modalities == ("text",)


def test_models_payload_tolerates_junk_rows():
    payload = {"data": ["skip", {"id": ""}, {"id": "a", "context_length": "4096"}, {"id": "b", "meta": {"n_ctx": 0}}]}
    assert [(m.model_id, m.max_context_limit) for m in parse_models_payload(payload)] == [("a", 4096), ("b", None)]
    assert parse_models_payload([]) == ()
    assert parse_models_payload({"data": "nope"}) == ()


def test_props_from_recorded_inkling():
    props = load_fixture("inkling2-mini-props.json")
    assert props_context(props) == 92160
    assert props_reasoning(props) == LocalReasoning(supported=True, efforts=tuple(INKLING_EFFORTS))
    assert props_vision(props) is False


def test_props_reasoning_drops_rejected_efforts_and_falls_back_to_template():
    caps = {
        "supports_reasoning_effort": True,
        "reasoning_effort_levels": ["low", "high", "low"],
        "reasoning_effort_rejected": ["high"],
    }
    assert props_reasoning({"chat_template_caps": caps}).efforts == ("low",)
    toggle_only = {"chat_template_caps": {}, "chat_template": "{% if enable_thinking %}<think>{% endif %}"}
    assert props_reasoning(toggle_only) == LocalReasoning(supported=True, efforts=())
    plain = {"chat_template_caps": {"supports_reasoning_effort": False}, "chat_template": "{{ content }}"}
    assert props_reasoning(plain) == LocalReasoning()
    assert props_reasoning(None) == LocalReasoning()
    assert props_context({"default_generation_settings": {"n_ctx": "x"}}) is None
    assert props_vision({"modalities": {"vision": True}}) is True
    assert props_vision({}) is None


def test_local_display_name_uses_file_stem():
    assert local_display_name(INKLING_ID) == "Local — Inkling 2 Mini Ud Iq3 Xxs"
    assert local_display_name("/srv/models/qwen3-8b.gguf") == local_display_name("qwen3-8b")


# --- probing against a live fake llama-server -------------------------------


def test_probe_reads_health_models_and_props():
    with FakeLlamaServer() as server:
        snapshot = probe_local_server(LocalEndpoint(server.base_url), timeout=1.0)
    assert snapshot is not None
    [served] = snapshot.models
    assert served.model_id == INKLING_ID
    assert served.max_context_limit == 92160
    assert snapshot.reasoning.efforts == tuple(INKLING_EFFORTS)
    assert snapshot.vision is False


def test_probe_hides_loading_server_and_survives_missing_props():
    with FakeLlamaServer(FakeLlamaState(health_status=503)) as server:
        assert probe_local_server(LocalEndpoint(server.base_url), timeout=1.0) is None
        server.state.health_status = 200
        server.state.props_status = 404
        snapshot = probe_local_server(LocalEndpoint(server.base_url), timeout=1.0)
    assert snapshot is not None
    assert snapshot.models[0].max_context_limit == 92160  # /v1/models meta.n_ctx fallback
    assert snapshot.reasoning == LocalReasoning()


def test_probe_accepts_servers_without_health_endpoint():
    with FakeLlamaServer(FakeLlamaState(health_status=404)) as server:
        snapshot = probe_local_server(LocalEndpoint(server.base_url), timeout=1.0)
    assert snapshot is not None


def test_probe_closed_ports_are_fast():
    endpoints = [LocalEndpoint(closed_port_url()) for _ in range(4)]
    started = time.monotonic()
    results = probe_local_servers(endpoints, timeout=0.5, ttl=0)
    assert time.monotonic() - started < 0.5
    assert set(results.values()) == {None}


def test_probe_cache_reuses_results_within_ttl():
    with FakeLlamaServer() as server:
        endpoint = LocalEndpoint(server.base_url)
        probe_local_servers([endpoint], timeout=1.0, ttl=60)
        probe_local_servers([endpoint], timeout=1.0, ttl=60)
        assert server.state.hits.count("/health") == 1
        probe_local_servers([endpoint], timeout=1.0, ttl=0)
        assert server.state.hits.count("/health") == 2


# --- catalog resolution -----------------------------------------------------


def test_catalog_entry_uses_endpoint_context_and_reasoning():
    from codex_shim.catalog import catalog_entry

    with FakeLlamaServer() as server:
        [route] = apply_local_servers([], _settings(server.base_url))
    entry = catalog_entry(route)
    assert entry["context_window"] == 92160
    assert entry["max_context_window"] == 92160
    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == INKLING_EFFORTS


def test_auto_endpoint_listed_only_while_server_is_up():
    with FakeLlamaServer() as server:
        settings_data = _settings(server.base_url, closed_port_url())
        [route] = apply_local_servers([], settings_data)
        assert route.slug == "local-llama"
        assert route.model == INKLING_ID
        assert route.base_url == server.base_url
        assert route.max_context_limit == 92160
        assert route.supports_reasoning_summaries is True
        assert route.no_image_support is True
        assert route.raw["reasoning_efforts"] == INKLING_EFFORTS
        assert route.max_output_tokens is None
        assert chat_reasoning_efforts(route) == tuple(INKLING_EFFORTS)
        server.state.health_status = 503
        assert apply_local_servers([], settings_data) == []
    assert apply_local_servers([], settings_data) == []


def test_second_live_endpoint_gets_port_suffix():
    with FakeLlamaServer() as first, FakeLlamaServer() as second:
        routes = apply_local_servers([], _settings(first.base_url, second.base_url))
    assert [route.slug for route in routes] == ["local-llama", f"local-llama-{second.port}"]


def test_explicit_local_row_refreshes_and_hides_without_stale_entry():
    keep = ShimModel(slug="zen-x", model="x", display_name="X", provider="openai", base_url="https://api.x/v1", api_key="k")
    with FakeLlamaServer() as server:
        explicit = _explicit_local(server.base_url, raw={"reasoning_efforts": ["high"]})
        settings_data = _settings()  # no auto endpoints; the row itself is probed
        refreshed = apply_local_servers([keep, explicit], settings_data)
        local = next(model for model in refreshed if model.slug == "local-llama")
        assert local.model == INKLING_ID
        assert local.max_context_limit == 92160
        assert local.raw["reasoning_efforts"] == ["high"]  # explicit wins
        assert chat_reasoning_efforts(local) == ()
        server.state.health_status = 503
        assert apply_local_servers([keep, explicit], settings_data) == [keep]


def test_explicit_row_reserves_slug_and_covers_its_endpoint():
    with FakeLlamaServer() as covered, FakeLlamaServer() as other:
        explicit = _explicit_local(covered.base_url)
        routes = apply_local_servers([explicit], _settings(covered.base_url, other.base_url))
    assert [route.slug for route in routes] == ["local-llama", f"local-llama-{other.port}"]
    assert covered.state.hits.count("/health") == 1


def test_discover_false_row_and_disabled_config_stay_static():
    static = _explicit_local(closed_port_url(), raw={"discover": False})
    assert apply_local_servers([static], _settings(closed_port_url())) == [static]
    implicit = _explicit_local(closed_port_url())
    assert apply_local_servers([implicit], {"discover": {"local": False}}) == [implicit]


def test_router_mode_lists_every_served_model():
    state = FakeLlamaState(
        models={"data": [{"id": "alpha.gguf", "meta": {"n_ctx": 8192}}, {"id": "beta.gguf", "meta": {"n_ctx": 4096}}]}
    )
    with FakeLlamaServer(state) as server:
        routes = apply_local_servers([], _settings(server.base_url))
    assert [(route.slug, route.max_context_limit) for route in routes] == [
        ("local-llama", 8192),
        ("local-llama-beta-gguf", 4096),
    ]


def test_signature_tracks_only_live_local_routes():
    remote = ShimModel(slug="zen-x", model="x", display_name="X", provider="openai", base_url="https://api.x/v1")
    with FakeLlamaServer() as server:
        routes = apply_local_servers([remote], _settings(server.base_url))
    signature = local_routes_signature(routes)
    assert [entry[0] for entry in signature] == ["local-llama"]
    assert local_routes_signature([remote]) == ()


def test_responses_to_chat_forwards_only_declared_efforts():
    body = {"input": "hi", "reasoning": {"effort": "High"}}
    assert responses_to_chat(body, "m", reasoning_efforts=("low", "high"))["reasoning_effort"] == "high"
    assert "reasoning_effort" not in responses_to_chat(body, "m", reasoning_efforts=("low",))
    assert "reasoning_effort" not in responses_to_chat(body, "m")
    explicit = {**body, "reasoning_effort": "low"}
    assert responses_to_chat(explicit, "m", reasoning_efforts=("high",))["reasoning_effort"] == "low"


# --- end to end through ModelSettings and ShimServer -------------------------


def test_model_settings_load_applies_live_local_servers(tmp_path: Path):
    with FakeLlamaServer() as server:
        path = tmp_path / "models.json"
        path.write_text(json.dumps(_settings(server.base_url)))
        settings = ModelSettings(path)
        assert [model.slug for model in settings.load_base()] == []
        assert [model.slug for model in settings.load()] == ["local-llama"]
        assert settings.local_servers_config().endpoints == (LocalEndpoint(server.base_url),)


async def test_shim_lists_routes_and_republishes_when_server_toggles(tmp_path: Path, monkeypatch):
    published: list[list[str]] = []
    monkeypatch.setattr(
        ShimServer,
        "_persist_refreshed_catalogs",
        lambda self, models: published.append(sorted(model.slug for model in models)),
    )
    with FakeLlamaServer() as server:
        path = tmp_path / "models.json"
        path.write_text(json.dumps(_settings(server.base_url)))
        shim = ShimServer(path)
        client = TestClient(TestServer(shim.app()))
        await client.start_server()
        try:
            slugs = [row["slug"] for row in await (await client.get("/api/models")).json()]
            assert "local-llama" in slugs
            assert await shim._republish_if_local_servers_changed() is False  # first look records state

            server.state.health_status = 503
            slugs = [row["slug"] for row in await (await client.get("/api/models")).json()]
            assert "local-llama" not in slugs
            assert await shim._republish_if_local_servers_changed() is True
            assert published == [[]]

            server.state.health_status = 200
            assert await shim._republish_if_local_servers_changed() is True
            assert await shim._republish_if_local_servers_changed() is False
            assert published == [[], ["local-llama"]]
        finally:
            await client.close()


async def test_shim_forwards_reasoning_effort_to_local_server(tmp_path: Path):
    with FakeLlamaServer() as server:
        path = tmp_path / "models.json"
        path.write_text(json.dumps(_settings(server.base_url)))
        client = TestClient(TestServer(ShimServer(path).app()))
        await client.start_server()
        try:
            resp = await client.post(
                "/v1/responses",
                json={"model": "local-llama", "input": "Say hi", "reasoning": {"effort": "low"}, "stream": False},
            )
            assert resp.status == 200, await resp.text()
            payload = await resp.json()
        finally:
            await client.close()
    [chat] = server.state.chat_requests
    assert chat["model"] == INKLING_ID
    assert chat["reasoning_effort"] == "low"
    assert payload["model"] == "local-llama"


async def test_watch_loop_polls_and_stops_when_disabled(tmp_path: Path, monkeypatch):
    import asyncio

    path = tmp_path / "models.json"
    path.write_text(json.dumps(_settings(closed_port_url(), poll_interval_sec=0.01)))
    shim = ShimServer(path)
    calls: list[int] = []

    async def fake_check(self: ShimServer) -> bool:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")  # logged, loop keeps going
        if len(calls) >= 3:
            path.write_text(json.dumps(_settings(poll_interval_sec=0)))
        return False

    monkeypatch.setattr(ShimServer, "_republish_if_local_servers_changed", fake_check)
    await asyncio.wait_for(shim._local_servers_watch_loop(), timeout=2)
    assert len(calls) == 3


async def test_watch_loop_stops_when_settings_vanish(tmp_path: Path):
    import asyncio

    shim = ShimServer(tmp_path / "missing.json")
    await asyncio.wait_for(shim._local_servers_watch_loop(), timeout=2)
