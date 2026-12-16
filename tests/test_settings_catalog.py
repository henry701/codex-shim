from __future__ import annotations

import json
import hashlib
import plistlib
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from codex_shim import cli
from codex_shim.catalog import catalog_entry, assign_catalog_display_priorities, sort_catalog_entries, write_catalog
from codex_shim.catalog import CATALOG_TIER_BYOK
from codex_shim.opencode_go import opencode_go_model_row, write_opencode_go_models
from codex_shim.settings import (
    DEFAULT_PASSTHROUGH_ERROR_FALLBACK_SOURCES,
    ModelSettings,
    chatgpt_passthrough_available,
    load_passthrough_error_fallback,
)


@pytest.fixture
def auth_present(monkeypatch, tmp_path):
    """Point chatgpt_passthrough_available() at a valid stub auth.json."""
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "stub", "account_id": "acct"}}))
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    return auth


@pytest.fixture
def auth_missing(monkeypatch, tmp_path):
    """Point chatgpt_passthrough_available() at a path that does not exist."""
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", tmp_path / "missing-auth.json")


def test_duplicate_models_get_unique_display_slugs(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "gpt-5.5", "display_name": "Fast High", "provider": "openai", "base_url": "http://x/v1", "index": 1},
                    {"model": "gpt-5.5", "display_name": "Fast Low", "provider": "openai", "base_url": "http://x/v1", "index": 2},
                ]
            }
        )
    )
    models = ModelSettings(settings).load()
    assert [m.slug for m in models] == ["fast-high", "fast-low"]


def test_legacy_custom_models_schema_still_loads(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {"model": "legacy-model", "displayName": "Legacy Model", "provider": "openai", "baseUrl": "http://x/v1"}
                ]
            }
        )
    )
    [model] = ModelSettings(settings).load()
    assert model.slug == "legacy-model"
    assert model.display_name == "Legacy Model"
    assert model.base_url == "http://x/v1"


def test_api_key_env_resolves_environment_value(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_COMPAT_KEY", "env-secret")
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "env-model",
                        "provider": "generic-chat-completion-api",
                        "base_url": "http://x/v1",
                        "api_key_env": "OPENAI_COMPAT_KEY",
                    }
                ]
            }
        )
    )

    [model] = ModelSettings(settings).load()

    assert model.api_key == "env-secret"


def test_api_key_env_falls_back_to_literal_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_COMPAT_KEY", raising=False)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "env-model",
                        "provider": "generic-chat-completion-api",
                        "base_url": "http://x/v1",
                        "api_key_env": "OPENAI_COMPAT_KEY",
                        "api_key": "literal-secret",
                    }
                ]
            }
        )
    )

    [model] = ModelSettings(settings).load()

    assert model.api_key == "literal-secret"


def test_api_key_env_missing_without_literal_stays_empty(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_COMPAT_KEY", raising=False)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "env-model",
                        "provider": "generic-chat-completion-api",
                        "base_url": "http://x/v1",
                        "api_key_env": "OPENAI_COMPAT_KEY",
                    }
                ]
            }
        )
    )

    [model] = ModelSettings(settings).load()

    assert model.api_key == ""


def test_opencode_go_model_row_prefers_chat_and_prefixes_slug():
    row = opencode_go_model_row(
        "glm-5.1",
        chat_status=200,
        messages_status=200,
        api_key_env="OPENCODE_GO_API_KEY",
        base_url="https://opencode.ai/zen/go/v1",
        prefer="chat",
    )

    assert row == {
        "slug": "ocgo-glm-5-1",
        "model": "glm-5.1",
        "display_name": "OpenCode Go GLM 5.1",
        "provider": "generic-chat-completion-api",
        "base_url": "https://opencode.ai/zen/go/v1",
        "api_key_env": "OPENCODE_GO_API_KEY",
        "no_image_support": True,
        "generated_by": "codex-shim opencode-go refresh",
        "opencode_go_endpoint": "chat",
    }


def test_catalog_matches_opencode_efforts_for_generated_go_rows(monkeypatch, tmp_path):
    # `opencode-go refresh` rows carry no effort metadata; models.dev publishes the
    # real effort list (GLM-5.3: low/high/max). The picker must show those instead
    # of the invented low/medium/high fallback, and the default must be a listed one.
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: {
            "opencode": {
                "models": {
                    "glm-5.3": {
                        "id": "glm-5.3",
                        "name": "GLM 5.3",
                        "reasoning_options": [
                            {"type": "effort", "values": ["default", "low", "high", "max"]}
                        ],
                    }
                }
            }
        },
        raising=False,
    )
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "discover": {"zen": True, "zen_public": True},
                "models": [
                    {
                        "slug": "ocgo-glm-5-3",
                        "model": "glm-5.3",
                        "display_name": "OpenCode Go — GLM-5.3",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://opencode.ai/inference/go/openai/v1",
                        "api_key": "ocgo-secret",
                        "generated_by": "codex-shim opencode-go refresh",
                    }
                ],
            }
        )
    )

    [route] = ModelSettings(settings).load()
    entry = catalog_entry(route)

    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == [
        "low",
        "high",
        "max",
    ]
    assert entry["default_reasoning_level"] == "high"


def test_opencode_go_model_row_uses_messages_when_chat_fails():
    row = opencode_go_model_row(
        "qwen3.7-max",
        chat_status=401,
        messages_status=200,
        api_key_env="OPENCODE_GO_API_KEY",
        base_url="https://opencode.ai/zen/go/v1",
        prefer="chat",
    )

    assert row["slug"] == "ocgo-qwen3-7-max"
    assert row["provider"] == "anthropic"
    assert row["opencode_go_endpoint"] == "messages"


def test_request_json_wraps_urlerror_as_runtime_error(monkeypatch):
    from urllib.error import URLError

    from codex_shim import opencode_go
    from codex_shim.net.retry import RetryPolicy

    def fake_urlopen(*_args, **_kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr(opencode_go, "urlopen", fake_urlopen)
    monkeypatch.setattr(opencode_go, "retry_policy_from_env", lambda: RetryPolicy(attempts=1))

    with pytest.raises(RuntimeError, match="Could not reach OpenCode Go"):
        opencode_go._request_json("GET", "http://upstream.invalid/v1/models", {})


def test_resolve_api_key_reads_cursor_key_file_and_survives_unreadable(monkeypatch, tmp_path):
    from codex_shim import settings as settings_module

    key_file = tmp_path / "cursor-api-key"
    key_file.write_text("crsr-file-key\n")
    monkeypatch.setattr(settings_module, "DEFAULT_CURSOR_API_KEY_FILE", key_file)
    monkeypatch.delenv("CURSOR_API_KEY", raising=False)
    assert settings_module._resolve_api_key("") == "crsr-file-key"

    # An unreadable cursor key file (e.g. a directory) must fall back to env.
    broken = tmp_path / "cursor-api-key-broken"
    broken.mkdir()
    monkeypatch.setattr(settings_module, "DEFAULT_CURSOR_API_KEY_FILE", broken)
    monkeypatch.setenv("CURSOR_API_KEY", "crsr-env-key")
    assert settings_module._resolve_api_key("") == "crsr-env-key"


def test_write_opencode_go_models_replaces_previous_generated_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "ocgo-secret")
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "manual", "provider": "openai", "base_url": "http://manual/v1", "api_key": "k"},
                    {
                        "slug": "ocgo-old",
                        "model": "old",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://opencode.ai/zen/go/v1",
                        "api_key_env": "OPENCODE_GO_API_KEY",
                        "generated_by": "codex-shim opencode-go refresh",
                    },
                ]
            }
        )
    )

    write_opencode_go_models(
        settings,
        [
            opencode_go_model_row(
                "glm-5.1",
                chat_status=200,
                messages_status=200,
                api_key_env="OPENCODE_GO_API_KEY",
                base_url="https://opencode.ai/zen/go/v1",
                prefer="chat",
            )
        ],
    )
    models = ModelSettings(settings).load()

    assert [model.slug for model in models] == ["manual", "ocgo-glm-5-1"]
    assert [model.api_key for model in models] == ["k", "ocgo-secret"]


def test_probe_chat_model_sends_opencode_session_header(monkeypatch):
    captured: dict[str, object] = {}

    def fake_request(method, url, headers, body=None, *, timeout=30.0):
        captured["headers"] = headers
        captured["url"] = url
        return 200, {}

    monkeypatch.setattr("codex_shim.opencode_go._request_json", fake_request)
    from codex_shim.opencode_go import probe_chat_model

    assert probe_chat_model("https://opencode.ai/inference/go/openai/v1", "key", "hy4") == 200
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert str(headers["x-opencode-session"]).startswith("ses_")
    assert headers["x-opencode-session-id"] == headers["x-opencode-session"]


def test_write_opencode_go_models_prunes_local_catalog_rows_missing_from_live_list(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENCODE_API_KEY", "oc-live")
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "manual", "provider": "openai", "base_url": "http://manual/v1", "api_key": "k"},
                    {
                        "slug": "ocgo-beam-free",
                        "model": "beam-free",
                        "display_name": "OpenCode Go — Beam Free",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://opencode.ai/zen/go/v1",
                        "api_key_env": "OPENCODE_API_KEY",
                        "max_context_limit": 1048576,
                        "generated_by": "local OpenCode Go catalog",
                    },
                    {
                        "slug": "ocgo-glm-5-3",
                        "model": "glm-5.3",
                        "display_name": "OpenCode Go — GLM-5.3",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://opencode.ai/inference/go/openai/v1",
                        "api_key_env": "OPENCODE_API_KEY",
                        "max_context_limit": 1000000,
                        "no_image_support": False,
                        "generated_by": "local OpenCode Go catalog",
                    },
                ]
            }
        )
    )
    fresh = opencode_go_model_row(
        "glm-5.3",
        chat_status=200,
        messages_status=404,
        api_key_env="OPENCODE_GO_API_KEY",
        base_url="https://opencode.ai/zen/go/v1",
        prefer="chat",
    )
    added = opencode_go_model_row(
        "hy4-flash",
        chat_status=200,
        messages_status=404,
        api_key_env="OPENCODE_GO_API_KEY",
        base_url="https://opencode.ai/zen/go/v1",
        prefer="chat",
    )

    write_opencode_go_models(
        settings,
        [fresh, added],
        listed_ids=["glm-5.3", "hy4-flash", "text-embedding-3-small"],
    )

    rows = json.loads(settings.read_text())["models"]
    assert [row["model"] for row in rows] == ["manual", "glm-5.3", "hy4-flash"]
    glm = rows[1]
    assert glm["max_context_limit"] == 1000000
    assert glm["base_url"] == "https://opencode.ai/inference/go/openai/v1"
    assert glm["api_key_env"] == "OPENCODE_API_KEY"
    assert glm["no_image_support"] is False
    assert glm["display_name"] == "OpenCode Go — GLM-5.3"
    assert rows[2]["slug"] == "ocgo-hy4-flash"


def test_reconcile_opencode_go_settings_prunes_and_adds(monkeypatch, tmp_path):
    from codex_shim.opencode_go import reconcile_opencode_go_settings

    monkeypatch.setenv("OPENCODE_API_KEY", "oc-live")
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "ocgo-beam-free",
                        "model": "beam-free",
                        "display_name": "OpenCode Go — Beam Free",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://opencode.ai/inference/go/openai/v1",
                        "api_key_env": "OPENCODE_API_KEY",
                        "generated_by": "local OpenCode Go catalog",
                    },
                    {
                        "slug": "ocgo-hy4",
                        "model": "hy4",
                        "display_name": "OpenCode Go — Hy4",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://opencode.ai/inference/go/openai/v1",
                        "api_key_env": "OPENCODE_API_KEY",
                        "max_context_limit": 1048576,
                        "generated_by": "local OpenCode Go catalog",
                    },
                ]
            }
        )
    )
    monkeypatch.setattr(
        "codex_shim.opencode_go.fetch_opencode_go_model_ids",
        lambda *_args, **_kwargs: ["hy4", "hy4-flash", "text-embedding-3-small"],
    )
    monkeypatch.setattr(
        "codex_shim.opencode_go.probe_chat_model",
        lambda _base, _key, model, **_kwargs: 200 if model == "hy4-flash" else 400,
    )
    monkeypatch.setattr(
        "codex_shim.opencode_go.probe_messages_model",
        lambda *_args, **_kwargs: 400,
    )

    result = reconcile_opencode_go_settings(settings, probe=True)

    assert result is not None
    rows = json.loads(settings.read_text())["models"]
    assert [row["model"] for row in rows] == ["hy4", "hy4-flash"]
    assert rows[0]["max_context_limit"] == 1048576
    assert rows[1]["base_url"] == "https://opencode.ai/inference/go/openai/v1"
    assert rows[1]["display_name"] == "OpenCode Go — Hy4 Flash"
    assert rows[1]["api_key_env"] == "OPENCODE_API_KEY"


def test_reconcile_opencode_go_settings_lists_without_probing(monkeypatch, tmp_path):
    from codex_shim.opencode_go import reconcile_opencode_go_settings

    monkeypatch.setenv("OPENCODE_API_KEY", "oc-live")
    settings = tmp_path / "models.json"
    settings.write_text(json.dumps({"models": []}))
    monkeypatch.setattr(
        "codex_shim.opencode_go.fetch_opencode_go_model_ids",
        lambda *_args, **_kwargs: ["hy4", "text-embedding-3-small"],
    )

    def forbid(*_args, **_kwargs):
        raise AssertionError("reconcile sent an inference request")

    monkeypatch.setattr("codex_shim.opencode_go.probe_chat_model", forbid)
    monkeypatch.setattr("codex_shim.opencode_go.probe_messages_model", forbid)

    result = reconcile_opencode_go_settings(settings)

    assert result is not None
    assert [row["model"] for row in json.loads(settings.read_text())["models"]] == [
        "hy4",
        "text-embedding-3-small",
    ]
    assert all(row["provider"] == "generic-chat-completion-api" for row in json.loads(settings.read_text())["models"])


def test_write_opencode_go_models_preserves_legacy_custom_models_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "ocgo-secret")
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {"model": "legacy", "provider": "openai", "baseUrl": "http://legacy/v1", "apiKey": "k"},
                ]
            }
        )
    )

    write_opencode_go_models(
        settings,
        [
            opencode_go_model_row(
                "glm-5.1",
                chat_status=200,
                messages_status=200,
                api_key_env="OPENCODE_GO_API_KEY",
                base_url="https://opencode.ai/zen/go/v1",
                prefer="chat",
            )
        ],
    )

    on_disk = json.loads(settings.read_text())
    assert "customModels" in on_disk
    assert "models" not in on_disk
    assert [row["model"] for row in on_disk["customModels"]] == ["legacy", "glm-5.1"]


def test_refresh_opencode_go_cli_writes_discovered_models(monkeypatch, tmp_path, capsys):
    settings = tmp_path / "models.json"
    runtime = tmp_path / "runtime"
    codex_home = tmp_path / "codex"
    monkeypatch.setattr(cli, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cli, "CATALOG_PATH", runtime / "custom_model_catalog.json")
    monkeypatch.setattr(cli, "CONFIG_PATH", runtime / "config.toml")
    monkeypatch.setattr(cli, "DESKTOP_CATALOG_PATH", codex_home / "custom_model_catalog.json")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "ocgo-secret")
    monkeypatch.setattr("codex_shim.opencode_go.fetch_opencode_go_model_ids", lambda *_args, **_kwargs: ["glm-5.1", "qwen3.7-max"])

    probes = {"n": 0}

    def chat(_base, _key, model, **_kwargs):
        probes["n"] += 1
        return 401 if model == "qwen3.7-max" else 200

    def messages(_base, _key, _model, **_kwargs):
        probes["n"] += 1
        return 200

    monkeypatch.setattr("codex_shim.opencode_go.probe_chat_model", chat)
    monkeypatch.setattr("codex_shim.opencode_go.probe_messages_model", messages)

    assert cli.main(["--settings", str(settings), "opencode-go", "refresh"]) == 0
    assert probes["n"] == 0
    listed = ModelSettings(settings).load()
    assert [(model.slug, model.provider) for model in listed] == [
        ("ocgo-glm-5-1", "generic-chat-completion-api"),
        ("ocgo-qwen3-7-max", "generic-chat-completion-api"),
    ]

    assert cli.main(["--settings", str(settings), "opencode-go", "refresh", "--probe"]) == 0
    assert probes["n"] == 4

    out = capsys.readouterr().out
    assert "Refreshed 2 OpenCode Go models" in out
    assert "ocgo-glm-5-1" in out
    assert "ocgo-qwen3-7-max" in out
    models = ModelSettings(settings).load()
    assert [(model.slug, model.provider) for model in models] == [
        ("ocgo-glm-5-1", "generic-chat-completion-api"),
        ("ocgo-qwen3-7-max", "anthropic"),
    ]
    desktop_catalog = codex_home / "custom_model_catalog.json"
    assert desktop_catalog.exists()
    assert "ocgo-glm-5-1" in desktop_catalog.read_text()


def test_ollama_launch_models_schema_loads(tmp_path):
    settings = tmp_path / "ollama-launch-models.json"
    settings.write_text(
        json.dumps(
            {
                "launchModels": [
                    "llama3.2",
                    {"model": "qwen2.5-coder:14b", "name": "Qwen Coder", "provider": "ollama"},
                    {"model": "deepseek-r1", "baseURL": "http://localhost:11434/v1"},
                ]
            }
        )
    )

    models = ModelSettings(settings).load()

    assert [model.slug for model in models] == ["deepseek-r1", "llama3-2", "qwen2-5-coder-14b"]
    assert [model.provider for model in models] == ["generic-chat-completion-api"] * 3
    assert [model.base_url for model in models] == [
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.1:11434/v1",
    ]


def test_sort_catalog_entries_orders_by_slug():
    entries = [
        {"slug": "zebra-model"},
        {"slug": "alpha-model"},
        {"slug": "middle-model"},
    ]
    assert [entry["slug"] for entry in sort_catalog_entries(entries)] == [
        "alpha-model",
        "middle-model",
        "zebra-model",
    ]


def test_assign_catalog_display_priorities_orders_byok_alphabetically():
    from codex_shim.settings import ShimModel

    models = [
        ShimModel(
            slug="zulu",
            model="zulu",
            display_name="Zulu",
            provider="openai",
            base_url="http://example.invalid/v1",
            api_key="k",
        ),
        ShimModel(
            slug="alpha",
            model="alpha",
            display_name="Alpha",
            provider="openai",
            base_url="http://example.invalid/v1",
            api_key="k",
        ),
    ]
    tiered = [(CATALOG_TIER_BYOK, catalog_entry(model)) for model in models]
    entries = assign_catalog_display_priorities(tiered)
    byok = [entry for entry in entries if entry["slug"] in {"alpha", "zulu"}]
    assert [entry["slug"] for entry in byok] == ["alpha", "zulu"]
    assert [entry["priority"] for entry in byok] == [100, 101]


def test_write_catalog_orders_models_by_slug(tmp_path, auth_missing):
    from codex_shim.settings import ShimModel

    models = [
        ShimModel(
            slug="zulu",
            model="zulu",
            display_name="Zulu",
            provider="openai",
            base_url="http://example.invalid/v1",
            api_key="k",
        ),
        ShimModel(
            slug="alpha",
            model="alpha",
            display_name="Alpha",
            provider="openai",
            base_url="http://example.invalid/v1",
            api_key="k",
        ),
    ]
    catalog_path = tmp_path / "catalog.json"
    write_catalog(models, catalog_path)
    payload = json.loads(catalog_path.read_text())
    slugs = [entry["slug"] for entry in payload["models"]]
    assert slugs == ["alpha", "zulu"]
    priorities = {entry["slug"]: entry["priority"] for entry in payload["models"]}
    assert priorities["alpha"] < priorities["zulu"]


def test_catalog_preserves_context_and_visibility():
    model = ModelSettingsFixture.one()
    entry = catalog_entry(model)
    assert entry["slug"] == "claude-opus"
    assert entry["visibility"] == "list"
    assert entry["context_window"] == 200000
    assert "free" in entry["available_in_plans"]
    assert entry["supports_reasoning_summaries"] is False
    assert entry["default_reasoning_summary"] == "none"
    assert not entry.get("use_responses_lite")


def test_catalog_ox_alpha_uses_1m_context_and_does_not_auto_compact_at_128k():
    from dataclasses import replace

    base = ModelSettingsFixture.one()
    nous = replace(
        base,
        slug="nous-stealth-ox-alpha",
        model="stealth/ox-alpha",
        display_name="Nous Portal — Stealth Ox Alpha",
        max_context_limit=None,
    )
    zen = replace(
        base,
        slug="oc-free-x-preview-f-free",
        model="x-preview-f-free",
        display_name="OpenCode Zen (free) — X Preview F (free)",
        max_context_limit=None,
    )
    for model in (nous, zen):
        entry = catalog_entry(model)
        assert entry["context_window"] == 1_048_576
        assert entry["max_context_window"] == 1_048_576
        assert entry["auto_compact_token_limit"] == 838_860
        assert entry["auto_compact_token_limit"] > 200_000


def test_catalog_enables_reasoning_summaries_when_requested():
    model = ModelSettingsFixture.one()
    model = replace(model, supports_reasoning_summaries=True)
    entry = catalog_entry(model)
    assert entry["supports_reasoning_summaries"] is True
    assert entry["default_reasoning_summary"] == "auto"
    assert entry.get("reasoning_summary_format", "none") == "none"


def test_default_missing_settings_allows_chatgpt_only(monkeypatch, tmp_path):
    missing = tmp_path / "missing-default.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_SETTINGS", missing)
    assert ModelSettings().load() == []


def test_cli_load_models_missing_custom_settings_has_actionable_error(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit) as exc:
        cli._load_models(missing)
    assert "Settings file not found" in str(exc.value)
    assert "--settings /path/to/models.json" in str(exc.value)


def test_cli_resolves_chatgpt_passthrough_slug_when_auth_present(auth_present):
    assert cli._resolve_model_slug([], "codex-gpt-5-5") == "codex-gpt-5-5"
    assert cli._resolve_model_slug([], "gpt-5.5") == "codex-gpt-5-5"
    assert cli._resolve_model_slug([], "openai-gpt-5-5") == "codex-gpt-5-5"


def test_cli_rejects_chatgpt_passthrough_slug_when_auth_missing(auth_missing):
    with pytest.raises(SystemExit) as exc:
        cli._resolve_model_slug([], "gpt-5.5")
    assert "codex login" in str(exc.value)


def test_list_models_includes_chatgpt_passthrough_when_auth_present(monkeypatch, capsys, auth_present):
    monkeypatch.setattr(cli, "_load_models", lambda _settings_path: [])
    assert cli.list_models("unused") == 0
    assert "codex-gpt-5-5" in capsys.readouterr().out


def test_list_models_hides_chatgpt_passthrough_when_auth_missing(monkeypatch, capsys, auth_missing):
    monkeypatch.setattr(cli, "_load_models", lambda _settings_path: [])
    assert cli.list_models("unused") == 1
    out = capsys.readouterr()
    assert "gpt-5.5" not in out.out
    assert "codex login" in out.err


def test_cli_load_models_invalid_json_has_actionable_error(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{")
    with pytest.raises(SystemExit) as exc:
        cli._load_models(settings)
    assert "Settings file is not valid JSON" in str(exc.value)


def test_chatgpt_passthrough_available_requires_access_token(tmp_path):
    missing = tmp_path / "missing.json"
    assert chatgpt_passthrough_available(missing) is False
    no_tokens = tmp_path / "no-tokens.json"
    no_tokens.write_text(json.dumps({}))
    assert chatgpt_passthrough_available(no_tokens) is False
    empty_token = tmp_path / "empty.json"
    empty_token.write_text(json.dumps({"tokens": {"access_token": ""}}))
    assert chatgpt_passthrough_available(empty_token) is False
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({"tokens": {"access_token": "x"}}))
    assert chatgpt_passthrough_available(valid) is True


def test_write_catalog_omits_gpt55_when_auth_missing(tmp_path, auth_missing):
    catalog_path = tmp_path / "catalog.json"
    write_catalog([], catalog_path)
    data = json.loads(catalog_path.read_text())
    assert data == {"models": []}


def test_write_catalog_without_sources_serves_only_route_default(tmp_path, auth_present, monkeypatch):
    missing_cache = tmp_path / "missing-models-cache.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", missing_cache)
    catalog_path = tmp_path / "catalog.json"
    write_catalog([], catalog_path)
    data = json.loads(catalog_path.read_text())
    # Live sources only: no invented model rows, but the passthrough route
    # default stays usable so a passthrough-only install keeps working.
    assert [model["slug"] for model in data["models"]] == ["codex-gpt-5-5"]
    assert not data["models"][0].get("use_responses_lite")


def test_write_catalog_enables_chatgpt_passthrough_websockets(tmp_path, auth_present, monkeypatch):
    cache = tmp_path / "models-cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-5.5",
                        "display_name": "GPT-5.5",
                        "visibility": "list",
                        "prefer_websockets": True,
                    }
                ]
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", cache)

    catalog_path = tmp_path / "catalog.json"
    write_catalog([], catalog_path)

    data = json.loads(catalog_path.read_text())
    [entry] = data["models"]
    assert entry["slug"] == "codex-gpt-5-5"
    assert entry["prefer_websockets"] is True


def test_write_catalog_byok_does_not_set_use_responses_lite(tmp_path, auth_present, monkeypatch):
    cache = tmp_path / "models-cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {"slug": "gpt-5.5", "display_name": "GPT-5.5", "visibility": "list"},
                    {"slug": "gpt-6-astra", "display_name": "GPT-6-Astra", "visibility": "list"},
                ]
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", cache)
    models = ModelSettingsFixture.one()
    models = [models]
    catalog_path = tmp_path / "catalog.json"
    write_catalog(models, catalog_path)
    data = json.loads(catalog_path.read_text())
    by_slug = {entry["slug"]: entry for entry in data["models"]}
    assert not by_slug["claude-opus"].get("use_responses_lite")
    assert not by_slug["codex-gpt-5-5"].get("use_responses_lite")
    assert not by_slug["codex-gpt-6-astra"].get("use_responses_lite")


def test_load_passthrough_error_fallback_accepts_map_and_shorthand(tmp_path):
    mapped = tmp_path / "mapped.json"
    mapped.write_text(
        json.dumps({"passthrough_error_fallback": {"gpt-5.4-mini": "or-free-router"}})
    )
    assert load_passthrough_error_fallback(mapped) == {"gpt-5.4-mini": "or-free-router"}

    shorthand = tmp_path / "shorthand.json"
    shorthand.write_text(json.dumps({"passthrough_error_fallback": "or-free-router"}))
    assert load_passthrough_error_fallback(shorthand) == {
        slug: "or-free-router" for slug in DEFAULT_PASSTHROUGH_ERROR_FALLBACK_SOURCES
    }


def test_passthrough_error_fallback_requires_usable_target(tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "passthrough_error_fallback": {"gpt-5.4-mini": "or-free-router"},
                "models": [
                    {
                        "model": "openrouter/free",
                        "slug": "or-free-router",
                        "display_name": "OpenRouter Free",
                        "provider": "generic-chat-completion-api",
                        "base_url": "https://openrouter.ai/api/v1",
                        "api_key": "secret",
                    }
                ],
            }
        )
    )
    assert ModelSettings(settings).passthrough_error_fallback() == {
        "gpt-5.4-mini": "or-free-router"
    }


def test_managed_config_escapes_windows_catalog_path(monkeypatch):
    desktop_catalog = r"C:\Users\User\.codex\custom_model_catalog.json"
    monkeypatch.setattr(cli, "DESKTOP_CATALOG_PATH", Path(desktop_catalog))
    top_block, _ = cli._managed_config_blocks("vendor\\model", 8765)
    assert 'model = "vendor\\\\model"' in top_block
    assert 'model_provider = "openai"' in top_block
    assert 'openai_base_url = "http://127.0.0.1:8765/v1"' in top_block
    assert 'model_catalog_json = "C:\\\\Users\\\\User\\\\.codex\\\\custom_model_catalog.json"' in top_block
    assert "[model_providers.codex_shim]" not in top_block
    assert "supports_websockets" not in top_block


def test_install_codex_config_is_idempotent(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "llama3.2", "display_name": "Llama", "provider": "generic-chat-completion-api", "base_url": "http://127.0.0.1:11434/v1"}
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")

    cli.install_codex_config(settings, 8765, "llama3.2")
    cli.install_codex_config(settings, 8765, "llama3.2")

    text = config_path.read_text()
    assert "[model_providers.codex_shim]" not in text
    assert text.count('model_provider = "openai"') == 1
    assert text.count('openai_base_url = "http://127.0.0.1:8765/v1"') == 1
    assert "supports_websockets" not in text
    assert text.count("model_catalog_json") == 1
    assert text.count("[features]") == 1
    assert text.count("tool_search_always_defer_mcp_tools = true") == 1
    assert "enable_request_compression" not in text


def test_install_codex_config_migrates_legacy_thread_provider_rows(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "llama3.2", "display_name": "Llama", "provider": "generic-chat-completion-api", "base_url": "http://127.0.0.1:11434/v1"}
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    calls = []

    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")
    monkeypatch.setattr(
        cli,
        "migrate_thread_providers",
        lambda: calls.append(True) or {"updated": 2, "databases": {"state_5.sqlite": 2}},
    )

    cli.install_codex_config(settings, 8765, "llama3.2")

    assert calls == [True]


def test_install_and_restore_manage_tool_search_feature_flag(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "llama3.2", "display_name": "Llama", "provider": "generic-chat-completion-api", "base_url": "http://127.0.0.1:11434/v1"}
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        "[features]\n"
        "multi_agent = true\n"
        "tool_search_always_defer_mcp_tools = false\n"
    )
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")

    cli.install_codex_config(settings, 8765, "llama3.2")
    installed = config_path.read_text()
    assert cli.PREVIOUS_FEATURES_PREFIX in installed
    assert installed.count("tool_search_always_defer_mcp_tools = true") == 1
    user_features = cli._extract_section_key_lines(
        cli._remove_managed_config(installed),
        cli.MANAGED_FEATURES_SECTION,
        cli.MANAGED_FEATURE_KEYS,
    )
    assert "tool_search_always_defer_mcp_tools" not in user_features
    assert "multi_agent = true" in installed

    cli.restore_codex_config()
    restored = config_path.read_text().rstrip() + "\n"
    assert restored == (
        "[features]\n"
        "multi_agent = true\n"
        "tool_search_always_defer_mcp_tools = false\n"
    )


def test_install_fixes_duplicate_features_section(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "llama3.2", "display_name": "Llama", "provider": "generic-chat-completion-api", "base_url": "http://127.0.0.1:11434/v1"}
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        "[features]\n"
        "multi_agent = true\n"
        "tool_search_always_defer_mcp_tools = true\n"
        "\n"
        "# >>> codex-shim managed >>>\n"
        "[features]\n"
        "tool_search_always_defer_mcp_tools = true\n"
        "# <<< codex-shim managed <<<\n"
    )
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")

    cli.install_codex_config(settings, 8765, "llama3.2")
    installed = config_path.read_text()
    assert installed.count("[features]") == 1
    features_body = installed.split("[features]", 1)[1]
    assert features_body.count("tool_search_always_defer_mcp_tools = true") == 1
    assert cli.MANAGED_BEGIN in installed
    user_features = cli._extract_section_key_lines(
        cli._remove_managed_config(installed),
        cli.MANAGED_FEATURES_SECTION,
        cli.MANAGED_FEATURE_KEYS,
    )
    assert "tool_search_always_defer_mcp_tools" not in user_features


def test_install_sets_tool_search_feature_when_missing(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "llama3.2", "display_name": "Llama", "provider": "generic-chat-completion-api", "base_url": "http://127.0.0.1:11434/v1"}
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text("[features]\napps = true\n")
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")

    cli.install_codex_config(settings, 8765, "llama3.2")
    installed = config_path.read_text()
    assert "tool_search_always_defer_mcp_tools = true" in installed
    assert cli.PREVIOUS_FEATURES_PREFIX not in installed

    cli.restore_codex_config()
    restored = config_path.read_text().rstrip() + "\n"
    assert restored == "[features]\napps = true\n"


def test_install_and_restore_preserve_displaced_top_level_config(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {"model": "llama3.2", "display_name": "Llama", "provider": "generic-chat-completion-api", "base_url": "http://127.0.0.1:11434/v1"}
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        'model = "gpt-5.5"\n'
        'model_provider = "openai"\n'
        'model_catalog_json = "/tmp/catalog.json"\n'
        '\n[profiles.dev]\nmodel = "profile-model"\n'
    )
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")

    cli.install_codex_config(settings, 8765, "llama3.2")
    installed = config_path.read_text()
    assert cli.PREVIOUS_TOP_LEVEL_PREFIX in installed
    previous_payload = json.loads(
        next(
            line[len(cli.PREVIOUS_TOP_LEVEL_PREFIX) :]
            for line in installed.splitlines()
            if line.strip().startswith(cli.PREVIOUS_TOP_LEVEL_PREFIX)
        )
    )
    assert previous_payload == {
        "model": '"gpt-5.5"',
        "model_provider": '"openai"',
        "model_catalog_json": '"/tmp/catalog.json"',
    }
    assert '\nmodel = "llama3-2"\n' in installed
    assert installed.count('model_provider = "openai"') == 1
    assert 'openai_base_url = "http://127.0.0.1:8765/v1"' in installed
    assert "supports_websockets" not in installed
    assert "enable_request_compression" not in installed
    assert 'model = "gpt-5.5"' not in installed
    assert 'model_catalog_json = "/tmp/catalog.json"' not in installed
    assert '[profiles.dev]\nmodel = "profile-model"' in installed

    cli.restore_codex_config()
    restored = config_path.read_text().rstrip() + "\n"
    assert restored == (
        'model = "gpt-5.5"\n'
        'model_provider = "openai"\n'
        'model_catalog_json = "/tmp/catalog.json"\n'
        '[profiles.dev]\nmodel = "profile-model"\n'
    )


def test_restore_reads_legacy_full_line_previous_top_level_metadata(monkeypatch, tmp_path):
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        f"{cli.MANAGED_BEGIN}\n"
        '# codex-shim previous-top-level = {"model": "model = \\"gpt-5.5\\""}\n'
        'model = "codex-gpt-5-5"\n'
        'model_provider = "openai"\n'
        'openai_base_url = "http://127.0.0.1:8765/v1"\n'
        f"{cli.MANAGED_END}\n"
        "\n"
        "[features]\n"
        "apps = true\n"
    )
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / "backup.toml")

    cli.restore_codex_config()
    restored = config_path.read_text().rstrip() + "\n"
    assert restored == 'model = "gpt-5.5"\n[features]\napps = true\n'


def test_install_and_restore_preserve_openai_base_url(monkeypatch, tmp_path):
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model": "llama3.2",
                        "display_name": "Llama",
                        "provider": "generic-chat-completion-api",
                        "base_url": "http://127.0.0.1:11434/v1",
                    }
                ]
            }
        )
    )
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        'model = "gpt-5.5"\n'
        'openai_base_url = "https://api.openai.com/v1"\n'
    )
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path / ".codex-shim")
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)
    monkeypatch.setattr(cli, "CODEX_CONFIG_BACKUP_PATH", tmp_path / ".codex-shim" / "config.toml.before-codex-shim")

    cli.install_codex_config(settings, 8765, "llama3.2")
    cli.restore_codex_config()
    restored = config_path.read_text().rstrip() + "\n"
    assert restored == (
        'model = "gpt-5.5"\n'
        'openai_base_url = "https://api.openai.com/v1"\n'
    )


def test_current_managed_model_ignores_user_top_level_and_stale_managed(monkeypatch, tmp_path, auth_missing):
    config_path = tmp_path / ".codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        'model = "user-top"\n'
        f'{cli.MANAGED_BEGIN}\n'
        'model = "stale-managed"\n'
        f'{cli.MANAGED_END}\n'
    )
    monkeypatch.setattr(cli, "CODEX_CONFIG_PATH", config_path)

    model = ModelSettingsFixture.one()
    assert cli._current_managed_model() == "stale-managed"
    assert cli._resolve_model_slug([model], None) == "claude-opus"


def test_loopback_no_proxy_adds_upper_and_lowercase_entries():
    env = cli._with_loopback_no_proxy({"NO_PROXY": "example.com,localhost"})

    assert env["NO_PROXY"] == "example.com,localhost,127.0.0.1,::1"
    assert env["no_proxy"] == "127.0.0.1,localhost,::1"


def test_patch_app_fails_off_macos(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "win32")

    assert cli.patch_codex_app() == 1
    assert "macOS-only" in capsys.readouterr().err


def test_restore_app_fails_off_macos(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "platform", "linux")

    assert cli.restore_codex_app_bundle() == 1
    assert "macOS-only" in capsys.readouterr().err


def _make_picker_bundle(
    vars_uo: str = "u",
    vars_c: str = "c",
    vars_o: str = "a",
    vars_d: str = "f",
) -> str:
    """Old-style bundle: filter lives in model-queries-*.js inline as
    `let u=c.useHiddenModels&&o!==`amazonBedrock`,d;`. Followed by a
    forEach so the APPLIED marker (which sniffs for `=!1[,;]...forEach`) can
    confirm idempotency after patching.
    """
    return (
        f"prefix let {vars_uo}={vars_c}.useHiddenModels&&{vars_o}!==`amazonBedrock`,{vars_d};"
        f"return models.forEach(n=>{{}}) suffix"
    )


def _make_new_picker_bundle(
    vars_s: str = "s",
    vars_i: str = "i",
    vars_e: str = "e",
) -> str:
    """New-style bundle: filter helper extracted into
    models-and-reasoning-efforts-*.js with a bare-identifier RHS:
    `s=i&&e!==`amazonBedrock`;` (note: no `let`, terminator is `;`)."""
    return (
        f"function p(){{let a=[],o=null,{vars_s}={vars_i}&&{vars_e}!==`amazonBedrock`;"
        f"return r.forEach(n=>{{if({vars_s}?t.has(n.model):!n.hidden){{}}}})}}"
    )


def _make_sidebar_bundle(sk: str = "ye", model_providers: str = "null") -> str:
    return (
        "prefix listRecentThreads({cursor:e,limit:t})"
        "{return this.params.requestClient.sendRequest(`thread/list`,"
        "{limit:t,cursor:e,sortKey:this.recentConversationSortKey,"
        f"modelProviders:{model_providers},archived:!1,sourceKinds:{sk}}})}}"
        " suffix"
    )


def test_desktop_bundle_patch_applies_model_picker_and_sidebar(tmp_path):
    assets = tmp_path / "webview" / "assets"
    assets.mkdir(parents=True)
    model_bundle = assets / "model-queries-test.js"
    sidebar_bundle = assets / "app-server-manager-signals-test.js"
    model_bundle.write_text(_make_picker_bundle())
    sidebar_bundle.write_text(_make_sidebar_bundle())

    assert cli._patch_codex_desktop_bundles(tmp_path) is True
    assert "let u=!1,f;" in model_bundle.read_text()
    assert "modelProviders:[],archived:!1,sourceKinds:ye" in sidebar_bundle.read_text()
    assert cli._patch_codex_desktop_bundles(tmp_path) is False


def test_desktop_bundle_patch_handles_renamed_minifier_locals(tmp_path):
    """Older Codex Desktop builds shuffle obfuscated variable names; the regex
    needles must still match and preserve those names in the replacement."""
    assets = tmp_path / "webview" / "assets"
    assets.mkdir(parents=True)
    model_bundle = assets / "model-queries-test.js"
    sidebar_bundle = assets / "app-server-manager-signals-test.js"
    model_bundle.write_text(_make_picker_bundle(vars_o="o", vars_d="d"))
    sidebar_bundle.write_text(_make_sidebar_bundle(sk="ke"))

    assert cli._patch_codex_desktop_bundles(tmp_path) is True
    assert "let u=!1,d;" in model_bundle.read_text()
    assert "modelProviders:[],archived:!1,sourceKinds:ke" in sidebar_bundle.read_text()


def test_desktop_bundle_patch_handles_extracted_filter_helper(tmp_path):
    """Recent Codex Desktop builds factor the filter into
    models-and-reasoning-efforts-*.js with a bare-identifier RHS (no `let`,
    `;` terminator). Sidebar is already shipped with `modelProviders:[]`, so
    the sidebar patch should report idempotent."""
    assets = tmp_path / "webview" / "assets"
    assets.mkdir(parents=True)
    new_picker = assets / "models-and-reasoning-efforts-test.js"
    sidebar = assets / "app-server-manager-signals-test.js"
    new_picker.write_text(_make_new_picker_bundle())
    sidebar.write_text(_make_sidebar_bundle(model_providers="[]", sk="pe"))

    assert cli._patch_codex_desktop_bundles(tmp_path) is True
    assert "s=!1;" in new_picker.read_text()
    assert "amazonBedrock" not in new_picker.read_text()
    assert "modelProviders:[],archived:!1,sourceKinds:pe" in sidebar.read_text()
    assert cli._patch_codex_desktop_bundles(tmp_path) is False


def test_desktop_bundle_patch_fails_when_sidebar_needle_is_missing(tmp_path):
    assets = tmp_path / "webview" / "assets"
    assets.mkdir(parents=True)
    (assets / "model-queries-test.js").write_text(_make_picker_bundle())
    (assets / "app-server-manager-signals-test.js").write_text("different build")

    assert cli._patch_codex_desktop_bundles(tmp_path) is None


def test_update_app_asar_integrity_uses_asar_json_header_hash(tmp_path):
    header_json = b'{"files":{"x":{"offset":"0","size":1}}}'
    app_asar = tmp_path / "app.asar"
    app_asar.write_bytes(struct.pack("<4I", 4, len(header_json), 0, len(header_json)) + header_json + b"x")
    info_plist = tmp_path / "Info.plist"
    info_plist.write_bytes(
        plistlib.dumps({"ElectronAsarIntegrity": {"Resources/app.asar": {"hash": "old"}}})
    )

    cli._update_app_asar_integrity(app_asar, info_plist)

    data = plistlib.loads(info_plist.read_bytes())
    assert data["ElectronAsarIntegrity"]["Resources/app.asar"]["hash"] == hashlib.sha256(header_json).hexdigest()


class ModelSettingsFixture:
    @staticmethod
    def one():
        import tempfile
        from pathlib import Path

        path = Path(tempfile.mkdtemp()) / "settings.json"
        path.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model": "claude-opus",
                            "display_name": "Claude Opus",
                            "provider": "anthropic",
                            "base_url": "http://anthropic",
                            "apiKey": "stub",
                            "max_context_limit": 200000,
                        }
                    ]
                }
            )
        )
        return ModelSettings(path).load()[0]


def test_catalog_entry_uses_discovered_reasoning_efforts_and_modalities():
    from codex_shim.settings import ShimModel

    model = ShimModel(
        slug="nous-stealth-ox-alpha",
        model="stealth/ox-alpha",
        display_name="Nous Portal — Ox Alpha",
        provider="generic-chat-completion-api",
        base_url="https://inference-api.nousresearch.com/v1",
        api_key="k",
        max_context_limit=1_048_576,
        max_output_tokens=131_072,
        supports_reasoning_summaries=True,
        raw={
            "discovered": True,
            "discover_kind": "nous",
            "upstream_name": "Ox Alpha",
            "upstream_description": "Multimodal reasoning model for visual analysis, planning, and tool use",
            "reasoning_efforts": ["low", "high", "max"],
            "input_modalities": ["text", "image", "video"],
        },
    )
    entry = catalog_entry(model)
    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == [
        "low",
        "high",
        "max",
    ]
    assert entry["default_reasoning_level"] == "high"
    assert entry["input_modalities"] == ["text", "image"]
    assert "visual analysis" in entry["description"]
    assert entry["supports_reasoning_summaries"] is True


def test_catalog_entry_without_upstream_metadata_stubs_desktop_reasoning_levels():
    from codex_shim.catalog import _finalize_catalog_entry
    from codex_shim.settings import ShimModel

    model = ShimModel(
        slug="or-openrouter-free",
        model="openrouter/free",
        display_name="OpenRouter — Free",
        provider="generic-chat-completion-api",
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
    )
    entry = catalog_entry(model)
    # Catalog JSON only: CLI/Desktop ModelInfo requires the key, and Desktop's
    # picker wants real effort rows. Discovery still stores no invented list.
    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == [
        "low",
        "medium",
        "high",
    ]
    assert entry["default_reasoning_level"] == "medium"
    assert entry["input_modalities"] == ["text", "image"]

    empty = catalog_entry(
        ShimModel(
            slug="nvidia-text-only",
            model="nvidia/text-only",
            display_name="NVIDIA — Text Only",
            provider="generic-chat-completion-api",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="k",
            raw={"reasoning_efforts": [], "reasoning": True},
        )
    )
    assert [level["effort"] for level in empty["supported_reasoning_levels"]] == [
        "low",
        "medium",
        "high",
    ]
    assert empty["default_reasoning_level"] == "medium"

    passthrough = _finalize_catalog_entry(
        {"slug": "codex-gpt-5-6-sol"},
        tier="chatgpt",
        context_settings=None,
    )
    assert [level["effort"] for level in passthrough["supported_reasoning_levels"]] == [
        "low",
        "medium",
        "high",
    ]
    assert passthrough["default_reasoning_level"] == "medium"

    ox = _finalize_catalog_entry(
        {
            "slug": "nous-stealth-ox-alpha",
            "supported_reasoning_levels": [
                {"effort": "low", "description": "Faster, lighter reasoning"},
                {"effort": "high", "description": "Deeper reasoning"},
                {"effort": "max", "description": "Maximum reasoning depth for the hardest problems"},
            ],
        },
        tier="byok",
        context_settings=None,
    )
    assert [level["effort"] for level in ox["supported_reasoning_levels"]] == [
        "low",
        "high",
        "max",
    ]
    assert ox["default_reasoning_level"] == "high"


def test_write_catalog_requires_default_reasoning_level_in_effort_list(tmp_path, auth_missing):
    from codex_shim.catalog import _validate_catalog_file_models
    from codex_shim.settings import ShimModel

    catalog_path = tmp_path / "custom_model_catalog.json"
    write_catalog(
        [
            ShimModel(
                slug="or-openrouter-free",
                model="openrouter/free",
                display_name="OpenRouter — Free",
                provider="generic-chat-completion-api",
                base_url="https://openrouter.ai/api/v1",
                api_key="k",
            )
        ],
        catalog_path,
    )
    payload = json.loads(catalog_path.read_text())
    for entry in payload["models"]:
        levels = entry["supported_reasoning_levels"]
        assert levels
        efforts = [level["effort"] for level in levels]
        assert entry["default_reasoning_level"] in efforts

    with pytest.raises(ValueError, match="default_reasoning_level is required"):
        _validate_catalog_file_models(
            [
                {
                    "slug": "broken",
                    "supported_reasoning_levels": [
                        {"effort": "low", "description": "x"},
                    ],
                }
            ]
        )
    with pytest.raises(ValueError, match="not in"):
        _validate_catalog_file_models(
            [
                {
                    "slug": "broken-default",
                    "supported_reasoning_levels": [
                        {"effort": "low", "description": "x"},
                        {"effort": "high", "description": "y"},
                    ],
                    "default_reasoning_level": "medium",
                }
            ]
        )


def test_codex_cli_parses_catalog_with_stubbed_default_and_levels(tmp_path, auth_missing):
    import json
    import shutil
    import subprocess

    if shutil.which("codex") is None:
        pytest.skip("codex CLI is not installed")

    from codex_shim.settings import ShimModel

    catalog_path = tmp_path / "custom_model_catalog.json"
    write_catalog(
        [
            ShimModel(
                slug="or-openrouter-free",
                model="openrouter/free",
                display_name="OpenRouter — Free",
                provider="generic-chat-completion-api",
                base_url="https://openrouter.ai/api/v1",
                api_key="k",
            )
        ],
        catalog_path,
    )
    raw = subprocess.check_output(
        ["codex", "debug", "models", "-c", f'model_catalog_json="{catalog_path}"'],
        text=True,
    )
    parsed = json.loads(raw[raw.find("{") :])
    entry = next(model for model in parsed["models"] if model["slug"] == "or-openrouter-free")
    assert entry["default_reasoning_level"] == "medium"
    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == [
        "low",
        "medium",
        "high",
    ]


def test_catalog_entry_keeps_only_desktop_input_modalities():
    from codex_shim.catalog import _finalize_catalog_entry
    from codex_shim.settings import ShimModel

    model = ShimModel(
        slug="or-multimodal",
        model="vendor/multimodal",
        display_name="OpenRouter — Multimodal",
        provider="generic-chat-completion-api",
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        raw={"input_modalities": ["video", "text", "pdf", "audio", "image", "video"]},
    )
    entry = catalog_entry(model)
    assert entry["input_modalities"] == ["text", "audio", "image"]

    passthrough = _finalize_catalog_entry(
        {"slug": "codex-gpt-5-6-sol", "input_modalities": ["text", "image", "video"]},
        tier="chatgpt",
        context_settings=None,
    )
    assert passthrough["input_modalities"] == ["text", "image"]


def test_catalog_reasoning_and_context_helpers(tmp_path):
    from types import SimpleNamespace

    from codex_shim.catalog import (
        _catalog_file_default_reasoning_level,
        _default_context,
        _desktop_input_modalities,
        _guess_reasoning_effort,
        _reasoning_effort,
        write_config,
    )

    assert _catalog_file_default_reasoning_level(
        [{"effort": "low"}, {"effort": "high"}], "high"
    ) == "high"
    assert _catalog_file_default_reasoning_level([{"effort": "low"}], None) == "low"
    assert _catalog_file_default_reasoning_level([], None) == "medium"
    assert _desktop_input_modalities(["video", "AUDIO", "text"]) == ["audio", "text"]
    modalities = _desktop_input_modalities(["audio"])
    assert modalities[0] == "text"
    assert "audio" in modalities

    claude = SimpleNamespace(model="claude-sonnet", slug="claude", display_name="Claude")
    gpt = SimpleNamespace(model="gpt-5.6", slug="gpt", display_name="GPT-5")
    gemini = SimpleNamespace(model="gemini-3", slug="gemini", display_name="Gemini")
    other = SimpleNamespace(model="llama", slug="llama", display_name="Local")
    assert _default_context(claude) == 200_000
    assert _default_context(gpt) == 400_000
    assert _default_context(gemini) == 1_000_000
    assert _default_context(other) == 128_000

    assert _guess_reasoning_effort(SimpleNamespace(display_name="Composer xhigh")) == "xhigh"
    assert _guess_reasoning_effort(SimpleNamespace(display_name="High effort")) == "high"
    assert _guess_reasoning_effort(SimpleNamespace(display_name="medium")) == "medium"
    assert _guess_reasoning_effort(SimpleNamespace(display_name="low latency")) == "low"
    assert _guess_reasoning_effort(SimpleNamespace(display_name="plain")) == "medium"
    assert _reasoning_effort(SimpleNamespace(display_name="High"), ["low", "medium"]) == "medium"
    assert _reasoning_effort(SimpleNamespace(display_name="High"), ["low", "high"]) == "high"
    assert _reasoning_effort(SimpleNamespace(display_name="High"), ["low"]) == "low"

    with pytest.raises(SystemExit):
        from unittest.mock import patch

        with patch("codex_shim.catalog.default_model_slug", side_effect=ValueError("no models")):
            write_config([], tmp_path / "unused.toml", tmp_path / "catalog.json", 8765)
