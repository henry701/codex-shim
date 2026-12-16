from __future__ import annotations

import json

import pytest

from dataclasses import replace

from codex_shim.discover import (
    NOUS_PORTAL_TEMPLATE,
    NVIDIA_INTEGRATE_TEMPLATE,
    OPENROUTER_FREE_TEMPLATE,
    ZEN_PAID_TEMPLATE,
    ZEN_PUBLIC_TEMPLATE,
    provider_for_discovered_model,
    _catalog_slug_for_model,
    _parse_models_dev_opencode_free_ids,
    _parse_models_dev_opencode_paid_ids,
    _rows_to_shim_models,
    discover_byok_models,
    discover_enabled,
    fetch_nvidia_integrate_model_ids,
    fetch_openrouter_free_model_ids,
    fetch_zen_model_ids,
    fetch_zen_paid_model_ids,
    fetch_zen_public_model_ids,
    is_openrouter_free_model,
    is_zen_public_model,
    merge_discovered_models,
)
from codex_shim.settings import ShimModel, byok_model_has_credentials


def _zen_template() -> ShimModel:
    return ShimModel(
        slug="zen-big-pickle",
        model="big-pickle",
        display_name="OpenCode Zen — Big Pickle (free)",
        provider="generic-chat-completion-api",
        base_url="https://opencode.ai/zen/v1",
        api_key="public",
    )


pytestmark = pytest.mark.enable_model_discovery  # noqa: PT023


def test_is_zen_public_model():
    assert is_zen_public_model("big-pickle")
    assert is_zen_public_model("minimax-m3-free")
    assert is_zen_public_model("ling-3.0-flash-fin-free")
    assert is_zen_public_model("muse-spark-1.3-contributor-free")
    assert not is_zen_public_model("kimi-k2.6")
    assert not is_zen_public_model("glm-5.3-flash")
    assert not is_zen_public_model("glm-5")


def test_discover_enabled_defaults_true():
    assert discover_enabled(None, "zen", has_template=True) is True
    assert discover_enabled({"discover": {"zen": False}}, "zen", has_template=True) is False
    assert discover_enabled({"discover": False}, "zen", has_template=True) is False
    assert discover_enabled({"discover": {"zen_paid": False}}, "zen", has_template=True) is False


def test_merge_discovered_models_keeps_explicit_entries():
    explicit = [_zen_template()]
    discovered = [
        ShimModel(
            slug="zen-minimax-m2-5",
            model="minimax-m2.5",
            display_name="OpenCode Zen — MiniMax M2.5",
            provider="generic-chat-completion-api",
            base_url="https://opencode.ai/zen/v1",
            api_key="public",
            raw={"discovered": True},
        )
    ]
    merged = merge_discovered_models(explicit, discovered)
    assert [model.slug for model in merged] == ["zen-big-pickle", "zen-minimax-m2-5"]


def test_merge_keeps_same_model_id_on_zen_and_go():
    zen = ShimModel(
        slug="zen-glm-5-3",
        model="glm-5.3",
        display_name="OpenCode Zen — GLM-5.3",
        provider="generic-chat-completion-api",
        base_url="https://opencode.ai/zen/v1",
        api_key="zen",
        raw={"discovered": True},
    )
    go = ShimModel(
        slug="ocgo-glm-5-3",
        model="glm-5.3",
        display_name="OpenCode Go — GLM-5.3",
        provider="generic-chat-completion-api",
        base_url="https://opencode.ai/inference/go/openai/v1",
        api_key="go",
        raw={"discovered": True},
    )
    merged = merge_discovered_models([], [zen, go])
    assert [model.slug for model in merged] == ["ocgo-glm-5-3", "zen-glm-5-3"]


def test_discover_byok_emits_zen_and_go_for_the_same_model_id(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "oc-test")
    monkeypatch.setattr("codex_shim.discover.fetch_zen_paid_model_ids", lambda **_kwargs: ["glm-5.3"])
    monkeypatch.setattr("codex_shim.discover.fetch_zen_public_model_ids", lambda: [])
    monkeypatch.setattr("codex_shim.discover.fetch_models_dev_catalog", lambda: {})
    monkeypatch.setattr(
        "codex_shim.opencode_go.list_opencode_go_chat_model_ids",
        lambda *_args, **_kwargs: ["glm-5.3"],
    )
    models = discover_byok_models(
        [],
        settings_data={
            "discover": {
                "zen": True,
                "zen_public": False,
                "opencode_go": True,
                "openrouter_free": False,
                "nvidia_integrate": False,
                "nous": False,
            }
        },
    )
    by_slug = {model.slug: model for model in models}
    assert by_slug["zen-glm-5-3"].base_url == "https://opencode.ai/zen/v1"
    assert by_slug["ocgo-glm-5-3"].base_url == "https://opencode.ai/inference/go/openai/v1"
    assert by_slug["zen-glm-5-3"].model == by_slug["ocgo-glm-5-3"].model == "glm-5.3"


def test_catalog_inference_probes_are_off_unless_requested(monkeypatch):
    from codex_shim.discover import catalog_inference_probes_enabled

    monkeypatch.delenv("CODEX_SHIM_CATALOG_PROBE", raising=False)
    assert catalog_inference_probes_enabled(None) is False
    assert catalog_inference_probes_enabled({"discover": {"opencode_go": True}}) is False
    assert catalog_inference_probes_enabled({"discover": {"probe_inference": True}}) is True
    monkeypatch.setenv("CODEX_SHIM_CATALOG_PROBE", "1")
    assert catalog_inference_probes_enabled(None) is True
    monkeypatch.setenv("CODEX_SHIM_CATALOG_PROBE", "off")
    assert catalog_inference_probes_enabled({"discover": {"probe_inference": True}}) is False


def test_go_discovery_lists_models_without_a_completion(monkeypatch):
    from codex_shim.opencode_go import clear_opencode_go_chat_cache, list_opencode_go_chat_model_ids

    clear_opencode_go_chat_cache()
    monkeypatch.setattr(
        "codex_shim.opencode_go.fetch_opencode_go_model_ids",
        lambda *_args, **_kwargs: ["glm-5.3", "text-embedding-3-small"],
    )

    def forbid(*_args, **_kwargs):
        raise AssertionError("catalog listing sent an inference request")

    monkeypatch.setattr("codex_shim.opencode_go.probe_chat_model", forbid)
    assert list_opencode_go_chat_model_ids("https://opencode.ai/inference/go/openai/v1", "key") == [
        "glm-5.3",
        "text-embedding-3-small",
    ]

    monkeypatch.setattr(
        "codex_shim.opencode_go.probe_chat_model",
        lambda *_args, **_kwargs: 200 if _args[2] == "glm-5.3" else 400,
    )
    clear_opencode_go_chat_cache()
    assert list_opencode_go_chat_model_ids(
        "https://opencode.ai/inference/go/openai/v1",
        "key",
        probe=True,
    ) == ["glm-5.3"]


def test_discover_passes_probe_flag_from_settings(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "oc-test")
    monkeypatch.delenv("CODEX_SHIM_CATALOG_PROBE", raising=False)
    seen: dict[str, bool] = {}

    def fake(*_args, **kwargs):
        seen["probe"] = kwargs["probe"]
        return ["glm-5.3"]

    monkeypatch.setattr("codex_shim.opencode_go.list_opencode_go_chat_model_ids", fake)
    discover_byok_models(
        [],
        settings_data={
            "discover": {
                "zen": False,
                "zen_public": False,
                "opencode_go": True,
                "openrouter_free": False,
                "nvidia_integrate": False,
                "nous": False,
            }
        },
    )
    assert seen["probe"] is False


def test_merge_discovered_models_sorts_by_slug():
    explicit = [
        ShimModel(
            slug="zulu",
            model="zulu",
            display_name="Zulu",
            provider="openai",
            base_url="http://example.invalid/v1",
            api_key="k",
        )
    ]
    discovered = [
        ShimModel(
            slug="alpha",
            model="alpha",
            display_name="Alpha",
            provider="openai",
            base_url="http://example.invalid/v1",
            api_key="k",
            raw={"discovered": True},
        )
    ]
    merged = merge_discovered_models(explicit, discovered)
    assert [model.slug for model in merged] == ["alpha", "zulu"]


def test_openrouter_free_router_uses_stable_slug():
    slug = _catalog_slug_for_model("openrouter/free", "or", set(), 0)
    assert slug == "or-free-router"


def test_discover_byok_models_adds_zen_public_models(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_opencode_free_model_ids",
        lambda: ["big-pickle", "deepseek-v4-flash-free"],
    )
    models = discover_byok_models([_zen_template()])
    slugs = {model.slug for model in models}
    assert "zen-big-pickle" in slugs
    assert "oc-free-deepseek-v4-flash-free" in slugs
    assert "oc-free-minimax-m3-free" not in slugs
    assert "zen-kimi-k2-6" not in slugs


def _opencode_glm_models_dev_catalog() -> dict:
    return {
        "opencode": {
            "models": {
                "glm-5.3": {
                    "id": "glm-5.3",
                    "name": "GLM 5.3",
                    "reasoning_options": [{"type": "effort", "values": ["default", "low", "high", "max"]}],
                }
            }
        }
    }


def _ocgo_glm_go_model() -> ShimModel:
    return ShimModel(
        slug="ocgo-glm-5-3",
        model="glm-5.3",
        display_name="OpenCode Go — GLM-5.3",
        provider="generic-chat-completion-api",
        base_url="https://opencode.ai/inference/go/openai/v1",
        api_key="ocgo-secret",
        raw={"generated_by": "codex-shim opencode-go refresh"},
    )


_DISCOVERY_FLAGS_FOR_OC_TESTS = {
    "zen": True,
    "zen_public": False,
    "opencode_go": False,
    "openrouter_free": False,
    "nvidia_integrate": False,
    "nous": False,
}


def _by_slug(models: list[ShimModel], slug: str) -> ShimModel:
    return next(model for model in models if model.slug == slug)


def test_discover_byok_models_enriches_opencode_hosted_explicit_rows(monkeypatch):
    # ocgo rows come from `opencode-go refresh` and carry no effort metadata;
    # without enrichment the Desktop catalog invents low/medium/high.
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _opencode_glm_models_dev_catalog(),
        raising=False,
    )
    models = discover_byok_models(
        [_ocgo_glm_go_model()],
        settings_data={"discover": dict(_DISCOVERY_FLAGS_FOR_OC_TESTS)},
    )

    route = _by_slug(models, "ocgo-glm-5-3")
    assert route.raw["reasoning_efforts"] == ["low", "high", "max"]


def test_discover_byok_models_enriches_zen_hosted_explicit_rows(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _opencode_glm_models_dev_catalog(),
        raising=False,
    )
    zen_row = ShimModel(
        slug="zen-glm-5-3",
        model="glm-5.3",
        display_name="OpenCode Zen — GLM-5.3",
        provider="generic-chat-completion-api",
        base_url="https://opencode.ai/inference/openai/v1",
        api_key="zen-secret",
    )
    models = discover_byok_models([zen_row], settings_data={"discover": dict(_DISCOVERY_FLAGS_FOR_OC_TESTS)})

    route = _by_slug(models, "zen-glm-5-3")
    assert route.raw["reasoning_efforts"] == ["low", "high", "max"]


def test_discover_byok_models_preserves_explicit_reasoning_efforts(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _opencode_glm_models_dev_catalog(),
        raising=False,
    )
    explicit = _ocgo_glm_go_model()
    explicit = replace(explicit, raw={**explicit.raw, "reasoning_efforts": ["medium"]})
    models = discover_byok_models([explicit], settings_data={"discover": dict(_DISCOVERY_FLAGS_FOR_OC_TESTS)})

    assert _by_slug(models, "ocgo-glm-5-3").raw["reasoning_efforts"] == ["medium"]


def test_discover_byok_models_skips_opencode_enrichment_for_other_hosts(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _opencode_glm_models_dev_catalog(),
        raising=False,
    )
    hosted = replace(
        _ocgo_glm_go_model(),
        slug="hf-glm-5-3",
        base_url="https://router.huggingface.co/v1",
    )
    models = discover_byok_models([hosted], settings_data={"discover": dict(_DISCOVERY_FLAGS_FOR_OC_TESTS)})

    assert "reasoning_efforts" not in _by_slug(models, "hf-glm-5-3").raw


def test_discover_byok_models_skips_opencode_enrichment_when_discovery_disabled(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _opencode_glm_models_dev_catalog(),
        raising=False,
    )
    models = discover_byok_models([_ocgo_glm_go_model()], settings_data={"discover": False})

    assert _by_slug(models, "ocgo-glm-5-3").raw == {"generated_by": "codex-shim opencode-go refresh"}


def test_discover_byok_models_leaves_unknown_opencode_models_on_fallback(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _opencode_glm_models_dev_catalog(),
        raising=False,
    )
    models = discover_byok_models(
        [replace(_ocgo_glm_go_model(), model="not-in-catalog")],
        settings_data={"discover": dict(_DISCOVERY_FLAGS_FOR_OC_TESTS)},
    )

    assert "reasoning_efforts" not in _by_slug(models, "ocgo-glm-5-3").raw


def test_efforts_from_models_dev_row_drops_default_effort():
    from codex_shim.discover import _efforts_from_models_dev_row

    efforts = _efforts_from_models_dev_row(
        {"reasoning_options": [{"type": "effort", "values": ["default", "low", "high", "max"]}]}
    )
    assert efforts == ["low", "high", "max"]


def test_discovered_zen_public_is_keyless_with_hermes_attribution(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_opencode_free_model_ids",
        lambda: ["laguna-s-2.1-free"],
    )
    models = discover_byok_models([])
    route = next(model for model in models if model.model == "laguna-s-2.1-free")
    assert route.slug == "oc-free-laguna-s-2-1-free"
    assert route.api_key == "public"
    assert byok_model_has_credentials(route)
    assert route.extra_headers["HTTP-Referer"] == "https://hermes-agent.nousresearch.com"
    assert route.extra_headers["X-Title"] == "Hermes Agent"
    assert "User-Agent" not in route.extra_headers
    assert "Authorization" not in route.extra_headers


def test_zen_public_template_has_hermes_attribution_without_user_agent():
    assert ZEN_PUBLIC_TEMPLATE.api_key == "public"
    assert ZEN_PUBLIC_TEMPLATE.extra_headers["HTTP-Referer"] == "https://hermes-agent.nousresearch.com"
    assert ZEN_PUBLIC_TEMPLATE.extra_headers["X-Title"] == "Hermes Agent"
    assert "User-Agent" not in ZEN_PUBLIC_TEMPLATE.extra_headers
    assert "Authorization" not in ZEN_PUBLIC_TEMPLATE.extra_headers


def test_parse_models_dev_opencode_paid_ids_skips_free_and_deprecated():
    payload = {
        "opencode": {
            "models": {
                "big-pickle": {
                    "id": "big-pickle",
                    "status": "active",
                    "cost": {"input": 0, "output": 0},
                },
                "kimi-k2.6": {
                    "id": "kimi-k2.6",
                    "status": "active",
                    "cost": {"input": 0.3, "output": 1.2},
                },
                "minimax-m3": {
                    "id": "minimax-m3",
                    "status": "deprecated",
                    "cost": {"input": 0.5, "output": 1.0},
                },
            }
        }
    }
    assert _parse_models_dev_opencode_paid_ids(payload) == ["kimi-k2.6"]


def test_fetch_zen_paid_model_ids_requires_api_key(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_opencode_paid_model_ids",
        lambda: ["kimi-k2.6"],
    )
    assert fetch_zen_paid_model_ids(api_key="") == ["kimi-k2.6"]
    monkeypatch.setattr("codex_shim.discover.fetch_models_dev_opencode_paid_model_ids", lambda: [])
    monkeypatch.setattr(
        "codex_shim.discover.fetch_zen_model_ids",
        lambda api_key="": ["kimi-k2.6"] if api_key else [],
    )
    assert fetch_zen_paid_model_ids(api_key="sk-test") == ["kimi-k2.6"]


def test_parse_models_dev_opencode_free_ids_skips_deprecated_and_paid(monkeypatch):
    payload = {
        "opencode": {
            "models": {
                "big-pickle": {
                    "id": "big-pickle",
                    "status": "active",
                    "cost": {"input": 0, "output": 0},
                },
                "minimax-m3-free": {
                    "id": "minimax-m3-free",
                    "status": "deprecated",
                    "cost": {"input": 0, "output": 0},
                },
                "kimi-k2.6": {
                    "id": "kimi-k2.6",
                    "status": "active",
                    "cost": {"input": 0.3, "output": 1.2},
                },
            }
        }
    }
    assert _parse_models_dev_opencode_free_ids(payload) == ["big-pickle"]


def test_context_limit_for_ox_alpha_aliases_is_1m_not_128k():
    from codex_shim.discover import OX_ALPHA_CONTEXT_TOKENS, context_limit_for_discovered_model

    assert OX_ALPHA_CONTEXT_TOKENS == 1_048_576
    assert context_limit_for_discovered_model("stealth/ox-alpha") == 1_048_576
    assert context_limit_for_discovered_model("x-preview-f-free") == 1_048_576
    assert context_limit_for_discovered_model("big-pickle") is None


def test_discovered_nous_ox_alpha_carries_1m_context():
    models = _rows_to_shim_models(["stealth/ox-alpha"], NOUS_PORTAL_TEMPLATE)
    route = models[0]
    assert route.slug == "nous-stealth-ox-alpha"
    assert route.max_context_limit == 1_048_576


def test_discovered_opencode_ox_preview_carries_1m_context():
    models = _rows_to_shim_models(["x-preview-f-free"], ZEN_PUBLIC_TEMPLATE)
    route = models[0]
    assert route.slug == "oc-free-x-preview-f-free"
    assert route.max_context_limit == 1_048_576


def test_parse_models_dev_opencode_free_ids_keeps_explicit_limit_context():
    payload = {
        "opencode": {
            "models": {
                "x-preview-f-free": {
                    "id": "x-preview-f-free",
                    "status": "active",
                    "cost": {"input": 0, "output": 0},
                    "limit": {"context": 1_000_000, "output": 131_072},
                }
            }
        }
    }
    assert _parse_models_dev_opencode_free_ids(payload) == ["x-preview-f-free"]
    from codex_shim.discover import context_limit_for_discovered_model

    assert context_limit_for_discovered_model("x-preview-f-free") == 1_048_576


def test_fetch_zen_public_model_ids_falls_back_to_opencode_cli(monkeypatch):
    monkeypatch.setattr("codex_shim.discover.fetch_models_dev_opencode_free_model_ids", lambda: [])
    monkeypatch.setattr(
        "codex_shim.discover.discover_opencode_cli_ids",
        lambda prefix: ["big-pickle", "mimo-v2.5-free", "kimi-k2.6"] if prefix == "opencode" else [],
    )
    assert fetch_zen_public_model_ids() == ["big-pickle", "mimo-v2.5-free"]


@pytest.mark.enable_model_discovery
def test_fetch_models_dev_catalog_keeps_stale_payload_when_refresh_fails(monkeypatch):
    from urllib.error import URLError

    from codex_shim import discover

    discover.clear_models_dev_catalog_cache()
    monkeypatch.setattr(
        discover,
        "fetch_http_json",
        lambda *_args, **_kwargs: {"opencode": {"models": {"hy3-free": {"id": "hy3-free"}}}},
    )
    first = discover.fetch_models_dev_catalog()
    assert first["opencode"]["models"]["hy3-free"]["id"] == "hy3-free"

    def boom(*_args, **_kwargs):
        raise URLError("models.dev down")

    monkeypatch.setattr(discover, "fetch_http_json", boom)
    discover.expire_models_dev_catalog_cache()
    assert discover.fetch_models_dev_catalog() == first


def test_list_opencode_cli_models_keeps_stale_payload_when_refresh_fails(monkeypatch):
    from types import SimpleNamespace

    from codex_shim import discover

    discover.clear_opencode_cli_models_cache()
    monkeypatch.setattr("codex_shim.discover.shutil.which", lambda _name: "/usr/bin/opencode")
    monkeypatch.setattr(
        "codex_shim.discover.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout="nvidia/meta/muse-glimmer-30b\n", stderr=""
        ),
    )
    assert discover.list_opencode_cli_models() == ["nvidia/meta/muse-glimmer-30b"]

    def boom(*_args, **_kwargs):
        raise OSError("opencode models failed")

    monkeypatch.setattr("codex_shim.discover.subprocess.run", boom)
    discover.expire_opencode_cli_models_cache()
    assert discover.list_opencode_cli_models() == ["nvidia/meta/muse-glimmer-30b"]


def test_list_opencode_cli_models_caches_subprocess(monkeypatch):
    from types import SimpleNamespace

    from codex_shim import discover

    assert discover._OPENCODE_CLI_MODELS_CACHE_TTL_SEC == 3 * 60 * 60

    calls = {"n": 0}

    def fake_run(*_args, **_kwargs):
        calls["n"] += 1
        return SimpleNamespace(returncode=0, stdout="opencode/big-pickle\nopenrouter/free\n", stderr="")

    discover.clear_opencode_cli_models_cache()
    monkeypatch.setattr("codex_shim.discover.shutil.which", lambda _name: "/usr/bin/opencode")
    monkeypatch.setattr("codex_shim.discover.subprocess.run", fake_run)

    assert discover.list_opencode_cli_models() == ["opencode/big-pickle", "openrouter/free"]
    assert discover.discover_opencode_cli_ids("openrouter") == ["free"]
    assert discover.list_opencode_cli_models() == ["opencode/big-pickle", "openrouter/free"]
    assert calls["n"] == 1


def test_is_openrouter_free_model():
    assert is_openrouter_free_model("openrouter/free")
    assert is_openrouter_free_model("meta-llama/llama-3.3-70b-instruct:free")
    assert not is_openrouter_free_model("anthropic/claude-3.5-sonnet")


def test_fetch_openrouter_free_model_ids(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.discover_opencode_cli_ids",
        lambda prefix: [
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "anthropic/claude-3.5-sonnet",
        ]
        if prefix == "openrouter"
        else [],
    )
    assert fetch_openrouter_free_model_ids() == [
        "meta-llama/llama-3.3-70b-instruct:free",
        "openrouter/free",
    ]


def test_fetch_nvidia_integrate_model_ids(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.discover_opencode_cli_ids",
        lambda prefix: [
            "meta/llama-3.3-70b-instruct",
            "black-forest-labs/flux_1-schnell",
            "nemotron-3-super-120b-a12b",
        ]
        if prefix == "nvidia"
        else [],
    )
    ids = fetch_nvidia_integrate_model_ids()
    assert "meta/llama-3.3-70b-instruct" in ids
    assert "nemotron-3-super-120b-a12b" in ids
    assert "black-forest-labs/flux_1-schnell" not in ids


def test_discover_byok_models_adds_openrouter_free_and_nvidia(monkeypatch):
    monkeypatch.setattr("codex_shim.discover.fetch_models_dev_opencode_free_model_ids", lambda: [])
    monkeypatch.setattr(
        "codex_shim.discover.discover_opencode_cli_ids",
        lambda prefix: {
            "openrouter": ["openrouter/free", "qwen/qwen3-coder:free"],
            "nvidia": ["meta/llama-3.3-70b-instruct"],
        }.get(prefix, []),
    )
    models = discover_byok_models([])
    slugs = {model.slug for model in models}
    assert "or-free-router" in slugs
    assert "or-qwen-qwen3-coder-free" in slugs
    assert "nvidia-meta-llama-3-3-70b-instruct" in slugs


def test_fetch_zen_model_ids_parses_openai_style_payload(monkeypatch):
    payload = json.dumps({"data": [{"id": "minimax-m2.5"}, {"id": "kimi-k2.6"}]}).encode()

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return payload

    monkeypatch.setattr("codex_shim.discover.urlopen", lambda *_args, **_kwargs: FakeResponse())
    assert fetch_zen_model_ids() == ["minimax-m2.5", "kimi-k2.6"]


def _models_dev_catalog() -> dict:
    return {
        "opencode": {
            "models": {
                "x-preview-f-free": {
                    "id": "x-preview-f-free",
                    "name": "Ox Alpha Free (Unlimited)",
                    "description": "Stealth reasoning model for coding, agent work, and tool use",
                    "attachment": True,
                    "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["low", "high", "max"]}],
                    "limit": {"context": 1_000_000, "output": 131_072},
                    "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
                    "interleaved": {"field": "reasoning_content"},
                },
                "muse-spark-1.3-contributor-free": {
                    "id": "muse-spark-1.3-contributor-free",
                    "name": "Muse Spark 1.3 Free",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "reasoning": True,
                    "limit": {"context": 262_144, "output": 65_536},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "muse-spark-1.2": {
                    "id": "muse-spark-1.2",
                    "name": "Muse Spark 1.2",
                    "api": {"npm": "@ai-sdk/openai"},
                    "reasoning": True,
                    "limit": {"context": 262_144, "output": 65_536},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "big-pickle": {
                    "id": "big-pickle",
                    "name": "Big Pickle",
                    "provider": {"npm": "@ai-sdk/openai-compatible"},
                    "limit": {"context": 131_072, "output": 8_192},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "grok-4.6": {
                    "id": "grok-4.6",
                    "name": "Grok 4.6",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "reasoning": True,
                    "limit": {"context": 200_000, "output": 32_000},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "gpt-5.4": {
                    "id": "gpt-5.4",
                    "name": "GPT 5.4",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "limit": {"context": 272_000, "output": 128_000},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "new-console-model": {
                    "id": "new-console-model",
                    "name": "New Console Model",
                    "api": {"npm": "@ai-sdk/openai"},
                    "limit": {"context": 128_000, "output": 16_000},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
            }
        },
        "openrouter": {
            "models": {
                "stealth/ox-alpha": {
                    "id": "stealth/ox-alpha",
                    "name": "Ox Alpha",
                    "description": "Multimodal reasoning model for visual analysis, planning, and tool use",
                    "attachment": True,
                    "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["low", "high", "max"]}],
                    "limit": {"context": 1_048_576, "output": 131_072},
                    "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
                },
                "openrouter/muse-spark": {
                    "id": "openrouter/muse-spark",
                    "name": "OpenRouter Muse Spark",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "limit": {"context": 131_072, "output": 8_192},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "nvidia/nemotron-3-super-120b-a12b:free": {
                    "id": "nvidia/nemotron-3-super-120b-a12b:free",
                    "name": "Nemotron 3 Super 120B A12B (free)",
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "toggle"},
                        {"type": "effort", "values": ["low", "medium"]},
                    ],
                    "limit": {"context": 262_144, "output": 262_144},
                    "modalities": {"input": ["text"], "output": ["text"]},
                    "attachment": False,
                },
            }
        },
        "nvidia": {
            "models": {
                "nvidia/llama-3.3-nemotron-super-49b-v1": {
                    "id": "nvidia/llama-3.3-nemotron-super-49b-v1",
                    "name": "Llama 3.3 Nemotron Super 49B v1",
                    "reasoning": True,
                    "reasoning_options": [{"type": "toggle"}],
                    "limit": {"context": 131_072, "output": 65_536},
                    "modalities": {"input": ["text"], "output": ["text"]},
                    "attachment": False,
                },
                "nvidia/responses-looking-chat-only": {
                    "id": "nvidia/responses-looking-chat-only",
                    "name": "NIM row that advertises the OpenAI SDK",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "limit": {"context": 131_072, "output": 8_192},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
            }
        },
    }


def test_metadata_from_models_dev_row_captures_openai_sdk_npm():
    from codex_shim.discover import metadata_from_models_dev_row

    meta = metadata_from_models_dev_row(
        _models_dev_catalog()["opencode"]["models"]["grok-4.6"]
    )
    assert meta["sdk_npm"] == "@ai-sdk/openai"


def test_metadata_from_models_dev_row_captures_api_npm():
    from codex_shim.discover import metadata_from_models_dev_row

    meta = metadata_from_models_dev_row(
        _models_dev_catalog()["opencode"]["models"]["new-console-model"]
    )
    assert meta["sdk_npm"] == "@ai-sdk/openai"


def test_provider_follows_models_dev_sdk_not_model_id():
    responses = {"sdk_npm": "@ai-sdk/openai"}
    compatible = {"sdk_npm": "@ai-sdk/openai-compatible"}
    assert provider_for_discovered_model(ZEN_PUBLIC_TEMPLATE, responses) == "openai-responses"
    assert provider_for_discovered_model(ZEN_PAID_TEMPLATE, responses) == "openai-responses"
    assert provider_for_discovered_model(ZEN_PUBLIC_TEMPLATE, compatible) == "generic-chat-completion-api"
    assert provider_for_discovered_model(OPENROUTER_FREE_TEMPLATE, responses) == "openai-responses"
    assert provider_for_discovered_model(NVIDIA_INTEGRATE_TEMPLATE, responses) == "generic-chat-completion-api"
    assert provider_for_discovered_model(NOUS_PORTAL_TEMPLATE, responses) == "generic-chat-completion-api"


def test_host_that_honors_models_dev_sdk_is_not_tied_to_zen_kind():
    """Same SDK characteristic on any host that opts in, not only kind=zen."""
    acme = replace(ZEN_PUBLIC_TEMPLATE, kind="acme_console", base_url="https://acme.test/v1")
    assert provider_for_discovered_model(acme, {"sdk_npm": "@ai-sdk/openai"}) == "openai-responses"
    assert (
        provider_for_discovered_model(acme, {"sdk_npm": "@ai-sdk/openai-compatible"})
        == "generic-chat-completion-api"
    )


def test_discovered_openai_sdk_models_use_responses_api(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    models = _rows_to_shim_models(
        [
            "big-pickle",
            "muse-spark-1.3-contributor-free",
            "grok-4.6",
            "new-console-model",
        ],
        ZEN_PUBLIC_TEMPLATE,
    )
    by_id = {model.model: model for model in models}
    for model_id in ("muse-spark-1.3-contributor-free", "grok-4.6", "new-console-model"):
        route = by_id[model_id]
        assert route.provider == "openai-responses", model_id
        assert route.is_openai_responses
    pickle = by_id["big-pickle"]
    assert pickle.provider == "generic-chat-completion-api"
    assert pickle.is_openai_chat


def test_discovered_paid_openai_sdk_models_use_responses_api(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    models = _rows_to_shim_models(["muse-spark-1.2", "gpt-5.4"], ZEN_PAID_TEMPLATE)
    by_id = {model.model: model for model in models}
    for model_id in ("muse-spark-1.2", "gpt-5.4"):
        route = by_id[model_id]
        assert route.provider == "openai-responses", model_id
        assert route.is_openai_responses


def test_discovered_openrouter_openai_sdk_uses_responses_api(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    route = _rows_to_shim_models(["openrouter/muse-spark"], OPENROUTER_FREE_TEMPLATE)[0]
    assert route.provider == "openai-responses"
    assert route.is_openai_responses


def test_discovered_nvidia_openai_sdk_stays_chat_completions(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    route = _rows_to_shim_models(
        ["nvidia/responses-looking-chat-only"],
        NVIDIA_INTEGRATE_TEMPLATE,
    )[0]
    assert route.provider == "generic-chat-completion-api"
    assert route.is_openai_chat


def test_metadata_from_models_dev_row_maps_ox_alpha_efforts_and_limits():
    from codex_shim.discover import metadata_from_models_dev_row

    meta = metadata_from_models_dev_row(
        _models_dev_catalog()["openrouter"]["models"]["stealth/ox-alpha"]
    )
    assert meta["upstream_name"] == "Ox Alpha"
    assert "visual analysis" in meta["upstream_description"]
    assert meta["reasoning_efforts"] == ["low", "high", "max"]
    assert meta["reported_context_limit"] == 1_048_576
    assert meta["output_limit"] == 131_072
    assert meta["input_modalities"] == ["text", "image", "video"]
    assert meta["reasoning"] is True
    assert meta["no_image_support"] is False


def test_discovered_nous_ox_alpha_maps_models_dev_metadata(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    models = _rows_to_shim_models(["stealth/ox-alpha"], NOUS_PORTAL_TEMPLATE)
    route = models[0]
    assert route.max_context_limit == 1_048_576
    assert route.max_output_tokens == 131_072
    assert route.supports_reasoning_summaries is True
    assert route.raw["reasoning_efforts"] == ["low", "high", "max"]
    assert route.raw["upstream_name"] == "Ox Alpha"
    assert route.raw["input_modalities"] == ["text", "image", "video"]


def test_discovered_opencode_ox_preview_maps_models_dev_reasoning(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    models = _rows_to_shim_models(["x-preview-f-free"], ZEN_PUBLIC_TEMPLATE)
    route = models[0]
    assert route.max_context_limit == 1_048_576
    assert route.max_output_tokens == 131_072
    assert route.raw["reasoning_efforts"] == ["low", "high", "max"]
    assert route.raw["upstream_name"] == "Ox Alpha Free (Unlimited)"
    assert route.supports_reasoning_summaries is True


def test_discovered_openrouter_free_maps_effort_variants(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    models = _rows_to_shim_models(
        ["nvidia/nemotron-3-super-120b-a12b:free"],
        OPENROUTER_FREE_TEMPLATE,
    )
    route = models[0]
    assert route.max_context_limit == 262_144
    assert route.max_output_tokens == 262_144
    assert route.raw["reasoning_efforts"] == ["low", "medium"]
    assert route.no_image_support is True
    assert route.raw["input_modalities"] == ["text"]


def test_efforts_from_models_dev_row():
    from codex_shim.discover import _efforts_from_models_dev_row

    efforts = _efforts_from_models_dev_row(
        {
            "reasoning_options": [
                "skip",
                {"type": "temperature", "values": ["x"]},
                {"type": "effort", "values": ["low", "high"]},
            ],
            "variants": {
                "a": {"effort": ["medium"]},
                "b": {"reasoning_effort": "minimal"},
                "c": "xhigh",
            },
            "reasoning_efforts": ["low"],
            "supported_reasoning_efforts": ["high"],
        }
    )
    assert "low" in efforts
    assert "high" in efforts
    assert "medium" in efforts


def test_discovered_nvidia_text_only_maps_output_limit(monkeypatch):
    monkeypatch.setattr(
        "codex_shim.discover.fetch_models_dev_catalog",
        lambda: _models_dev_catalog(),
        raising=False,
    )
    models = _rows_to_shim_models(
        ["nvidia/llama-3.3-nemotron-super-49b-v1"],
        NVIDIA_INTEGRATE_TEMPLATE,
    )
    route = models[0]
    assert route.max_context_limit == 131_072
    assert route.max_output_tokens == 65_536
    assert route.no_image_support is True
    assert route.supports_reasoning_summaries is True
    assert not route.raw.get("reasoning_efforts")
