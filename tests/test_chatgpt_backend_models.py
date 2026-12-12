"""ChatGPT Codex backend /models is the primary passthrough catalog source."""

from __future__ import annotations

import json
import logging
import os
from urllib.error import HTTPError, URLError

import pytest

from codex_shim.catalog_slugs import codex_catalog_slug, upstream_from_codex_catalog_slug
from codex_shim.discover import (
    CHATGPT_CODEX_MODELS_URL,
    CHATGPT_DESKTOP_CODEX_CLI,
    DEFAULT_CHATGPT_CODEX_CLIENT_VERSION,
    chatgpt_codex_client_version,
    clear_detected_codex_cli_version,
    clear_detected_opencode_cli_version,
    detect_opencode_cli_version,
    fetch_chatgpt_codex_backend_models,
    fetch_http_json,
    parse_codex_cli_version,
    parse_opencode_cli_version,
    persist_chatgpt_models_cache,
    refresh_codex_auth_tokens,
)
from codex_shim.settings import load_chatgpt_passthrough_catalog_models


def _client_version_parts(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def test_upstream_from_codex_catalog_slug_recovers_dotted_versions():
    assert upstream_from_codex_catalog_slug("codex-gpt-5-6-terra") == "gpt-5.6-terra"
    assert upstream_from_codex_catalog_slug("codex-gpt-5-4-mini") == "gpt-5.4-mini"
    assert upstream_from_codex_catalog_slug("codex-auto-review") == "codex-auto-review"


def test_upstream_from_codex_catalog_slug_keeps_gpt_6_astra():
    assert codex_catalog_slug("gpt-6-astra") == "codex-gpt-6-astra"
    assert upstream_from_codex_catalog_slug("codex-gpt-6-astra") == "gpt-6-astra"


def test_default_chatgpt_codex_client_version_meets_gpt_6_astra_minimum():
    # Codex /models omits gpt-6-astra below client_version 0.153.0, and omits
    # gpt-6.1-sol when the shim still asks as 0.153.0. 0.162.1 is the oldest
    # version probed live that returns gpt-6.1-sol.
    assert _client_version_parts(DEFAULT_CHATGPT_CODEX_CLIENT_VERSION) >= (0, 162, 1)


def test_no_source_chatgpt_passthrough_serves_only_route_default(tmp_path, caplog):
    # Live sources only: when the backend listing and every cache are
    # unavailable, no speculative slugs are invented — just the passthrough
    # route default, which exists regardless of the catalog listing.
    with caplog.at_level(logging.WARNING, logger="codex_shim.settings"):
        rows = load_chatgpt_passthrough_catalog_models(
            tmp_path / "missing-cache.json",
            catalog_path=tmp_path / "missing-catalog.json",
            skip_live=True,
        )
    assert [row["slug"] for row in rows] == ["codex-gpt-5-5"]
    # skip_live=True is an intentional cache-only read, not a /models outage.
    assert not caplog.records


@pytest.mark.parametrize(
    "output, expected",
    [
        ("codex-cli 0.153.0", "0.153.0"),
        ("codex-cli 0.153.0\n", "0.153.0"),
        ("0.144.1", "0.144.1"),
        ("codex-cli 0.160.0-alpha.1", "0.160.0-alpha.1"),
        ("codex 0.200.0 (hash abc)", "0.200.0"),
        ("not a version", None),
        ("", None),
    ],
)
def test_parse_codex_cli_version(output, expected):
    assert parse_codex_cli_version(output) == expected


@pytest.mark.parametrize(
    "output, expected",
    [
        ("opencode v2.3.0", "2.3.0"),
        ("opencode 2.3.0", "2.3.0"),
        ("opencode v2.3.0 (linux x64)", "2.3.0"),
        ("2.0.26-beta.1", "2.0.26-beta.1"),
        ("not a version", None),
        ("", None),
    ],
)
def test_parse_opencode_cli_version(output, expected):
    assert parse_opencode_cli_version(output) == expected


def _stub_opencode_cli(monkeypatch, *, path: str | None, stdout: str = ""):
    monkeypatch.delenv("CODEX_SHIM_OPENCODE_FREE_CLIENT_VERSION", raising=False)
    monkeypatch.setattr(
        "codex_shim.discover.shutil.which",
        lambda name: path if name == "opencode" else None,
    )
    if path is None:
        monkeypatch.setattr("codex_shim.discover.os.path.isfile", lambda _path: False)

        def boom(*_args, **_kwargs):
            raise AssertionError("must not spawn opencode when it is missing from PATH")

        monkeypatch.setattr("codex_shim.discover.subprocess.run", boom)
        return

    class _Result:
        def __init__(self):
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    monkeypatch.setattr("codex_shim.discover.subprocess.run", lambda *_args, **_kwargs: _Result())


@pytest.mark.opencode_cli_version
def test_detect_opencode_cli_version_uses_installed_cli(monkeypatch):
    _stub_opencode_cli(monkeypatch, path="/usr/bin/opencode", stdout="opencode v2.3.0\n")
    clear_detected_opencode_cli_version()
    assert detect_opencode_cli_version() == "2.3.0"


@pytest.mark.opencode_cli_version
def test_detect_opencode_cli_version_missing_binary_returns_none(monkeypatch):
    _stub_opencode_cli(monkeypatch, path=None)
    clear_detected_opencode_cli_version()
    assert detect_opencode_cli_version() is None


@pytest.mark.opencode_cli_version
def test_detect_opencode_cli_version_reprobes_after_upgrade(monkeypatch, tmp_path):
    binary = tmp_path / "opencode"
    binary.write_text("old")
    monkeypatch.setattr(
        "codex_shim.discover.shutil.which",
        lambda name: str(binary) if name == "opencode" else None,
    )
    versions = iter(["opencode v2.3.0\n", "opencode v2.4.0\n"])
    calls = []

    class _Result:
        def __init__(self, stdout):
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def fake_run(*_args, **_kwargs):
        calls.append(1)
        return _Result(next(versions))

    monkeypatch.setattr("codex_shim.discover.subprocess.run", fake_run)
    clear_detected_opencode_cli_version()
    assert detect_opencode_cli_version() == "2.3.0"
    assert detect_opencode_cli_version() == "2.3.0"
    assert len(calls) == 1

    binary.write_text("upgraded binary")
    os.utime(binary, ns=(binary.stat().st_atime_ns, binary.stat().st_mtime_ns + 1_000_000_000))
    assert detect_opencode_cli_version() == "2.4.0"
    assert len(calls) == 2


def _stub_codex_cli(monkeypatch, *, path: str | None, stdout: str = "", stderr: str = "", returncode: int = 0):
    monkeypatch.delenv("CODEX_SHIM_CHATGPT_MODELS_CLIENT_VERSION", raising=False)
    monkeypatch.setattr(
        "codex_shim.discover.shutil.which",
        lambda name: path if name == "codex" else None,
    )
    if path is None:
        monkeypatch.setattr("codex_shim.discover.os.path.isfile", lambda _path: False)

        def boom(*_args, **_kwargs):
            raise AssertionError("must not spawn codex when it is missing from PATH")

        monkeypatch.setattr("codex_shim.discover.subprocess.run", boom)
        return

    class _Result:
        def __init__(self):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    monkeypatch.setattr("codex_shim.discover.subprocess.run", lambda *_args, **_kwargs: _Result())


def test_chatgpt_codex_client_version_uses_installed_cli(monkeypatch):
    _stub_codex_cli(monkeypatch, path="/usr/bin/codex", stdout="codex-cli 0.160.0\n")
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version() == "0.160.0"


def test_chatgpt_codex_client_version_reprobes_after_cli_upgrade(monkeypatch, tmp_path):
    monkeypatch.delenv("CODEX_SHIM_CHATGPT_MODELS_CLIENT_VERSION", raising=False)
    binary = tmp_path / "codex"
    binary.write_text("old")
    monkeypatch.setattr(
        "codex_shim.discover.shutil.which",
        lambda name: str(binary) if name == "codex" else None,
    )
    versions = iter(["codex-cli 0.157.1\n", "codex-cli 0.159.0\n"])
    calls = []

    class _Result:
        def __init__(self, stdout):
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def fake_run(*_args, **_kwargs):
        calls.append(1)
        return _Result(next(versions))

    monkeypatch.setattr("codex_shim.discover.subprocess.run", fake_run)
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version() == "0.157.1"
    assert chatgpt_codex_client_version() == "0.157.1"
    assert len(calls) == 1

    binary.write_text("upgraded binary")
    os.utime(binary, ns=(binary.stat().st_atime_ns, binary.stat().st_mtime_ns + 1_000_000_000))
    assert chatgpt_codex_client_version() == "0.159.0"
    assert len(calls) == 2


def test_chatgpt_codex_client_version_falls_back_when_codex_missing(monkeypatch):
    _stub_codex_cli(monkeypatch, path=None)
    monkeypatch.setattr("codex_shim.discover.os.path.isfile", lambda _path: False)
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version() == DEFAULT_CHATGPT_CODEX_CLIENT_VERSION


def test_chatgpt_codex_client_version_uses_desktop_cli_when_path_cli_fails(monkeypatch):
    monkeypatch.delenv("CODEX_SHIM_CHATGPT_MODELS_CLIENT_VERSION", raising=False)
    monkeypatch.setattr(
        "codex_shim.discover.shutil.which",
        lambda name: "/usr/bin/codex" if name == "codex" else None,
    )
    monkeypatch.setattr(
        "codex_shim.discover.os.path.isfile",
        lambda path: path == CHATGPT_DESKTOP_CODEX_CLI,
    )

    class _Result:
        def __init__(self, returncode, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(args, **_kwargs):
        binary = args[0]
        if binary == "/usr/bin/codex":
            return _Result(127, stderr="error while loading shared libraries: libssl.so.4: cannot open shared object file")
        if binary == CHATGPT_DESKTOP_CODEX_CLI:
            return _Result(0, stdout="codex-cli 0.167.0\n")
        raise AssertionError(f"unexpected binary {binary}")

    monkeypatch.setattr("codex_shim.discover.subprocess.run", fake_run)
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version() == "0.167.0"


def test_chatgpt_codex_client_version_falls_back_when_version_unreadable(monkeypatch):
    _stub_codex_cli(monkeypatch, path="/usr/bin/codex", stdout="unknown", returncode=1)
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version() == DEFAULT_CHATGPT_CODEX_CLIENT_VERSION


def test_chatgpt_codex_client_version_env_overrides_cli(monkeypatch):
    monkeypatch.setenv("CODEX_SHIM_CHATGPT_MODELS_CLIENT_VERSION", "0.200.0")
    monkeypatch.setattr("codex_shim.discover.shutil.which", lambda name: "/usr/bin/codex")

    def boom(*_args, **_kwargs):
        raise AssertionError("must not spawn codex when CODEX_SHIM_CHATGPT_MODELS_CLIENT_VERSION is set")

    monkeypatch.setattr("codex_shim.discover.subprocess.run", boom)
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version() == "0.200.0"


def test_chatgpt_codex_client_version_explicit_arg_overrides_cli(monkeypatch):
    _stub_codex_cli(monkeypatch, path="/usr/bin/codex", stdout="codex-cli 0.160.0\n")
    clear_detected_codex_cli_version()
    assert chatgpt_codex_client_version(client_version="0.144.1") == "0.144.1"


def test_load_chatgpt_maps_gpt_6_astra_catalog_slug(monkeypatch, tmp_path):
    cache = tmp_path / "models_cache.json"
    monkeypatch.setattr(
        "codex_shim.discover.fetch_chatgpt_codex_backend_models",
        lambda: [
            {
                "slug": "gpt-6-astra",
                "display_name": "GPT-6-Astra",
                "visibility": "list",
                "minimal_client_version": "0.153.0",
                "context_window": 272000,
            }
        ],
    )
    monkeypatch.setattr("codex_shim.discover.persist_chatgpt_models_cache", lambda *a, **k: None)
    entries = load_chatgpt_passthrough_catalog_models(cache)
    by_slug = {entry["slug"]: entry for entry in entries}
    assert by_slug["codex-gpt-6-astra"]["_upstream_model"] == "gpt-6-astra"
    assert by_slug["codex-gpt-6-astra"]["display_name"] == "GPT-6-Astra"
    assert by_slug["codex-gpt-6-astra"]["context_window"] == 272000


def test_load_chatgpt_prefers_backend_models_over_cache(monkeypatch, tmp_path):
    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-5.5",
                        "display_name": "GPT-5.5 Cached Stale",
                        "visibility": "list",
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(
        "codex_shim.discover.fetch_chatgpt_codex_backend_models",
        lambda: [
            {
                "slug": "gpt-5.6-sol",
                "display_name": "GPT-5.6 Sol",
                "visibility": "list",
                "context_window": 400000,
            },
            {
                "slug": "gpt-5.5",
                "display_name": "GPT-5.5 Live",
                "visibility": "list",
            },
        ],
    )
    # Avoid writing into the developer's live models_cache during this unit test.
    monkeypatch.setattr("codex_shim.discover.persist_chatgpt_models_cache", lambda *a, **k: None)
    entries = load_chatgpt_passthrough_catalog_models(cache)
    by_slug = {entry["slug"]: entry for entry in entries}
    assert set(by_slug) == {"codex-gpt-5-6-sol", "codex-gpt-5-5"}
    assert by_slug["codex-gpt-5-6-sol"]["_upstream_model"] == "gpt-5.6-sol"
    assert by_slug["codex-gpt-5-5"]["display_name"] == "GPT-5.5 Live"


def test_load_chatgpt_persists_backend_models_to_cache(monkeypatch, tmp_path):
    cache = tmp_path / "models_cache.json"
    monkeypatch.setattr(
        "codex_shim.discover.fetch_chatgpt_codex_backend_models",
        lambda: [
            {"slug": "gpt-5.6-sol", "display_name": "GPT-5.6 Sol", "visibility": "list"},
            {"slug": "gpt-5.5", "display_name": "GPT-5.5 Live", "visibility": "list"},
        ],
    )
    load_chatgpt_passthrough_catalog_models(cache)
    persisted = json.loads(cache.read_text())
    assert [m["slug"] for m in persisted["models"]] == ["gpt-5.6-sol", "gpt-5.5"]


def test_load_chatgpt_falls_back_to_cache_with_warning(monkeypatch, tmp_path, caplog):
    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-5.5",
                        "display_name": "GPT-5.5 Cached",
                        "visibility": "list",
                        "context_window": 272000,
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(
        "codex_shim.discover.fetch_chatgpt_codex_backend_models",
        lambda: [],
    )
    with caplog.at_level(logging.WARNING, logger="codex_shim.settings"):
        entries = load_chatgpt_passthrough_catalog_models(cache)
    assert any("models_cache.json" in record.getMessage() for record in caplog.records)
    assert any("backend" in record.getMessage().lower() for record in caplog.records)
    by_slug = {entry["slug"]: entry for entry in entries}
    assert by_slug["codex-gpt-5-5"]["display_name"] == "GPT-5.5 Cached"
    assert by_slug["codex-gpt-5-5"]["_upstream_model"] == "gpt-5.5"


def test_load_chatgpt_merges_published_catalog_when_cache_stale(monkeypatch, tmp_path, caplog):
    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {"slug": "gpt-5.5", "display_name": "GPT-5.5", "visibility": "list"},
                ]
            }
        )
    )
    published = tmp_path / "custom_model_catalog.json"
    published.write_text(
        json.dumps(
            {
                "models": [
                    {"slug": "codex-gpt-5-5", "display_name": "GPT-5.5", "visibility": "list"},
                    {"slug": "codex-gpt-5-6-terra", "display_name": "GPT-5.6-Terra", "visibility": "list"},
                    {"slug": "cursor-gpt-5-6-terra-high", "display_name": "Cursor Terra", "visibility": "list"},
                ]
            }
        )
    )
    monkeypatch.setattr("codex_shim.discover.fetch_chatgpt_codex_backend_models", lambda: [])
    with caplog.at_level(logging.WARNING, logger="codex_shim.settings"):
        entries = load_chatgpt_passthrough_catalog_models(cache, catalog_path=published)
    by_slug = {entry["slug"]: entry for entry in entries}
    assert set(by_slug) == {"codex-gpt-5-5", "codex-gpt-5-6-terra"}
    assert by_slug["codex-gpt-5-6-terra"]["_upstream_model"] == "gpt-5.6-terra"
    assert any("custom_model_catalog.json" in record.getMessage() for record in caplog.records)


def test_persist_chatgpt_models_cache_writes_client_version(tmp_path):
    path = tmp_path / "models_cache.json"
    written = persist_chatgpt_models_cache(
        [{"slug": "gpt-5.6-terra", "display_name": "GPT-5.6-Terra", "visibility": "list"}],
        path,
        client_version="0.144.1",
    )
    assert written == path
    payload = json.loads(path.read_text())
    assert payload["client_version"] == "0.144.1"
    assert payload["models"][0]["slug"] == "gpt-5.6-terra"


def test_refresh_codex_auth_tokens_updates_auth_file(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "old-access",
                    "refresh_token": "old-refresh",
                    "id_token": "old-id",
                    "account_id": "acct-1",
                }
            }
        )
    )

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "access_token": "new-access",
                    "refresh_token": "new-refresh",
                    "id_token": "new-id",
                    "expires_in": 864000,
                }
            ).encode()

    monkeypatch.setattr("codex_shim.discover.urlopen", lambda *a, **k: _Resp())
    assert refresh_codex_auth_tokens(auth) is True
    data = json.loads(auth.read_text())
    assert data["tokens"]["access_token"] == "new-access"
    assert data["tokens"]["refresh_token"] == "new-refresh"
    assert data["tokens"]["account_id"] == "acct-1"
    assert data["last_refresh"]


def test_fetch_chatgpt_codex_backend_models_refreshes_on_401(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "expired",
                    "refresh_token": "refresh-me",
                    "account_id": "acct-1",
                }
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    calls: list[str] = []

    def fake_fetch(url, *, headers=None, timeout=20.0, retries=3, backoff_base=0.5, backoff_factor=2.0):
        token = (headers or {}).get("Authorization", "")
        calls.append(token)
        if "expired" in token:
            raise HTTPError(url, 401, "Unauthorized", hdrs=None, fp=None)
        return {"models": [{"slug": "gpt-5.6-terra", "display_name": "GPT-5.6-Terra", "visibility": "list"}]}

    def fake_refresh(path=None, *, timeout=20.0):
        data = json.loads(auth.read_text())
        data["tokens"]["access_token"] = "fresh"
        auth.write_text(json.dumps(data))
        return True

    monkeypatch.setattr("codex_shim.discover.fetch_http_json", fake_fetch)
    monkeypatch.setattr("codex_shim.discover.refresh_codex_auth_tokens", fake_refresh)
    models = fetch_chatgpt_codex_backend_models(client_version="0.144.1")
    assert [m["slug"] for m in models] == ["gpt-5.6-terra"]
    assert calls == ["Bearer expired", "Bearer fresh"]


def test_fetch_http_json_retries_with_backoff(monkeypatch):
    sleeps: list[float] = []
    attempts = {"n": 0}

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok":true}'

    def fake_urlopen(request, timeout=20.0):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise URLError("temporary")
        return _Resp()

    monkeypatch.setattr("codex_shim.discover.time.sleep", fake_sleep)
    monkeypatch.setattr("codex_shim.discover.urlopen", fake_urlopen)
    payload = fetch_http_json(
        "https://example.test/models",
        retries=3,
        backoff_base=0.01,
        backoff_factor=2.0,
    )
    assert payload == {"ok": True}
    assert attempts["n"] == 3
    assert sleeps == pytest.approx([0.01, 0.02])


def test_fetch_chatgpt_codex_backend_models_builds_url_and_auth(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "tok-abc",
                    "account_id": "acct-1",
                }
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    captured: dict[str, object] = {}

    def fake_fetch(url, *, headers=None, timeout=20.0, retries=3, backoff_base=0.5, backoff_factor=2.0):
        captured["url"] = url
        captured["headers"] = headers
        captured["retries"] = retries
        return {
            "models": [
                {"slug": "gpt-5.6-luna", "display_name": "GPT-5.6 Luna", "visibility": "list"},
                {"slug": "hidden-model", "visibility": "hidden"},
            ]
        }

    monkeypatch.setattr("codex_shim.discover.fetch_http_json", fake_fetch)
    models = fetch_chatgpt_codex_backend_models(client_version="0.144.1")
    assert captured["url"] == f"{CHATGPT_CODEX_MODELS_URL}?client_version=0.144.1"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer tok-abc"
    assert headers["ChatGPT-Account-Id"] == "acct-1"
    assert captured["retries"] == 3
    assert [m["slug"] for m in models] == ["gpt-5.6-luna"]


def test_fetch_chatgpt_codex_backend_models_defaults_to_astra_capable_client(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "tok-abc",
                    "account_id": "acct-1",
                }
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    captured: dict[str, object] = {}

    def fake_fetch(url, *, headers=None, timeout=20.0, retries=3, backoff_base=0.5, backoff_factor=2.0):
        captured["url"] = url
        captured["user_agent"] = (headers or {}).get("User-Agent")
        return {
            "models": [
                {"slug": "gpt-6-astra", "display_name": "GPT-6-Astra", "visibility": "list"},
            ]
        }

    monkeypatch.setattr("codex_shim.discover.fetch_http_json", fake_fetch)
    monkeypatch.delenv("CODEX_SHIM_CHATGPT_MODELS_CLIENT_VERSION", raising=False)
    _stub_codex_cli(monkeypatch, path=None)
    clear_detected_codex_cli_version()
    models = fetch_chatgpt_codex_backend_models()
    assert captured["url"] == f"{CHATGPT_CODEX_MODELS_URL}?client_version={DEFAULT_CHATGPT_CODEX_CLIENT_VERSION}"
    assert captured["user_agent"] == f"codex_cli_rs/{DEFAULT_CHATGPT_CODEX_CLIENT_VERSION}"
    assert [m["slug"] for m in models] == ["gpt-6-astra"]
    assert _client_version_parts(DEFAULT_CHATGPT_CODEX_CLIENT_VERSION) >= (0, 153, 0)


def test_fetch_chatgpt_codex_backend_models_uses_installed_cli_version(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "tok-abc",
                    "account_id": "acct-1",
                }
            }
        )
    )
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    captured: dict[str, object] = {}

    def fake_fetch(url, *, headers=None, timeout=20.0, retries=3, backoff_base=0.5, backoff_factor=2.0):
        captured["url"] = url
        captured["user_agent"] = (headers or {}).get("User-Agent")
        return {"models": [{"slug": "gpt-6-astra", "display_name": "GPT-6-Astra", "visibility": "list"}]}

    monkeypatch.setattr("codex_shim.discover.fetch_http_json", fake_fetch)
    _stub_codex_cli(monkeypatch, path="/usr/bin/codex", stdout="codex-cli 0.160.0\n")
    clear_detected_codex_cli_version()
    models = fetch_chatgpt_codex_backend_models()
    assert captured["url"] == f"{CHATGPT_CODEX_MODELS_URL}?client_version=0.160.0"
    assert captured["user_agent"] == "codex_cli_rs/0.160.0"
    assert [m["slug"] for m in models] == ["gpt-6-astra"]


def test_fetch_chatgpt_codex_backend_models_returns_empty_without_auth(monkeypatch, tmp_path):
    missing = tmp_path / "missing-auth.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", missing)
    called = {"n": 0}

    def boom(*_args, **_kwargs):
        called["n"] += 1
        raise AssertionError("must not fetch without auth")

    monkeypatch.setattr("codex_shim.discover.fetch_http_json", boom)
    assert fetch_chatgpt_codex_backend_models() == []
    assert called["n"] == 0


def test_load_chatgpt_preserves_backend_reasoning_context_and_verbosity(monkeypatch, tmp_path):
    cache = tmp_path / "models_cache.json"
    monkeypatch.setattr(
        "codex_shim.discover.fetch_chatgpt_codex_backend_models",
        lambda: [
            {
                "slug": "gpt-5.6-sol",
                "display_name": "GPT-5.6 Sol",
                "visibility": "list",
                "context_window": 272000,
                "max_context_window": 872000,
                "default_reasoning_level": "low",
                "supported_reasoning_levels": [
                    {"effort": "low", "description": "Fast responses with lighter reasoning"},
                    {"effort": "medium", "description": "Balances speed and reasoning depth for everyday tasks"},
                    {"effort": "high", "description": "Greater reasoning depth for complex problems"},
                    {"effort": "xhigh", "description": "Extra high reasoning depth for complex problems"},
                    {"effort": "max", "description": "Maximum reasoning depth for the hardest problems"},
                    {"effort": "ultra", "description": "Maximum reasoning with automatic task delegation"},
                ],
                "support_verbosity": True,
                "default_verbosity": "low",
                "input_modalities": ["text", "image"],
                "supports_reasoning_summaries": True,
            }
        ],
    )
    monkeypatch.setattr("codex_shim.discover.persist_chatgpt_models_cache", lambda *a, **k: None)
    entries = load_chatgpt_passthrough_catalog_models(cache)
    entry = entries[0]
    assert entry["slug"] == "codex-gpt-5-6-sol"
    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == [
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "ultra",
    ]
    assert entry["default_reasoning_level"] == "low"
    assert entry["context_window"] == 272000
    assert entry["max_context_window"] == 872000
    assert entry["support_verbosity"] is True
    assert entry["default_verbosity"] == "low"
    assert entry["input_modalities"] == ["text", "image"]


def test_minimal_chatgpt_passthrough_includes_max_and_ultra():
    from codex_shim.settings import _minimal_chatgpt_passthrough_entry

    entry = _minimal_chatgpt_passthrough_entry(
        "codex-gpt-5-6-sol",
        "GPT-5.6-Sol",
        upstream_model="gpt-5.6-sol",
    )
    efforts = [level["effort"] for level in entry["supported_reasoning_levels"]]
    assert efforts[-2:] == ["max", "ultra"]
    assert "xhigh" in efforts
