from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from .net.retry import request_urllib, retry_policy_from_env
from .settings import slugify


OPENCODE_GO_BASE_URL = "https://opencode.ai/zen/go/v1"
OPENCODE_GO_API_KEY_ENV = "OPENCODE_GO_API_KEY"
OPENCODE_GO_GENERATED_BY = "codex-shim opencode-go refresh"
# One-shot dumps of the local OpenCode model list. They are managed Go rows:
# a later live /models refresh has to be able to delete them.
_LEGACY_OPENCODE_GO_GENERATED_BY = "local OpenCode Go catalog"
_PRESERVE_ON_REFRESH = (
    "display_name",
    "max_context_limit",
    "max_output_tokens",
    "no_image_support",
    "base_url",
    "api_key_env",
    "reasoning_efforts",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenCodeGoRefreshResult:
    settings_path: Path
    models: list[dict[str, Any]]
    skipped: list[tuple[str, int, int]]


def refresh_opencode_go_settings(
    settings_path: Path,
    *,
    api_key_env: str = OPENCODE_GO_API_KEY_ENV,
    base_url: str = OPENCODE_GO_BASE_URL,
    prefer: str = "chat",
    timeout: float = 30.0,
    probe: bool = False,
) -> OpenCodeGoRefreshResult:
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Set {api_key_env} before refreshing OpenCode Go models.")

    base_url = base_url.rstrip("/")
    model_ids = fetch_opencode_go_model_ids(base_url, api_key, timeout=timeout)
    generated: list[dict[str, Any]] = []
    skipped: list[tuple[str, int, int]] = []
    for model_id in model_ids:
        chat_status, messages_status = _endpoint_statuses(
            base_url,
            api_key,
            model_id,
            timeout=timeout,
            probe=probe,
        )
        row = opencode_go_model_row(
            model_id,
            chat_status=chat_status,
            messages_status=messages_status,
            api_key_env=api_key_env,
            base_url=base_url,
            prefer=prefer,
        )
        if row is None:
            skipped.append((model_id, chat_status, messages_status))
        else:
            generated.append(row)

    write_opencode_go_models(settings_path, generated, base_url=base_url, listed_ids=model_ids)
    return OpenCodeGoRefreshResult(settings_path=Path(settings_path).expanduser(), models=generated, skipped=skipped)


def reconcile_opencode_go_settings(
    settings_path: Path,
    *,
    prefer: str = "chat",
    timeout: float = 30.0,
    probe: bool = False,
) -> OpenCodeGoRefreshResult | None:
    """Drop Go rows missing from live /models and add models not already configured.

    Missing models are written as chat routes. ``probe=True`` sends a completion
    and a Messages request first and skips ids that answer neither. An empty or
    unreachable catalog leaves the settings file untouched.
    """
    api_key_env, api_key = _resolve_opencode_go_api_key()
    if not api_key:
        return None
    path = Path(settings_path).expanduser()
    existing_rows = _settings_rows(_read_settings_json(path))
    managed = [row for row in existing_rows if _is_opencode_go_row(row)]
    base_url = _preferred_go_base(managed)
    try:
        model_ids = fetch_opencode_go_model_ids(base_url, api_key, timeout=timeout)
    except RuntimeError as exc:
        logger.warning("OpenCode Go catalog reconcile skipped: %s", exc)
        return None
    listed = set(model_ids)
    present = {str(row.get("model") or "") for row in managed}
    missing = [model_id for model_id in model_ids if model_id not in present]
    em_dash = any("—" in str(row.get("display_name") or "") for row in managed)
    generated: list[dict[str, Any]] = []
    skipped: list[tuple[str, int, int]] = []
    # A probed reconcile can outlast the shim unit's start timeout. Stop and
    # let the next pass add whatever is left rather than blocking startup.
    probe_deadline = time.monotonic() + 60.0
    for model_id in missing:
        if probe and time.monotonic() > probe_deadline:
            logger.warning("OpenCode Go reconcile stopped probing after 60s; remaining models wait for the next pass")
            break
        chat_status, messages_status = _endpoint_statuses(
            base_url,
            api_key,
            model_id,
            timeout=timeout,
            probe=probe,
        )
        row = opencode_go_model_row(
            model_id,
            chat_status=chat_status,
            messages_status=messages_status,
            api_key_env=api_key_env,
            base_url=base_url,
            prefer=prefer,
        )
        if row is None:
            skipped.append((model_id, chat_status, messages_status))
            continue
        if em_dash:
            row["display_name"] = f"OpenCode Go — {display_name_from_model_id(model_id)}"
        generated.append(row)
    pruned = [str(row.get("model") or "") for row in managed if str(row.get("model") or "") not in listed]
    write_opencode_go_models(path, generated, base_url=base_url, listed_ids=model_ids)
    if pruned or generated:
        print(
            f"[opencode-go] pruned {len(pruned)} ({', '.join(pruned) or 'none'}); "
            f"added {len(generated)} ({', '.join(str(row['model']) for row in generated) or 'none'})",
            flush=True,
        )
    return OpenCodeGoRefreshResult(settings_path=path, models=generated, skipped=skipped)


def fetch_opencode_go_model_ids(base_url: str, api_key: str, *, timeout: float = 30.0) -> list[str]:
    status, payload = _request_json(
        "GET",
        f"{base_url.rstrip('/')}/models",
        {"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    if status < 200 or status >= 300:
        raise RuntimeError(f"OpenCode Go /models returned HTTP {status}.")
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise RuntimeError("OpenCode Go /models did not return a model list.")
    ids = [str(item.get("id") or "").strip() for item in data if isinstance(item, dict)]
    model_ids = [model_id for model_id in ids if model_id]
    if not model_ids:
        raise RuntimeError("OpenCode Go /models returned no models.")
    return model_ids


_CHAT_OK_TTL_SEC = 3 * 60 * 60
_chat_ok_cache: dict[tuple[str, str], tuple[float, bool]] = {}


def clear_opencode_go_chat_cache() -> None:
    _chat_ok_cache.clear()


def list_opencode_go_chat_model_ids(
    base_url: str,
    api_key: str,
    *,
    timeout: float = 12.0,
    probe_workers: int = 8,
    probe: bool = False,
) -> list[str]:
    """Ids from live ``GET /models``.

    ``probe`` sends a one-token chat completion per id and keeps only HTTP 2xx.
    That spends provider usage on every cold process, so catalog publish leaves
    it off. Embeddings and models the key does not include stay listed until a
    real request fails, or until ``probe=True``. Probe results are cached so a
    later republish in this process does not re-probe the whole set.
    """
    root = base_url.rstrip("/")
    model_ids = fetch_opencode_go_model_ids(root, api_key, timeout=timeout)
    if not probe:
        return model_ids
    listed = set(model_ids)
    now = time.monotonic()
    for key in list(_chat_ok_cache):
        if key[0] == root and key[1] not in listed:
            _chat_ok_cache.pop(key, None)
    accepted: list[str] = []
    pending: list[str] = []
    for model_id in model_ids:
        cached = _chat_ok_cache.get((root, model_id))
        if cached is not None and now - cached[0] < _CHAT_OK_TTL_SEC:
            if cached[1]:
                accepted.append(model_id)
            continue
        pending.append(model_id)

    def _probe(model_id: str) -> tuple[str, bool]:
        status = probe_chat_model(root, api_key, model_id, timeout=timeout)
        return model_id, 200 <= status < 300

    if pending:
        workers = max(1, min(probe_workers, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            probed = list(pool.map(_probe, pending))
        for model_id, ok in probed:
            _chat_ok_cache[(root, model_id)] = (time.monotonic(), ok)
            if ok:
                accepted.append(model_id)
    return accepted


def _endpoint_statuses(
    base_url: str,
    api_key: str,
    model_id: str,
    *,
    timeout: float,
    probe: bool,
) -> tuple[int, int]:
    """Chat and Messages status codes. Without ``probe``, assume chat works."""
    if not probe:
        return 200, 0
    return (
        probe_chat_model(base_url, api_key, model_id, timeout=timeout),
        probe_messages_model(base_url, api_key, model_id, timeout=timeout),
    )


def _go_probe_session_headers() -> dict[str, str]:
    """Go chat/messages 400 without ``x-opencode-session`` even for models the key includes."""
    from .header_passthrough import opencode_free_session_id

    session = opencode_free_session_id("codex-shim-opencode-go-probe")
    return {
        "x-opencode-session": session,
        "x-opencode-session-id": session,
    }


def probe_chat_model(base_url: str, api_key: str, model_id: str, *, timeout: float = 30.0) -> int:
    status, _payload = _request_json(
        "POST",
        f"{base_url.rstrip('/')}/chat/completions",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **_go_probe_session_headers(),
        },
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        },
        timeout=timeout,
    )
    return status


def probe_messages_model(base_url: str, api_key: str, model_id: str, *, timeout: float = 30.0) -> int:
    status, _payload = _request_json(
        "POST",
        f"{base_url.rstrip('/')}/messages",
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            **_go_probe_session_headers(),
        },
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        },
        timeout=timeout,
    )
    return status


def opencode_go_model_row(
    model_id: str,
    *,
    chat_status: int,
    messages_status: int,
    api_key_env: str,
    base_url: str,
    prefer: str,
) -> dict[str, Any] | None:
    chat_ok = 200 <= chat_status < 300
    messages_ok = 200 <= messages_status < 300
    if chat_ok and (prefer == "chat" or not messages_ok):
        provider = "generic-chat-completion-api"
        endpoint = "chat"
    elif messages_ok:
        provider = "anthropic"
        endpoint = "messages"
    else:
        return None
    return {
        "slug": f"ocgo-{slugify(model_id)}",
        "model": model_id,
        "display_name": f"OpenCode Go {display_name_from_model_id(model_id)}",
        "provider": provider,
        "base_url": base_url.rstrip("/"),
        "api_key_env": api_key_env,
        "no_image_support": True,
        "generated_by": OPENCODE_GO_GENERATED_BY,
        "opencode_go_endpoint": endpoint,
    }


def write_opencode_go_models(
    settings_path: Path,
    rows: list[dict[str, Any]],
    *,
    base_url: str = OPENCODE_GO_BASE_URL,
    listed_ids: list[str] | None = None,
) -> None:
    """Replace managed Go rows with ``rows``.

    ``listed_ids`` is the live ``/models`` id list. Managed rows whose model is
    absent from it are deleted. Listed models that failed the endpoint probe
    keep their existing row. Curated context limits, base URL, and display
    name survive when a probed row replaces a model that is still listed.
    """
    if listed_ids is not None and not listed_ids:
        raise RuntimeError("Refusing to prune OpenCode Go models against an empty catalog.")
    path = Path(settings_path).expanduser()
    existing = _read_settings_json(path)
    payload = dict(existing) if isinstance(existing, dict) else {}
    target = next((k for k in ("models", "customModels", "launchModels", "launch_models") if k in payload), "models")
    existing_rows = _settings_rows(existing)
    listed = set(listed_ids) if listed_ids is not None else {str(row.get("model") or "") for row in rows}
    generated = {str(row.get("model") or ""): row for row in rows}
    merged: list[dict[str, Any]] = []
    kept: set[str] = set()
    for row in existing_rows:
        if not _is_opencode_go_row(row, base_url):
            merged.append(row)
            continue
        model_id = str(row.get("model") or "")
        if model_id not in listed:
            continue
        fresh = generated.get(model_id)
        if fresh is None:
            merged.append(row)
            kept.add(model_id)
            continue
        merged.append(_merge_go_row(row, fresh))
        kept.add(model_id)
    for model_id, fresh in generated.items():
        if model_id not in kept:
            merged.append(fresh)
    if merged == existing_rows:
        return
    payload[target] = merged
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def display_name_from_model_id(model_id: str) -> str:
    aliases = {
        "glm": "GLM",
        "kimi": "Kimi",
        "deepseek": "DeepSeek",
        "qwen": "Qwen",
        "minimax": "MiniMax",
        "mimo": "MiMo",
    }
    parts = model_id.replace("-", " ").split()
    titled = []
    for part in parts:
        lower = part.lower()
        if lower in aliases:
            titled.append(aliases[lower])
        elif lower.startswith("qwen"):
            titled.append("Qwen" + part[4:])
        elif part[0].isalpha() and len(part) > 1 and part[1:].isdigit():
            titled.append(part[0].upper() + part[1:])
        else:
            titled.append(part.capitalize())
    return " ".join(titled)


def _request_json(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request_headers = {"User-Agent": "codex-shim", "Accept": "application/json", **headers}
    try:
        result = request_urllib(
            url,
            method=method,
            headers=request_headers,
            data=data,
            timeout=timeout,
            policy=retry_policy_from_env(),
            raise_on_http_error=False,
            urlopen_fn=urlopen,
            label=f"opencode-go {method} {url}",
        )
    except URLError as exc:
        raise RuntimeError(f"Could not reach OpenCode Go: {exc.reason}") from exc
    return int(result.status), _json_payload(result.body.decode("utf-8", errors="replace"))


def _json_payload(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_settings_json(path: Path) -> Any:
    expanded = Path(path).expanduser()
    if not expanded.exists():
        return {}
    try:
        return json.loads(expanded.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Settings file is not valid JSON: {expanded}: {exc}") from exc


def _settings_rows(data: Any) -> list[dict[str, Any]]:
    rows: Any
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("models")
        if rows is None:
            rows = data.get("customModels")
        if rows is None:
            rows = data.get("launchModels", data.get("launch_models", []))
    else:
        rows = []
    return [dict(row) for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _resolve_opencode_go_api_key() -> tuple[str, str]:
    for name in (OPENCODE_GO_API_KEY_ENV, "OPENCODE_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return name, value
    return OPENCODE_GO_API_KEY_ENV, ""


def _preferred_go_base(rows: list[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        base_url = str(row.get("base_url") or "").rstrip("/")
        if base_url:
            counts[base_url] = counts.get(base_url, 0) + 1
    if not counts:
        return OPENCODE_GO_BASE_URL
    return max(counts, key=counts.get)


def _merge_go_row(existing: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    merged = dict(fresh)
    for key in _PRESERVE_ON_REFRESH:
        if key in existing and existing[key] not in (None, ""):
            merged[key] = existing[key]
    return merged


def _is_opencode_go_host(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower().rstrip(".")
    if host != "opencode.ai" and not host.endswith(".opencode.ai"):
        return False
    return "/go" in urlparse(base_url).path


def _is_opencode_go_row(row: dict[str, Any], base_url: str = "") -> bool:
    del base_url
    marker = row.get("generated_by")
    if marker in {OPENCODE_GO_GENERATED_BY, _LEGACY_OPENCODE_GO_GENERATED_BY}:
        return True
    slug = str(row.get("slug") or "")
    return slug.startswith("ocgo-") and _is_opencode_go_host(str(row.get("base_url") or ""))
