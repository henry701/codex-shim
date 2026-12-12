from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from .catalog_slugs import CHATGPT_CATALOG_SLUG, CHATGPT_UPSTREAM_DEFAULT, codex_catalog_slug, upstream_from_codex_catalog_slug

if TYPE_CHECKING:
    from .local_servers import LocalServersConfig

logger = logging.getLogger(__name__)

DEFAULT_SETTINGS = Path.home() / ".codex-shim" / "models.json"
DEFAULT_CHATGPT_CONVERSATIONS_DIR = Path.home() / ".codex-shim" / "chatgpt-conversations"
DEFAULT_CURSOR_API_KEY_FILE = Path.home() / ".codex-shim" / "cursor-api-key"
DEFAULT_CODEX_AUTH = Path.home() / ".codex" / "auth.json"
DEFAULT_CODEX_MODELS_CACHE = Path.home() / ".codex" / "models_cache.json"
DEFAULT_DESKTOP_MODEL_CATALOG = Path.home() / ".codex" / "custom_model_catalog.json"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PROVIDER_NAME = "codex_shim"
OPENAI_PROVIDER_ID = "openai"
CHATGPT_MODEL_SLUG = CHATGPT_UPSTREAM_DEFAULT
# No hardcoded ChatGPT slug list: the catalog is built from live sources only
# (ChatGPT backend /models, then the persisted models_cache.json / published
# Desktop catalog). Hardcoded model rows go stale as providers rotate.
DEFAULT_PASSTHROUGH_ERROR_FALLBACK_SOURCES = (
    "gpt-5.4-mini",
    "codex-auto-review",
)


def chatgpt_passthrough_available(auth_path: Path | None = None) -> bool:
    """Return True if ~/.codex/auth.json holds a usable Codex access token."""
    if os.environ.get("CODEX_SHIM_DISABLE_CHATGPT", "").lower() in {"1", "true", "yes", "on"}:
        return False
    if auth_path is None:
        import sys as _sys

        auth_path = getattr(_sys.modules[__name__], "DEFAULT_CODEX_AUTH")
    expanded = Path(auth_path).expanduser()
    if not expanded.exists():
        return False
    try:
        data = json.loads(expanded.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    tokens = data.get("tokens") if isinstance(data, dict) else None
    if not isinstance(tokens, dict):
        return False
    return bool(tokens.get("access_token"))


def _is_listed_gpt_model(entry: dict[str, Any]) -> bool:
    slug = str(entry.get("slug") or "").strip()
    if not slug:
        return False
    if entry.get("visibility") == "hidden":
        return False
    lower = slug.lower()
    return lower.startswith("gpt-") or lower.startswith("codex-")


def _minimal_chatgpt_passthrough_entry(
    catalog_slug: str,
    display_name: str,
    *,
    upstream_model: str | None = None,
) -> dict[str, Any]:
    return {
        "slug": catalog_slug,
        "_upstream_model": upstream_model or catalog_slug,
        "display_name": display_name,
        "description": f"OpenAI {display_name} routed through ChatGPT passthrough.",
        "context_window": 400000,
        "max_context_window": 400000,
        "auto_compact_token_limit": 320000,
        "truncation_policy": {"mode": "tokens", "limit": 64000},
        "default_reasoning_level": "medium",
        "supported_reasoning_levels": [
            {"effort": "minimal", "description": "Minimal reasoning"},
            {"effort": "low", "description": "Faster, lighter reasoning"},
            {"effort": "medium", "description": "Balanced"},
            {"effort": "high", "description": "Deeper reasoning"},
            {"effort": "xhigh", "description": "Extra high reasoning"},
            {"effort": "max", "description": "Maximum reasoning depth for the hardest problems"},
            {"effort": "ultra", "description": "Maximum reasoning with automatic task delegation"},
        ],
        "default_reasoning_summary": "auto",
        "reasoning_summary_format": "experimental",
        "supports_reasoning_summaries": True,
        "default_verbosity": "medium",
        "support_verbosity": True,
        "apply_patch_tool_type": "freeform",
        "web_search_tool_type": "text_and_image",
        "supports_search_tool": True,
        "supports_parallel_tool_calls": True,
        "experimental_supported_tools": [],
        "input_modalities": ["text", "image"],
        "supports_image_detail_original": True,
        "shell_type": "shell_command",
        "visibility": "list",
        "minimal_client_version": "0.0.1",
        "supported_in_api": True,
        "availability_nux": None,
        "upgrade": None,
        "priority": 10000 if catalog_slug == CHATGPT_CATALOG_SLUG else 9000,
        "prefer_websockets": True,
        "available_in_plans": ["free", "plus", "pro", "team", "business", "enterprise"],
        "base_instructions": f"You are Codex, a coding agent powered by {display_name}.",
        "model_messages": {
            "instructions_template": f"You are Codex, a coding agent powered by {display_name}.",
            "instructions_variables": {"model_name": display_name},
        },
        **({"isDefault": True} if catalog_slug == CHATGPT_CATALOG_SLUG else {}),
    }


def _load_chatgpt_cache_catalog_models(cache_path: Path | None = None) -> list[dict[str, Any]]:
    path = Path(cache_path or DEFAULT_CODEX_MODELS_CACHE).expanduser()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    models = data.get("models")
    if not isinstance(models, list):
        return []
    return [dict(model) for model in models if isinstance(model, dict) and _is_listed_gpt_model(model)]


def _load_published_chatgpt_catalog_models(catalog_path: Path | None = None) -> list[dict[str, Any]]:
    """Recover ChatGPT passthrough models from a previously published Desktop catalog.

    Used when live ``/models`` fails so ``sync-desktop`` on boot cannot regress
    away GPT-5.6 (etc.) that were published on a prior successful sync.
    """
    path = Path(catalog_path or DEFAULT_DESKTOP_MODEL_CATALOG).expanduser()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return []
    recovered: list[dict[str, Any]] = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        slug = str(entry.get("slug") or "").strip()
        if not slug.startswith("codex-"):
            continue
        if entry.get("visibility") == "hidden":
            continue
        upstream = str(entry.get("_upstream_model") or "").strip() or upstream_from_codex_catalog_slug(slug)
        recovered.append(
            {
                **{key: value for key, value in entry.items() if not str(key).startswith("_")},
                "slug": upstream,
                "display_name": entry.get("display_name") or upstream,
                "visibility": entry.get("visibility") or "list",
            }
        )
    return recovered


def _codex_passthrough_entry(
    upstream: str,
    display_name: str,
    *,
    cache_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    catalog_slug = codex_catalog_slug(upstream)
    if cache_entry is not None:
        entry = dict(cache_entry)
        entry["slug"] = catalog_slug
        entry.setdefault("display_name", display_name)
        entry["_upstream_model"] = upstream
        if catalog_slug == CHATGPT_CATALOG_SLUG:
            entry["isDefault"] = True
            entry["priority"] = max(int(entry.get("priority") or 0), 10000)
        return entry
    return _minimal_chatgpt_passthrough_entry(
        catalog_slug,
        display_name,
        upstream_model=upstream,
    )


def _entries_from_upstream_models(upstream_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .naming import display_name_from_slug

    by_upstream: dict[str, dict[str, Any]] = {}
    for entry in upstream_models:
        upstream = str(entry.get("slug") or "").strip()
        if not upstream:
            continue
        by_upstream[upstream] = _codex_passthrough_entry(
            upstream,
            str(
                entry.get("display_name") or display_name_from_slug(upstream)
            ),
            cache_entry=entry,
        )
    return sorted(by_upstream.values(), key=lambda item: str(item.get("slug") or ""))


def _merge_upstream_model_lists(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Union model rows by upstream slug; earlier groups win on conflicts."""
    merged: dict[str, dict[str, Any]] = {}
    for group in groups:
        for entry in group:
            if not isinstance(entry, dict):
                continue
            upstream = str(entry.get("slug") or "").strip()
            if not upstream or upstream in merged:
                continue
            merged[upstream] = dict(entry)
    return list(merged.values())


def load_chatgpt_passthrough_catalog_models(
    cache_path: Path | None = None,
    *,
    catalog_path: Path | None = None,
    skip_live: bool = False,
) -> list[dict[str, Any]]:
    """Build ChatGPT passthrough catalog entries.

    Preference order (live sources only — no hardcoded slug list, which goes
    stale as providers rotate):
      1. Live ``chatgpt.com/backend-api/codex/models`` (Codex OAuth token; refreshes on 401)
         — also persists into ``models_cache.json`` so boot-time syncs stay fresh
      2. Union of local ``models_cache.json`` + previously published Desktop catalog
         (anti-regression when live fetch fails during ``ExecStartPre sync-desktop``)
      3. Nothing: an empty list until the next /models refresh succeeds
    """
    from .discover import fetch_chatgpt_codex_backend_models, persist_chatgpt_models_cache

    backend_models = [] if skip_live else fetch_chatgpt_codex_backend_models()
    if backend_models:
        persist_chatgpt_models_cache(backend_models, cache_path)
        return _entries_from_upstream_models(backend_models)

    cache_models = _load_chatgpt_cache_catalog_models(cache_path)
    published_models = _load_published_chatgpt_catalog_models(catalog_path)
    merged = _merge_upstream_model_lists(cache_models, published_models)
    if merged:
        if not skip_live:
            sources = []
            if cache_models:
                sources.append("models_cache.json")
            if published_models:
                sources.append("published custom_model_catalog.json")
            logger.warning(
                "ChatGPT Codex backend /models unavailable; falling back to %s "
                "(%s upstream models; often needed when ExecStartPre sync-desktop races token refresh)",
                " + ".join(sources),
                len(merged),
            )
        return _entries_from_upstream_models(merged)

    if not skip_live:
        logger.warning(
            "ChatGPT Codex backend /models unavailable and no local chatgpt catalog/cache; "
            "serving only the passthrough route default until the next /models refresh succeeds"
        )
    # No hardcoded catalog rows: speculative slugs (astra/terra/sol/…) go stale.
    # The route default is kept because the passthrough route exists regardless
    # of the listing; it is the shim's configured default upstream, not a guess.
    return [_codex_passthrough_entry(CHATGPT_UPSTREAM_DEFAULT, "GPT-5.5")]


def chatgpt_passthrough_slugs(cache_path: Path | None = None, *, skip_live: bool = False) -> set[str]:
    return {
        str(model["slug"])
        for model in load_chatgpt_passthrough_catalog_models(cache_path, skip_live=skip_live)
        if model.get("slug")
    }


def chatgpt_passthrough_display_names(cache_path: Path | None = None) -> dict[str, str]:
    rows = load_chatgpt_passthrough_catalog_models(cache_path)
    return {
        str(model["slug"]): str(model.get("display_name") or model["slug"])
        for model in sorted(rows, key=lambda entry: str(entry.get("slug") or "").lower())
        if model.get("slug")
    }


def _chatgpt_catalog_slug_for_upstream(
    upstream: str,
    cache_path: Path | None = None,
    *,
    skip_live: bool = False,
) -> str | None:
    for model in load_chatgpt_passthrough_catalog_models(cache_path, skip_live=skip_live):
        if str(model.get("_upstream_model") or "") == upstream:
            return str(model["slug"])
    return None


def _looks_like_chatgpt_slug(slug: str) -> bool:
    lower = slug.lower()
    return lower.startswith(("codex-", "gpt-", "openai-gpt-"))


def is_chatgpt_passthrough_slug(slug: str, cache_path: Path | None = None) -> bool:
    if slug.startswith("openai-gpt-"):
        return True
    if not _looks_like_chatgpt_slug(slug):
        return False
    # Check local cache first so hot-path request routing never blocks the
    # event loop with a synchronous /models HTTP call on every turn.
    if slug in chatgpt_passthrough_slugs(cache_path, skip_live=True):
        return True
    if _chatgpt_catalog_slug_for_upstream(slug, cache_path, skip_live=True) is not None:
        return True
    if slug in chatgpt_passthrough_slugs(cache_path, skip_live=False):
        return True
    return _chatgpt_catalog_slug_for_upstream(slug, cache_path, skip_live=False) is not None


def chatgpt_catalog_slug(slug: str, cache_path: Path | None = None) -> str:
    if slug in chatgpt_passthrough_slugs(cache_path, skip_live=True):
        return slug
    catalog_slug = _chatgpt_catalog_slug_for_upstream(slug, cache_path, skip_live=True)
    if catalog_slug is not None:
        return catalog_slug
    if slug in chatgpt_passthrough_slugs(cache_path, skip_live=False):
        return slug
    catalog_slug = _chatgpt_catalog_slug_for_upstream(slug, cache_path, skip_live=False)
    if catalog_slug is not None:
        return catalog_slug
    if slug.startswith("openai-gpt-"):
        return CHATGPT_CATALOG_SLUG
    return codex_catalog_slug(slug)


def chatgpt_upstream_model(slug: str, cache_path: Path | None = None) -> str:
    if slug.startswith("openai-gpt-"):
        return CHATGPT_UPSTREAM_DEFAULT
    for skip_live in (True, False):
        for model in load_chatgpt_passthrough_catalog_models(cache_path, skip_live=skip_live):
            if str(model.get("slug") or "") == slug:
                return str(model.get("_upstream_model") or CHATGPT_UPSTREAM_DEFAULT)
        if _chatgpt_catalog_slug_for_upstream(slug, cache_path, skip_live=skip_live) is not None:
            return slug
    return CHATGPT_UPSTREAM_DEFAULT


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "model"


@dataclass(frozen=True)
class ShimModel:
    slug: str
    model: str
    display_name: str
    provider: str
    base_url: str
    api_key: str = ""
    index: int = 0
    max_context_limit: int | None = None
    max_output_tokens: int | None = None
    no_image_support: bool = False
    supports_reasoning_summaries: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_anthropic(self) -> bool:
        return self.provider == "anthropic"

    @property
    def is_openai_chat(self) -> bool:
        return self.provider in {"openai", "generic-chat-completion-api"}

    @property
    def is_openai_responses(self) -> bool:
        return self.provider == "openai-responses"


class ModelSettings:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or DEFAULT_SETTINGS).expanduser()

    def load(self) -> list[ShimModel]:
        return self.with_local_servers(self.load_base())

    def load_base(self) -> list[ShimModel]:
        """Explicit plus remote-discovered models; local server rows unresolved.

        Remote discovery is slow and cached for hours; local servers come and go,
        so callers re-apply :meth:`with_local_servers` on every read.
        """
        from .discover import discover_remote_byok_models

        data = self._read_settings()
        explicit = self._models_from_settings_data(data) if data is not None else []
        return discover_remote_byok_models(explicit, settings_data=data if isinstance(data, dict) else None)

    def with_local_servers(self, models: list[ShimModel]) -> list[ShimModel]:
        from .local_servers import apply_local_servers

        return apply_local_servers(models, self._settings_data())

    def local_servers_config(self) -> LocalServersConfig:
        from .local_servers import parse_local_servers_config

        return parse_local_servers_config(self._settings_data())

    def _read_settings(self) -> Any | None:
        if not self.path.exists():
            if self.path == DEFAULT_SETTINGS:
                return None
            raise FileNotFoundError(self.path)
        return json.loads(self.path.read_text())

    def _settings_data(self) -> dict[str, Any] | None:
        data = self._read_settings()
        return data if isinstance(data, dict) else None

    def load_explicit(self) -> list[ShimModel]:
        """Configured models only — no provider discovery (safe for fast bind)."""
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text())
        return self._models_from_settings_data(data)

    def _models_from_settings_data(self, data: Any) -> list[ShimModel]:
        rows = _model_rows(data)
        model_counts: dict[str, int] = {}
        for row in rows:
            model = str(row.get("model") or "").strip()
            if model:
                model_counts[model] = model_counts.get(model, 0) + 1

        used: set[str] = set()
        models: list[ShimModel] = []
        for fallback_index, row in enumerate(rows):
            model = str(row.get("model") or "").strip()
            provider = str(row.get("provider") or "").strip()
            base_url = str(_field(row, "base_url", "baseUrl") or "").strip().rstrip("/")
            if not model or not provider or not base_url:
                continue

            index = int(row.get("index", fallback_index))
            display_name = str(_field(row, "display_name", "displayName", default=model)).strip()
            slug_base = str(row.get("slug") or (display_name if model_counts.get(model, 0) > 1 else model))
            slug = slugify(slug_base)
            if slug in used:
                slug = f"{slug}-{index}"
            while slug in used:
                slug = f"{slug}-{len(used)}"
            used.add(slug)

            extra_headers = {
                str(k): str(v)
                for k, v in (_field(row, "extra_headers", "extraHeaders", default={}) or {}).items()
                if v is not None
            }
            api_key_env = str(_field(row, "api_key_env", "apiKeyEnv", default="")).strip()
            api_key = str(_field(row, "api_key", "apiKey", default=""))
            if api_key_env:
                api_key = os.environ.get(api_key_env, api_key).strip()
            else:
                api_key = _resolve_api_key(api_key)
            models.append(
                ShimModel(
                    slug=slug,
                    model=model,
                    display_name=display_name,
                    provider=provider,
                    base_url=base_url,
                    api_key=api_key,
                    index=index,
                    max_context_limit=_int_or_none(_field(row, "max_context_limit", "maxContextLimit")),
                    max_output_tokens=_int_or_none(_field(row, "max_output_tokens", "maxOutputTokens")),
                    no_image_support=bool(_field(row, "no_image_support", "noImageSupport", default=False)),
                    supports_reasoning_summaries=bool(
                        _field(row, "supports_reasoning_summaries", "supportsReasoningSummaries", default=False)
                    ),
                    extra_headers=extra_headers,
                    raw=row,
                )
            )
        return models

    def by_slug_or_model(self, requested: str) -> ShimModel | None:
        models = self.load()
        by_slug = {m.slug: m for m in models}
        if requested in by_slug:
            return by_slug[requested]
        matches = [m for m in models if m.model == requested]
        if len(matches) == 1:
            return matches[0]
        return None

    def load_router(self):
        """Parse the optional top-level ``router`` block from the settings file."""
        from .router import load_router_config

        return load_router_config(self.path)

    def passthrough_error_fallback(self) -> dict[str, str]:
        """Map ChatGPT passthrough slug -> usable BYOK slug when passthrough fails."""
        mapping = load_passthrough_error_fallback(self.path)
        if not mapping:
            return {}
        validated: dict[str, str] = {}
        for source, target in mapping.items():
            route = self.by_slug_or_model(target)
            if route is None or not byok_model_has_credentials(route):
                continue
            validated[source] = route.slug
        return validated


def _model_rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("models")
        if rows is None:
            rows = data.get("customModels")
        if rows is None:
            rows = data.get("launchModels", data.get("launch_models", []))
    else:
        return []
    if not isinstance(rows, list):
        return []
    return [row for row in (_coerce_model_row(row) for row in rows) if row is not None]


def _coerce_model_row(row: Any) -> dict[str, Any] | None:
    if isinstance(row, str):
        return {
            "model": row,
            "display_name": row,
            "provider": "generic-chat-completion-api",
            "base_url": "http://127.0.0.1:11434/v1",
        }
    if isinstance(row, dict):
        return _normalize_model_row(row)
    return None


def _normalize_model_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    if "display_name" not in normalized and "name" in normalized:
        normalized["display_name"] = normalized["name"]
    if "base_url" not in normalized and "baseURL" in normalized:
        normalized["base_url"] = normalized["baseURL"]
    if "api_key" not in normalized and "apiKey" not in normalized and "bearerToken" in normalized:
        normalized["api_key"] = normalized["bearerToken"]
    if _looks_like_ollama_row(normalized):
        normalized["provider"] = "generic-chat-completion-api"
        if not _field(normalized, "base_url", "baseUrl", "baseURL"):
            normalized["base_url"] = "http://127.0.0.1:11434/v1"
    return normalized


def _looks_like_ollama_row(row: dict[str, Any]) -> bool:
    provider = str(row.get("provider") or "").lower()
    base_url = str(_field(row, "base_url", "baseUrl", "baseURL", default="")).lower()
    return provider == "ollama" or "11434" in base_url or "ollama" in base_url


def _field(row: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return default


def _resolve_api_key(value: str) -> str:
    raw = value.strip()
    if raw.startswith("${") and raw.endswith("}"):
        raw = os.environ.get(raw[2:-1].strip(), "")
    if not raw and DEFAULT_CURSOR_API_KEY_FILE.exists():
        try:
            raw = DEFAULT_CURSOR_API_KEY_FILE.read_text().strip()
        except OSError:
            raw = ""
    if not raw:
        raw = os.environ.get("CURSOR_API_KEY", "").strip()
    return raw


def _int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def default_model_slug(models: list[ShimModel], include_chatgpt: bool | None = None) -> str:
    from .cursor_passthrough import CURSOR_MODEL_SLUG, cursor_passthrough_available

    if include_chatgpt is None:
        include_chatgpt = chatgpt_passthrough_available()
    if include_chatgpt:
        return CHATGPT_CATALOG_SLUG
    usable = usable_byok_models(models)
    if usable:
        return usable[0].slug
    if cursor_passthrough_available():
        return CURSOR_MODEL_SLUG
    raise ValueError(
        "No usable codex-shim models: add models to ~/.codex-shim/models.json, run `codex login`, "
        "run `cursor-agent login`, or unset CODEX_SHIM_DISABLE_CHATGPT / CODEX_SHIM_DISABLE_CURSOR."
    )


def usable_byok_models(models: list[ShimModel]) -> list[ShimModel]:
    return sorted(
        (model for model in models if byok_model_has_credentials(model)),
        key=lambda model: model.slug.lower(),
    )


def available_model_slugs(models: list[ShimModel]) -> set[str]:
    """Every model slug the shim can route to right now: usable BYOK models plus
    any available ChatGPT/Cursor passthrough slugs. Used by the Auto Router to
    keep routing to candidates that actually exist."""
    from .cursor_passthrough import cursor_passthrough_available, cursor_passthrough_display_names

    slugs = {model.slug for model in usable_byok_models(models)}
    if chatgpt_passthrough_available():
        slugs |= chatgpt_passthrough_slugs()
    if cursor_passthrough_available():
        slugs |= set(cursor_passthrough_display_names())
    return slugs


def byok_model_has_credentials(model: ShimModel) -> bool:
    return bool(model.api_key.strip())


def load_passthrough_error_fallback(path: Path | None = None) -> dict[str, str]:
    """Read optional ``passthrough_error_fallback`` from models.json.

    Accepts either a slug->slug map or a single target slug string applied to
    the default background passthrough slugs (``gpt-5.4-mini``, ``codex-auto-review``).
    """
    settings_path = Path(path or DEFAULT_SETTINGS).expanduser()
    if not settings_path.exists():
        return {}
    try:
        data = json.loads(settings_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    raw = data.get("passthrough_error_fallback")
    if raw is None:
        return {}
    if isinstance(raw, str):
        target = raw.strip()
        if not target:
            return {}
        return {slug: target for slug in DEFAULT_PASSTHROUGH_ERROR_FALLBACK_SOURCES}
    if isinstance(raw, dict):
        return {
            str(source).strip(): str(target).strip()
            for source, target in raw.items()
            if str(source).strip() and str(target).strip()
        }
    return {}
