"""Live discovery of local OpenAI-compatible servers (llama.cpp ``llama-server`` first).

A local route is listed only while its server answers ``/health``. Model id,
context window and reasoning efforts come from the running server, so starting
or stopping a server changes the catalog without editing ``models.json``.
Probes use short timeouts and a brief TTL cache so ``/v1/models`` stays fast
when every port is closed (connection refused returns immediately).
"""

from __future__ import annotations

import ipaddress
import json
import posixpath
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .naming import display_name_from_slug
from .settings import ShimModel, slugify

DEFAULT_LOCAL_ENDPOINTS: tuple[str, ...] = ("http://127.0.0.1:28000/v1", "http://127.0.0.1:28100/v1")
DEFAULT_LOCAL_SLUG = "local-llama"
DEFAULT_LOCAL_PROVIDER = "generic-chat-completion-api"
DEFAULT_LOCAL_API_KEY = "local"
DEFAULT_PROBE_TIMEOUT_SEC = 0.5
DEFAULT_CACHE_TTL_SEC = 10.0
DEFAULT_POLL_INTERVAL_SEC = 30.0

# Tokens llama.cpp-style servers accept without auth; never sent as a bearer.
_KEYLESS_TOKENS = frozenset({"", "local", "ollama"})
# /health missing on a generic OpenAI-compatible server: fall back to /models.
_HEALTH_ABSENT_STATUSES = frozenset({404, 405})
_EXPLICIT_DISCOVER_ON = frozenset({"local", "true"})
_TEMPLATE_REASONING_MARKERS = ("reasoning_content", "enable_thinking", "<think>")
_CONTEXT_META_KEYS = ("n_ctx", "n_ctx_train", "context_length")

RAW_DISCOVERED_LOCAL = "discovered_local"
RAW_LOCAL_ENDPOINT = "local_endpoint"
RAW_REASONING_EFFORTS = "reasoning_efforts"
RAW_FORWARD_REASONING_EFFORT = "forward_reasoning_effort"
RAW_INPUT_MODALITIES = "input_modalities"


@dataclass(frozen=True)
class LocalEndpoint:
    base_url: str
    api_key: str = DEFAULT_LOCAL_API_KEY

    @property
    def root_url(self) -> str:
        base = self.base_url.rstrip("/")
        return base[: -len("/v1")] if base.endswith("/v1") else base

    @property
    def port_label(self) -> str:
        parsed = urlparse(self.base_url)
        return str(parsed.port) if parsed.port else slugify(parsed.netloc or self.base_url)


@dataclass(frozen=True)
class LocalServersConfig:
    enabled: bool = True
    endpoints: tuple[LocalEndpoint, ...] = tuple(LocalEndpoint(url) for url in DEFAULT_LOCAL_ENDPOINTS)
    slug: str = DEFAULT_LOCAL_SLUG
    probe_timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC
    cache_ttl_sec: float = DEFAULT_CACHE_TTL_SEC
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC


@dataclass(frozen=True)
class LocalReasoning:
    supported: bool = False
    efforts: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalServedModel:
    model_id: str
    max_context_limit: int | None = None
    input_modalities: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalServerSnapshot:
    endpoint: LocalEndpoint
    models: tuple[LocalServedModel, ...]
    reasoning: LocalReasoning = LocalReasoning()
    vision: bool | None = None


@dataclass(frozen=True)
class _HttpResult:
    status: int
    payload: Any = None


def _float_setting(block: Mapping[str, Any], key: str, default: float) -> float:
    value = block.get(key)
    if value is None or isinstance(value, bool):
        return default
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return default


def _parse_endpoint(entry: Any) -> LocalEndpoint | None:
    if isinstance(entry, str):
        url = entry.strip().rstrip("/")
        return LocalEndpoint(url) if url else None
    if isinstance(entry, Mapping):
        url = str(entry.get("base_url") or entry.get("baseUrl") or "").strip().rstrip("/")
        if not url:
            return None
        return LocalEndpoint(url, str(entry.get("api_key") or entry.get("apiKey") or DEFAULT_LOCAL_API_KEY))
    return None


def _local_discovery_switch(settings_data: Mapping[str, Any] | None) -> bool:
    if not isinstance(settings_data, Mapping):
        return True
    discover = settings_data.get("discover")
    if isinstance(discover, bool):
        return discover
    if isinstance(discover, Mapping) and "local" in discover:
        return bool(discover.get("local"))
    return True


def parse_local_servers_config(settings_data: Mapping[str, Any] | None) -> LocalServersConfig:
    """Read the optional top-level ``local_servers`` block (``false`` disables)."""
    enabled = _local_discovery_switch(settings_data)
    block: Any = settings_data.get("local_servers") if isinstance(settings_data, Mapping) else None
    if block is False:
        return LocalServersConfig(enabled=False)
    if not isinstance(block, Mapping):
        return LocalServersConfig(enabled=enabled)
    defaults = LocalServersConfig()
    endpoints = defaults.endpoints
    raw_endpoints = block.get("endpoints")
    if isinstance(raw_endpoints, list):
        parsed = (_parse_endpoint(entry) for entry in raw_endpoints)
        endpoints = tuple(endpoint for endpoint in parsed if endpoint is not None)
    return LocalServersConfig(
        enabled=enabled and block.get("enabled", True) is not False,
        endpoints=endpoints,
        slug=slugify(str(block.get("slug") or DEFAULT_LOCAL_SLUG)),
        probe_timeout_sec=_float_setting(block, "probe_timeout_sec", defaults.probe_timeout_sec),
        cache_ttl_sec=_float_setting(block, "cache_ttl_sec", defaults.cache_ttl_sec),
        poll_interval_sec=_float_setting(block, "poll_interval_sec", defaults.poll_interval_sec),
    )


def is_local_base_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback


def _http_get_json(url: str, *, api_key: str, timeout: float) -> _HttpResult:
    headers = {"Accept": "application/json", "User-Agent": "codex-shim/local-probe"}
    token = api_key.strip()
    if token not in _KEYLESS_TOKENS:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as response:
            body = response.read()
            status = int(response.status)
    except HTTPError as exc:
        return _HttpResult(status=int(exc.code))
    except (OSError, URLError, ValueError):
        return _HttpResult(status=0)
    try:
        return _HttpResult(status=status, payload=json.loads(body.decode("utf-8")) if body else None)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _HttpResult(status=status)


def _positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _context_from_models_row(row: Mapping[str, Any]) -> int | None:
    # Served context (meta.n_ctx) beats the training window (n_ctx_train).
    meta = row.get("meta")
    sources = (meta,) if isinstance(meta, Mapping) else ()
    for source in (*sources, row):
        for key in _CONTEXT_META_KEYS:
            value = _positive_int(source.get(key))
            if value is not None:
                return value
    return None


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item).strip().lower() for item in value if str(item or "").strip())


def parse_models_payload(payload: Any) -> tuple[LocalServedModel, ...]:
    rows = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        return ()
    models: list[LocalServedModel] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        model_id = str(row.get("id") or "").strip()
        if not model_id:
            continue
        architecture = row.get("architecture")
        modalities = (
            _string_tuple(architecture.get("input_modalities")) if isinstance(architecture, Mapping) else ()
        )
        models.append(LocalServedModel(model_id, _context_from_models_row(row), modalities))
    return tuple(models)


def props_context(props: Any) -> int | None:
    if not isinstance(props, Mapping):
        return None
    settings = props.get("default_generation_settings")
    return _positive_int(settings.get("n_ctx")) if isinstance(settings, Mapping) else None


def props_reasoning(props: Any) -> LocalReasoning:
    """Reasoning support from llama-server ``/props`` (template caps, then template text)."""
    if not isinstance(props, Mapping):
        return LocalReasoning()
    caps = props.get("chat_template_caps")
    caps = caps if isinstance(caps, Mapping) else {}
    efforts: tuple[str, ...] = ()
    if caps.get("supports_reasoning_effort") is True:
        rejected = set(_string_tuple(caps.get("reasoning_effort_rejected")))
        efforts = tuple(
            effort for effort in dict.fromkeys(_string_tuple(caps.get("reasoning_effort_levels")))
            if effort not in rejected
        )
    template = props.get("chat_template")
    template_reasons = isinstance(template, str) and any(
        marker in template for marker in _TEMPLATE_REASONING_MARKERS
    )
    supported = bool(efforts) or caps.get("supports_preserve_reasoning") is True or template_reasons
    return LocalReasoning(supported=supported, efforts=efforts)


def props_vision(props: Any) -> bool | None:
    if not isinstance(props, Mapping):
        return None
    modalities = props.get("modalities")
    if isinstance(modalities, Mapping) and isinstance(modalities.get("vision"), bool):
        return bool(modalities["vision"])
    return None


def probe_local_server(endpoint: LocalEndpoint, *, timeout: float) -> LocalServerSnapshot | None:
    """Return the live server snapshot, or ``None`` while it is down or loading."""
    health = _http_get_json(f"{endpoint.root_url}/health", api_key=endpoint.api_key, timeout=timeout)
    if health.status != 200 and health.status not in _HEALTH_ABSENT_STATUSES:
        return None
    listing = _http_get_json(f"{endpoint.base_url}/models", api_key=endpoint.api_key, timeout=timeout)
    served = parse_models_payload(listing.payload) if listing.status == 200 else ()
    if not served:
        return None
    props = _http_get_json(f"{endpoint.root_url}/props", api_key=endpoint.api_key, timeout=timeout)
    props_payload = props.payload if props.status == 200 else None
    served_ctx = props_context(props_payload)
    if served_ctx is not None and len(served) == 1:
        served = (replace(served[0], max_context_limit=served_ctx),)
    return LocalServerSnapshot(
        endpoint=endpoint,
        models=served,
        reasoning=props_reasoning(props_payload),
        vision=props_vision(props_payload),
    )


_PROBE_CACHE: dict[LocalEndpoint, tuple[float, LocalServerSnapshot | None]] = {}
_PROBE_LOCK = threading.Lock()


def clear_local_probe_cache() -> None:
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()


def probe_local_servers(
    endpoints: Sequence[LocalEndpoint],
    *,
    timeout: float,
    ttl: float,
) -> dict[LocalEndpoint, LocalServerSnapshot | None]:
    """Probe endpoints in parallel, reusing results younger than ``ttl`` seconds."""
    now = time.monotonic()
    results: dict[LocalEndpoint, LocalServerSnapshot | None] = {}
    stale: list[LocalEndpoint] = []
    with _PROBE_LOCK:
        for endpoint in dict.fromkeys(endpoints):
            cached = _PROBE_CACHE.get(endpoint)
            if cached is not None and now - cached[0] < ttl:
                results[endpoint] = cached[1]
            else:
                stale.append(endpoint)
    if stale:
        with ThreadPoolExecutor(max_workers=len(stale), thread_name_prefix="local-probe") as pool:
            fresh = list(pool.map(lambda endpoint: probe_local_server(endpoint, timeout=timeout), stale))
        probed_at = time.monotonic()
        with _PROBE_LOCK:
            for endpoint, snapshot in zip(stale, fresh):
                _PROBE_CACHE[endpoint] = (probed_at, snapshot)
                results[endpoint] = snapshot
    return results


def _explicit_discover_flag(model: ShimModel) -> Any:
    raw = model.raw if isinstance(model.raw, dict) else {}
    return raw.get("discover")


def is_dynamic_local_row(model: ShimModel, config: LocalServersConfig) -> bool:
    """Explicit rows that follow their local server (hidden while it is down)."""
    flag = _explicit_discover_flag(model)
    if flag is False:
        return False
    if flag is True or (isinstance(flag, str) and flag.lower() in _EXPLICIT_DISCOVER_ON):
        return True
    return config.enabled and is_local_base_url(model.base_url)


def local_display_name(model_id: str) -> str:
    body = posixpath.basename(model_id.rstrip("/")).removesuffix(".gguf") or model_id
    return display_name_from_slug(slugify(body), label_prefix="local")


def _route_for_served(template: ShimModel, snapshot: LocalServerSnapshot, served: LocalServedModel, slug: str, index: int) -> ShimModel:
    raw = dict(template.raw) if isinstance(template.raw, dict) else {}
    raw[RAW_DISCOVERED_LOCAL] = True
    raw[RAW_LOCAL_ENDPOINT] = snapshot.endpoint.base_url
    efforts = snapshot.reasoning.efforts
    if efforts and not raw.get(RAW_REASONING_EFFORTS):
        raw[RAW_REASONING_EFFORTS] = list(efforts)
        raw[RAW_FORWARD_REASONING_EFFORT] = True
    if served.input_modalities:
        raw[RAW_INPUT_MODALITIES] = list(served.input_modalities)
    return replace(
        template,
        slug=slug,
        model=served.model_id,
        display_name=local_display_name(served.model_id),
        index=index,
        max_context_limit=served.max_context_limit or template.max_context_limit,
        max_output_tokens=template.max_output_tokens,
        no_image_support=(not snapshot.vision) if snapshot.vision is not None else template.no_image_support,
        supports_reasoning_summaries=snapshot.reasoning.supported or template.supports_reasoning_summaries,
        raw=raw,
    )


def _routes_for_snapshot(template: ShimModel, snapshot: LocalServerSnapshot) -> list[ShimModel]:
    routes: list[ShimModel] = []
    for offset, served in enumerate(snapshot.models):
        slug = template.slug if offset == 0 else f"{template.slug}-{slugify(served.model_id)}"
        routes.append(_route_for_served(template, snapshot, served, slug, template.index + offset))
    return routes


def _endpoint_template(endpoint: LocalEndpoint, slug: str, index: int) -> ShimModel:
    return ShimModel(
        slug=slug,
        model="",
        display_name="",
        provider=DEFAULT_LOCAL_PROVIDER,
        base_url=endpoint.base_url,
        api_key=endpoint.api_key,
        index=index,
        raw={},
    )


def _normalized_url(url: str) -> str:
    return url.strip().rstrip("/").lower()


def apply_local_servers(
    models: list[ShimModel],
    settings_data: Mapping[str, Any] | None,
) -> list[ShimModel]:
    """Replace local routes with what the running local servers serve right now.

    Explicit local rows are templates: refreshed while their server is up and
    dropped while it is down. Configured ``local_servers`` endpoints that no
    explicit row covers are listed as ``<slug>`` (first live endpoint) or
    ``<slug>-<port>``.
    """
    config = parse_local_servers_config(settings_data)
    explicit_local = [model for model in models if is_dynamic_local_row(model, config)]
    explicit_ids = {id(model) for model in explicit_local}
    covered = {_normalized_url(model.base_url) for model in explicit_local}
    auto_endpoints = (
        [endpoint for endpoint in config.endpoints if _normalized_url(endpoint.base_url) not in covered]
        if config.enabled
        else []
    )
    if not explicit_local and not auto_endpoints:
        return models
    probe_targets = [LocalEndpoint(model.base_url, model.api_key) for model in explicit_local] + auto_endpoints
    snapshots = probe_local_servers(probe_targets, timeout=config.probe_timeout_sec, ttl=config.cache_ttl_sec)

    resolved: list[ShimModel] = []
    for model in models:
        if id(model) not in explicit_ids:
            resolved.append(model)
            continue
        snapshot = snapshots.get(LocalEndpoint(model.base_url, model.api_key))
        if snapshot is not None:
            resolved.extend(_routes_for_snapshot(model, snapshot))

    reserved = {model.slug for model in models}
    next_index = max((model.index for model in models), default=-1) + 1
    for endpoint in auto_endpoints:
        snapshot = snapshots.get(endpoint)
        if snapshot is None:
            continue
        slug = config.slug if config.slug not in reserved else f"{config.slug}-{endpoint.port_label}"
        if slug in reserved:
            continue
        routes = _routes_for_snapshot(_endpoint_template(endpoint, slug, next_index), snapshot)
        reserved.update(route.slug for route in routes)
        next_index += len(routes)
        resolved.extend(routes)
    resolved.sort(key=lambda model: model.slug.lower())
    return resolved


def local_routes_signature(models: Sequence[ShimModel]) -> tuple[tuple[Any, ...], ...]:
    """Stable fingerprint of the live local routes (catalog republish trigger)."""
    return tuple(
        sorted(
            (
                model.slug,
                model.model,
                model.base_url,
                model.max_context_limit,
                tuple(model.raw.get(RAW_REASONING_EFFORTS) or ()),
                model.no_image_support,
            )
            for model in models
            if isinstance(model.raw, dict) and model.raw.get(RAW_DISCOVERED_LOCAL)
        )
    )


def chat_reasoning_efforts(model: ShimModel) -> tuple[str, ...]:
    """Efforts the route accepts as Chat Completions ``reasoning_effort`` (opt-in)."""
    raw = model.raw if isinstance(model.raw, dict) else {}
    if raw.get(RAW_FORWARD_REASONING_EFFORT) is not True:
        return ()
    return _string_tuple(raw.get(RAW_REASONING_EFFORTS))
