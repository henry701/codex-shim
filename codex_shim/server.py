from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import secrets
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Literal, Mapping
from urllib.parse import urljoin

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web

from .chatgpt_edge import post_chatgpt_with_retry
from .net.emitters import (
    AnthropicMessagesEmitter,
    AnthropicRelayEmitter,
    ChatgptRelayEmitter,
    RESPONSES_TERMINAL_EVENTS,
    RawChatEmitter,
    ResponsesEmitter,
    WsRelayEmitter,
)
from .net.errors import chat_chunk_upstream_error, parse_upstream_error
from .net.quota import QuotaWaitAborted, write_quota_abort_stream
from .net.retry import retry_aiohttp_post, retry_policy_from_env
from .net.sse import (
    ClientDisconnected,
    DownstreamPinger,
    close_upstream as _close_upstream,
    ping_websocket,
    request_disconnected as _request_disconnected,
    sse_lines as _sse_lines,
    write_anthropic_sse as _net_write_anthropic_sse,
    write_bytes as _safe_write,
    write_sse as _net_write_sse,
)
from .net.prefill import (
    MAX_PREFILL_CONTINUES,
    PREFILL_REJECT_STATUS,
    ReplaySkipper,
    assistant_prefill_message,
    is_conclusive_finish,
    should_prefill_continue,
    with_assistant_prefill,
)
from .net.stream_guard import StreamGuard

from .compaction import (
    CompactionTriggerError,
    SHIM_COMPACTION_PREFIX,
    compact_response_payload,
    compaction_item_from_response_payload,
    compaction_output_item,
    compaction_summary_from_output,
    decode_shim_compaction_summary,
    strip_terminal_compaction_trigger,
)
from .compaction.adapters import compaction_orchestrator_for, compaction_request_from_v2
from .compaction.input_audit import summarize_compaction_input_item_types as _summarize_compaction_input_items
from .compaction.logging import (
    log_compaction_input_snapshot,
    log_compaction_upstream_body,
)
from .compaction.errors import byok_upstream_context
from .compaction.model_resolver import CompactionModelResolver
from .compaction.orchestrator import (
    CompactionOrchestratorError,
    enrich_orphan_upstream_warning,
    native_item_from_payload,
)
from .compaction.pipeline import PreparedInput
from .compaction.strategies.bodies import (
    build_byok_compact_body,
    build_native_compact_body,
    build_summarization_compact_body,
)
from .prompt_cache import format_prompt_cache_req_suffix
from .compaction.types import CompactionRequest, NativeAttemptResult, SummarizationAttemptResult
from .cursor_bridge import (
    BRIDGE_CALL_EVENT,
    BRIDGE_TURN_CLOSED_EVENT,
    BridgeError,
    BridgeToolNotAllowedError,
    CursorBridgeSession,
    build_bridge_suffix,
    bridge_tool_specs,
    bridge_wait_timeout_ms,
    cursor_bridge_enabled,
    cursor_bridge_registry,
    decide_tool_output_followup,
    BRIDGE_DELIVERY_STUB_MARKER,
    bridge_unknown_session_payload,
    is_loopback_peer,
    shim_port_from_request_host,
)
from .cursor_passthrough import (
    CURSOR_MODEL_SLUG,
    CursorResponseCollector,
    build_cursor_prompt,
    cursor_passthrough_available,
    cursor_passthrough_display_names,
    cursor_upstream_model,
    is_cursor_passthrough_slug,
    iter_cursor_agent_events,
    resolve_cursor_workspace,
)
from .catalog import sort_catalog_entries
from .chatgpt_conversation_cache import (
    CacheScope,
    ChatgptConversationCache,
    cache_scope_from_headers,
    session_key_from_headers,
    thread_id_from_headers,
)
from .continuation_policy import (
    ContinuationRoute,
    ContinuationSurface,
    is_previous_response_id_upstream_event,
    should_expand_continuation,
)
from .responses_input_pipeline import apply_responses_input_pipeline_to_body, responses_input_items
from . import router as router_module
from . import mcp_search
from . import tool_translate
from .header_passthrough import (
    apply_upstream_headers_to_response,
    chatgpt_passthrough_generic_headers,
    chatgpt_passthrough_upstream_headers,
    chatgpt_passthrough_ws_upstream_headers,
    anthropic_upstream_headers,
    observe_upstream_response,
    openai_responses_ws_upstream_headers,
    apply_opencode_free_client_headers,
    is_opencode_free_route,
    openai_upstream_headers,
    opencode_free_inference_base,
    prepare_downstream_sse_response,
    upstream_headers_from_response,
)
from .ws_passthrough import (
    shim_error_message,
    CHATGPT_WS_URL,
    WS_MAX_MSG_SIZE,
    WsPassthroughConnectError,
    WsPassthroughSession,
    await_ws_throttle,
    responses_websocket_url,
    ws_passthrough_enabled,
)
from .hostguard import build_allowed_hosts, host_guard_middleware
from .local_servers import chat_reasoning_efforts, local_routes_signature
from .settings import (
    CHATGPT_MODEL_SLUG,
    DEFAULT_CHATGPT_CONVERSATIONS_DIR,
    DEFAULT_CODEX_AUTH,
    DEFAULT_CODEX_MODELS_CACHE,
    DEFAULT_SETTINGS,
    DEFAULT_HOST,
    DEFAULT_PORT,
    ModelSettings,
    ShimModel,
    available_model_slugs,
    chatgpt_passthrough_available,
    chatgpt_passthrough_display_names,
    chatgpt_passthrough_slugs,
    byok_model_has_credentials,
    chatgpt_upstream_model,
    is_chatgpt_passthrough_slug,
    load_chatgpt_passthrough_catalog_models,
    usable_byok_models,
)
from .translate import (
    SHIM_ENCRYPTED_CONTENT_PREFIX,
    anthropic_messages_to_chat,
    anthropic_to_chat_response,
    anthropic_to_response,
    chat_completion_to_anthropic_message,
    chat_completion_to_response,
    chat_to_anthropic,
    normalize_responses_usage,
    prepare_codex_byok_responses_body,
    prepare_openai_responses_upstream_body,
    is_session_title_request,
    apply_session_title_candidate,
    SESSION_TITLE_PASSTHROUGH_CANDIDATES,
    SessionTitleCandidate,
    rewrite_openai_responses_custom_payload,
    responses_to_anthropic,
    responses_to_chat,
    responses_tool_type_map,
    responses_tool_resolve_map,
    original_responses_tool_type,
    resolve_namespaced_tool_name,
    unwrap_custom_tool_input,
    _chat_finish_to_anthropic_stop,
    _responses_usage_to_anthropic_usage,
)
from .upstream_compat import (
    is_console_invalid_parameter_error,
    learn_console_chat_compat_if_needed,
    learn_parallel_tool_calls_compat_if_needed,
    prepare_openai_chat_body,
)
from .upstream_io_trace import log_upstream_request, log_upstream_response, shim_io_log_enabled

DEBUG_DIR = Path(__file__).resolve().parents[1] / ".codex-shim"
CODEX_CONFIG_PATH = Path.home() / ".codex" / "config.toml"
PICKER_TOKEN_HEADER = "X-Codex-Shim-Picker-Token"
CHATGPT_ACCEPT_ENCODING = "zstd, gzip, deflate"
# Align with opencode CLI discover cache: automatic in-process refresh is rare.
_MODELS_CACHE_TTL_SEC = 3 * 60 * 60
# First persist after bind so ExecStartPre sync-desktop can miss a live ChatGPT
# /models fetch (token race). None disables the loop (pytest).
_CATALOG_REFRESH_INITIAL_DELAY_DEFAULT_SEC = 15.0
_CATALOG_REFRESH_INITIAL_DELAY_SEC: float | None = _CATALOG_REFRESH_INITIAL_DELAY_DEFAULT_SEC
_STARTUP_REFRESH_TIMEOUT_SEC = 8.0


def _load_chatgpt_auth_tokens() -> tuple[str | None, str, str | None]:
    """Read ChatGPT Codex OAuth tokens from ``~/.codex/auth.json``.

    Returns ``(access_token, account_id, error_detail)``. Single source of truth
    for every ChatGPT passthrough surface (HTTP, WS, search, images, proxy).
    """
    auth_path = DEFAULT_CODEX_AUTH.expanduser()
    try:
        auth = json.loads(auth_path.read_text())
    except FileNotFoundError:
        return None, "", "~/.codex/auth.json not found"
    except json.JSONDecodeError:
        return None, "", "auth.json is not valid JSON"
    tokens = auth.get("tokens") if isinstance(auth, dict) else None
    tokens = tokens if isinstance(tokens, dict) else {}
    access_token = tokens.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        return None, "", "auth.json has no access_token"
    account_id = str(tokens.get("account_id") or "")
    return access_token, account_id, None


def _chatgpt_conversations_dir() -> Path:
    raw = os.environ.get("CODEX_SHIM_CHATGPT_CONVERSATIONS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_CHATGPT_CONVERSATIONS_DIR


def _has_chatgpt_responses_lite_header(headers: Mapping[str, str] | None) -> bool:
    if not headers:
        return False
    for key, value in headers.items():
        if key.lower() == "x-openai-internal-codex-responses-lite":
            return str(value).strip().lower() not in {"", "0", "false", "no", "off"}
    return False


def _chatgpt_passthrough_upstream_headers(
    request: web.Request,
    *,
    access_token: str,
    account_id: str,
    accept: str,
    default_beta: str | None = "responses=2026-02-06",
    rewrite_ws_beta: bool = True,
) -> dict[str, str]:
    return chatgpt_passthrough_upstream_headers(
        request.headers,
        access_token=access_token,
        account_id=account_id,
        accept=accept,
        default_beta=default_beta,
        rewrite_ws_beta=rewrite_ws_beta,
    )


def _served_session_title_candidates() -> tuple[SessionTitleCandidate, ...]:
    """Title candidates the ChatGPT catalog still serves, in preference order.

    ``chatgpt_upstream_model`` maps unknown slugs to the default upstream, so a
    retired candidate would silently turn into that default and shadow the rest
    of the chain. Keep the full list only when the catalog knows none of them.
    """
    served = {
        str(model.get("_upstream_model") or "")
        for model in load_chatgpt_passthrough_catalog_models()
    }
    kept = tuple(c for c in SESSION_TITLE_PASSTHROUGH_CANDIDATES if c.slug in served)
    return kept or SESSION_TITLE_PASSTHROUGH_CANDIDATES


def _redact_codex_tool_body(body: dict[str, Any]) -> dict[str, Any]:
    logged = dict(body)
    images = logged.get("images")
    if isinstance(images, list):
        logged["images"] = f"<{len(images)} images>"
    return logged


def _search_log_summary(body: dict[str, Any]) -> str:
    commands = body.get("commands") if isinstance(body.get("commands"), dict) else {}
    queries = commands.get("search_query") if isinstance(commands.get("search_query"), list) else []
    texts = []
    for item in queries[:5]:
        if isinstance(item, dict) and item.get("q"):
            texts.append(str(item["q"])[:80])
    return f"model={body.get('model')!r} queries={texts!r}"


def _is_ws_handshake_probe(body: Mapping[str, Any]) -> bool:
    """Codex opens each new conversation WS with an empty ``response.create``.

    The upstream answers the handshake with a 400 ``missing_required_parameter``
    error frame, and the client simply follows with the real first turn. Relaying
    the bare error frame matches the direct wire; synthesizing a terminal on top
    of it races the client's next create (Codex Desktop marks the live turn
    failed and the parent conversation stalls after sub-agent handoffs).
    """
    return not body.get("previous_response_id") and not responses_input_items(body.get("input"))


class ShimServer:
    def __init__(self, settings_path: Path = DEFAULT_SETTINGS, host: str = DEFAULT_HOST):
        self.settings = ModelSettings(settings_path)
        self.host = host
        self.timeout = ClientTimeout(total=None, sock_connect=120, sock_read=None)
        # Remote/explicit models (slow discovery, long TTL). Live local server
        # routes are re-applied on every read via ``settings.with_local_servers``.
        self._models_cache: tuple[float, list[ShimModel]] | None = None
        self._models_load_lock = asyncio.Lock()
        self._catalog_refresh_task: asyncio.Task[None] | None = None
        self._local_watch_task: asyncio.Task[None] | None = None
        self._published_local_signature: tuple[tuple[Any, ...], ...] | None = None
        self._health_snapshot: dict[str, Any] = {
            "ok": True,
            "models": 0,
            "chatgpt_passthrough": False,
            "cursor_passthrough": False,
            "auto_router": False,
        }
        self._chatgpt_conversation_cache = ChatgptConversationCache(_chatgpt_conversations_dir())
        self.picker_token = secrets.token_urlsafe(32)
        self._chatgpt_compaction_locks: dict[str, asyncio.Lock] = {}
        self._chatgpt_auth_refresh_lock = asyncio.Lock()
        self._compact_timeout = ClientTimeout(total=300, sock_connect=120, sock_read=300)
        self._active_ws_passthroughs: dict[int, WsPassthroughSession] = {}

    async def _refresh_chatgpt_auth(self, failed_token: str) -> tuple[str, str] | None:
        """Coalesced single OAuth refresh on 401 so concurrent threads self-heal."""
        from .discover import refresh_codex_auth_tokens

        async with self._chatgpt_auth_refresh_lock:
            current, account_id, _ = _load_chatgpt_auth_tokens()
            if current and current != failed_token:
                return current, account_id
            refreshed = await asyncio.to_thread(
                refresh_codex_auth_tokens,
                DEFAULT_CODEX_AUTH.expanduser(),
            )
            if not refreshed:
                return None
            new_token, new_account_id, _ = _load_chatgpt_auth_tokens()
            if not new_token:
                return None
            print("[chatgpt-auth] refreshed expired OAuth token after 401", flush=True)
            return new_token, new_account_id

    def _register_ws_passthrough(self, passthrough: WsPassthroughSession) -> None:
        self._active_ws_passthroughs[id(passthrough)] = passthrough

    def _unregister_ws_passthrough(self, passthrough: WsPassthroughSession) -> None:
        self._active_ws_passthroughs.pop(id(passthrough), None)

    async def _invalidate_chatgpt_ws_native_chains(
        self,
        *,
        thread_id: str | None = None,
        session_key: str | None = None,
    ) -> None:
        """Clear native prev_id chain tracking for matching inbound WS sessions.

        Important: do **not** close upstream sockets here, and do **not**
        broadcast-invalidate unrelated threads when ``thread_id`` is absent
        (e.g. Dot side-calls or unscoped HTTP requests). Parent HTTP turns,
        spawned subagents, and Dots run concurrently; invalidating only the
        matching thread (or matching non-unscoped session) prevents cross-thread
        chain disruption.
        """
        if thread_id is None and (not session_key or session_key == "_unscoped"):
            return
        for passthrough in list(self._active_ws_passthroughs.values()):
            if thread_id is not None:
                if not passthrough.matches_thread(thread_id):
                    continue
            elif not passthrough.matches_session(session_key):
                continue
            passthrough.invalidate_native_chain(CHATGPT_WS_URL)

    def _chatgpt_compaction_lock(self, session_key: str) -> asyncio.Lock:
        lock = self._chatgpt_compaction_locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._chatgpt_compaction_locks[session_key] = lock
        return lock

    def _session_key(self, request: web.Request, *, body: Mapping[str, Any] | None = None) -> str:
        fallback = str(body.get("prompt_cache_key") or "").strip() if isinstance(body, Mapping) else None
        return session_key_from_headers(request.headers, fallback_key=fallback or None)

    def _cache_scope(self, request: web.Request, *, body: Mapping[str, Any] | None = None) -> CacheScope:
        fallback = str(body.get("prompt_cache_key") or "").strip() if isinstance(body, Mapping) else None
        return cache_scope_from_headers(request.headers, fallback_key=fallback or None)

    async def _compaction_acquire_chatgpt_lock(self, request: CompactionRequest) -> asyncio.Lock:
        return self._chatgpt_compaction_lock(request.session_key)

    async def _post_chatgpt_native_compact(
        self,
        request: web.Request,
        compact_body: dict[str, Any],
        *,
        upstream_model: str,
        requested_slug: str,
    ) -> web.StreamResponse | web.Response:
        forwarded = _sanitize_chatgpt_compact_passthrough_body(
            compact_body,
            lite_mode=_has_chatgpt_responses_lite_header(request.headers),
        )
        forwarded["model"] = upstream_model
        access_token, account_id, auth_err = _load_chatgpt_auth_tokens()
        if not access_token:
            raise web.HTTPUnauthorized(text=auth_err or "~/.codex/auth.json not found")
        headers = _chatgpt_passthrough_upstream_headers(
            request,
            access_token=access_token,
            account_id=account_id,
            accept="application/json",
        )
        url = "https://chatgpt.com/backend-api/codex/responses/compact"
        _log_compaction_upstream_trace(phase="pre-native-compact", url=url, forwarded=forwarded)
        log_upstream_request("chatgpt-compact", url, forwarded)
        async with ClientSession(timeout=self._compact_timeout) as session:
            posted = await post_chatgpt_with_retry(
                session,
                url,
                json=forwarded,
                headers=headers,
                disconnect_fn=lambda: _request_disconnected(request),
            )
            upstream = posted.response
            upstream_forward_headers = observe_upstream_response("chatgpt-compact-passthrough", upstream)
            if posted.status >= 400:
                text = posted.error_text or ""
                status = posted.status
                content_type = posted.content_type or "text/plain"
                if status == 404:
                    print(
                        "[chatgpt-compact] upstream missing (known): "
                        "POST /codex/responses/compact 404; Desktop owns remote compact v2; "
                        "shim will not synthesize compact",
                        flush=True,
                    )
                else:
                    _, message = parse_upstream_error(text, status)
                    print(f"[err] chatgpt-compact returned {status}: {message[:500]}", flush=True)
                    _log_compaction_upstream_trace(
                        phase="native-compact-error",
                        url=url,
                        forwarded=forwarded,
                        status=status,
                        response_text=text,
                    )
                    log_upstream_response("chatgpt-compact", url, status, text, request_body=forwarded)
                if upstream is not None:
                    upstream.release()
                return _upstream_text_response(
                    status,
                    text,
                    content_type=content_type,
                    upstream_headers=upstream_forward_headers,
                )
            payload = await upstream.json(content_type=None)
        usage = payload.get("usage") if isinstance(payload, dict) else None
        observe_upstream_response(
            "chatgpt-compact-passthrough",
            upstream,
            usage=usage if isinstance(usage, dict) else None,
        )
        _log_upstream_status(
            "chatgpt-compact",
            url,
            200,
            message=f"output_items={len(payload.get('output') or []) if isinstance(payload, dict) else 0}",
        )
        log_upstream_response(
            "chatgpt-compact",
            url,
            200,
            json.dumps(payload, default=str)[:12_000] if isinstance(payload, dict) else "",
            request_body=forwarded,
        )
        _rewrite_response_model(payload, requested_slug or None)
        response = web.json_response(payload)
        apply_upstream_headers_to_response(response, upstream_headers_from_response(upstream))
        upstream.release()
        return response

    async def _compaction_native_chatgpt(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
    ) -> NativeAttemptResult:
        upstream_model = request.upstream_model or chatgpt_upstream_model(request.requested_slug)
        compact_body = build_native_compact_body(
            prepared,
            body=request.body,
            upstream_model=upstream_model,
            requested_slug=request.requested_slug,
            settings=request.settings,
            session_key=request.session_key,
        )
        log_compaction_upstream_body(
            route="native-chatgpt",
            phase="request",
            input_items=compact_body.get("input") or [],
            model=request.requested_slug,
            sanitization_dropped=prepared.stats.get("sanitization_dropped", 0),
            sanitization_preserved=prepared.stats.get("sanitization_preserved", 0),
        )
        async with self._chatgpt_compaction_lock(request.session_key):
            response = await self._post_chatgpt_native_compact(
                request.http_request,
                compact_body,
                upstream_model=upstream_model,
                requested_slug=request.requested_slug,
            )
        if response.status >= 400:
            text = response.text or ""
            _, message = parse_upstream_error(text, response.status)
            merged_warnings = enrich_orphan_upstream_warning(message, prepared.warnings)
            for warning in merged_warnings:
                if warning not in prepared.warnings:
                    print(f"[warn] compaction: {warning}", flush=True)
            return NativeAttemptResult(
                native_status=response.status,
                native_message=message,
                error_response=response,
                upstream_context=(
                    f"{request.requested_slug} → {upstream_model} @ "
                    "https://chatgpt.com/backend-api/codex/responses/compact"
                ),
            )
        try:
            payload = json.loads(response.text or "{}")
        except json.JSONDecodeError:
            return NativeAttemptResult(error_response=response)
        if not isinstance(payload, dict):
            return NativeAttemptResult(error_response=response)
        item = native_item_from_payload(payload)
        if item is None:
            item = compaction_output_item("Compaction summary unavailable.")
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        _log_upstream_status(
            "chatgpt-compact",
            "https://chatgpt.com/backend-api/codex/responses/compact",
            200,
        )
        return NativeAttemptResult(item=item, usage=usage, legacy_payload=payload)

    async def _compaction_native_cursor(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
    ) -> NativeAttemptResult:
        compact_body = build_native_compact_body(
            prepared,
            body=request.body,
            upstream_model=cursor_upstream_model(request.requested_slug),
            requested_slug=request.requested_slug,
            settings=request.settings,
            session_key=request.session_key,
        )
        compact_body["model"] = request.requested_slug
        response = await self._cursor_passthrough(
            request.http_request,
            compact_body,
            response_model_override=request.requested_slug,
            upstream_model=cursor_upstream_model(request.requested_slug),
            force_non_stream=True,
        )
        if response.status >= 400:
            text = response.text or ""
            _, message = parse_upstream_error(text, response.status)
            return NativeAttemptResult(
                native_status=response.status,
                native_message=message,
                error_response=response,
                upstream_context=(
                    f"{request.requested_slug} → {cursor_upstream_model(request.requested_slug)} "
                    "@ cursor-agent"
                ),
            )
        try:
            payload = json.loads(response.text or "{}")
        except json.JSONDecodeError:
            return NativeAttemptResult(error_response=response)
        if not isinstance(payload, dict):
            return NativeAttemptResult(error_response=response)
        item = native_item_from_payload(payload)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        return NativeAttemptResult(item=item, usage=usage)

    async def _compaction_native_byok(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
    ) -> NativeAttemptResult:
        route = request.route
        if route is None:
            route = await self._route(request.body)
        tool_types = request.tool_types or responses_tool_type_map(request.body.get("tools"))
        tool_resolve = request.tool_resolve or responses_tool_resolve_map(request.body.get("tools"))
        compact_body = build_byok_compact_body(
            prepared,
            body=request.body,
            upstream_model=route.model,
            settings=request.settings,
            session_key=request.session_key,
        )
        log_compaction_upstream_body(
            route="native-byok",
            phase="request",
            input_items=compact_body.get("input") or [],
            model=route.slug,
            sanitization_dropped=prepared.stats.get("sanitization_dropped", 0),
            sanitization_preserved=prepared.stats.get("sanitization_preserved", 0),
        )
        summary, usage, error_response = await self._fetch_byok_compact_summary(
            request.http_request,
            route,
            compact_body,
            tool_types=tool_types,
            tool_resolve=tool_resolve,
        )
        if error_response is not None:
            text = error_response.text if isinstance(error_response, web.Response) else ""
            status = error_response.status if isinstance(error_response, web.Response) else 502
            _, message = parse_upstream_error(text, status)
            return NativeAttemptResult(
                native_status=status,
                native_message=message,
                error_response=error_response,
                upstream_context=byok_upstream_context(route),
            )
        if summary.strip():
            return NativeAttemptResult(item=compaction_output_item(summary), usage=usage)
        return NativeAttemptResult(
            native_status=502,
            native_message="empty compaction summary from BYOK native compact",
            error_response=web.json_response(
                _responses_error_payload(route.slug, "upstream_error", "empty compaction summary"),
                status=502,
            ),
        )

    async def _compaction_summarization_chatgpt(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
        native_message: str,
    ) -> SummarizationAttemptResult:
        upstream_model = request.upstream_model or chatgpt_upstream_model(request.requested_slug)
        resolver = CompactionModelResolver(request.settings)
        resolved = await resolver.resolve(requested_slug=request.requested_slug, body=request.body)
        summarization_slug = resolved.summarization_slug
        compact_body = build_summarization_compact_body(
            prepared,
            body=request.body,
            upstream_model=upstream_model,
            requested_slug=summarization_slug,
            settings=request.settings,
            session_key=request.session_key,
            stream=True,
        )
        log_compaction_upstream_body(
            route="summarization-chatgpt",
            phase="fallback-request",
            input_items=compact_body.get("input") or [],
            model=summarization_slug,
            sanitization_dropped=prepared.stats.get("sanitization_dropped", 0),
            sanitization_preserved=prepared.stats.get("sanitization_preserved", 0),
        )
        _log_compaction_upstream_trace(
            phase="pre-summarization-fallback",
            url="https://chatgpt.com/backend-api/codex/responses",
            forwarded=compact_body,
        )
        log_upstream_request("chatgpt-summarization-compact", "https://chatgpt.com/backend-api/codex/responses", compact_body)
        response = await self._chatgpt_passthrough(
            request.http_request,
            compact_body,
            response_model_override=summarization_slug,
            upstream_model=upstream_model,
            allow_byok_fallback=False,
            collect_stream=True,
        )
        return self._summarization_result_from_chatgpt_response(compact_body, response)

    def _summarization_result_from_chatgpt_response(
        self,
        compact_body: dict[str, Any],
        response: web.StreamResponse | web.Response,
    ) -> SummarizationAttemptResult:
        if not isinstance(response, web.Response) or response.status >= 400:
            text = response.text if isinstance(response, web.Response) else ""
            status = response.status if isinstance(response, web.Response) else None
            _log_compaction_upstream_trace(
                phase="summarization-fallback-error",
                url="https://chatgpt.com/backend-api/codex/responses",
                forwarded=compact_body,
                status=status,
                response_text=text,
            )
            return SummarizationAttemptResult(error_response=response)
        try:
            payload = json.loads(response.text or "{}")
        except json.JSONDecodeError:
            return SummarizationAttemptResult(error_response=response)
        if not isinstance(payload, dict):
            return SummarizationAttemptResult(error_response=response)
        summary = self._summary_from_compact_upstream_payload(payload)
        if not summary.strip():
            return SummarizationAttemptResult(error_response=response)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        cached = None
        if isinstance(usage, dict):
            details = usage.get("input_tokens_details")
            if isinstance(details, dict):
                cached = details.get("cached_tokens")
        _log_upstream_status(
            "chatgpt-summarization-compact",
            "https://chatgpt.com/backend-api/codex/responses",
            response.status,
            message=f"summary_chars={len(summary)} cached_tokens={cached}",
        )
        return SummarizationAttemptResult(summary=summary, usage=usage)

    async def _compaction_summarization_cursor(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
        native_message: str,
    ) -> SummarizationAttemptResult:
        resolver = CompactionModelResolver(request.settings)
        resolved = await resolver.resolve(requested_slug=request.requested_slug, body=request.body)
        summarization_slug = resolved.summarization_slug
        compact_body = build_summarization_compact_body(
            prepared,
            body={**request.body, "model": summarization_slug},
            upstream_model=cursor_upstream_model(summarization_slug),
            requested_slug=summarization_slug,
            settings=request.settings,
            session_key=request.session_key,
            stream=False,
        )
        response = await self._cursor_passthrough(
            request.http_request,
            compact_body,
            response_model_override=summarization_slug,
            upstream_model=cursor_upstream_model(summarization_slug),
            force_non_stream=True,
        )
        if not isinstance(response, web.Response) or response.status >= 400:
            return SummarizationAttemptResult(error_response=response)
        try:
            payload = json.loads(response.text or "{}")
        except json.JSONDecodeError:
            return SummarizationAttemptResult(error_response=response)
        if not isinstance(payload, dict):
            return SummarizationAttemptResult(error_response=response)
        summary = compaction_summary_from_output(payload.get("output"))
        if not summary.strip():
            return SummarizationAttemptResult(error_response=response)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        return SummarizationAttemptResult(summary=summary, usage=usage)

    async def _compaction_summarization_byok(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
        native_message: str,
    ) -> SummarizationAttemptResult:
        route = request.route
        if route is None:
            route = await self._route(request.body)
        resolver = CompactionModelResolver(
            request.settings,
            route_fn=self._route,
            has_credentials_fn=byok_model_has_credentials,
        )
        resolved = await resolver.resolve(requested_slug=request.requested_slug, body=request.body)
        summarization_slug = resolved.summarization_slug
        fallback_body = {**request.body, "model": summarization_slug}
        route = await self._route(fallback_body)
        tool_types = request.tool_types or responses_tool_type_map(request.body.get("tools"))
        tool_resolve = request.tool_resolve or responses_tool_resolve_map(request.body.get("tools"))
        compact_body = build_byok_compact_body(
            prepared,
            body=fallback_body,
            upstream_model=route.model,
            for_summarization=True,
            settings=request.settings,
            session_key=request.session_key,
        )
        log_compaction_upstream_body(
            route="summarization-byok",
            phase="fallback-request",
            input_items=compact_body.get("input") or [],
            model=route.slug,
            sanitization_dropped=prepared.stats.get("sanitization_dropped", 0),
            sanitization_preserved=prepared.stats.get("sanitization_preserved", 0),
        )
        summary, usage, error_response = await self._fetch_byok_compact_summary(
            request.http_request,
            route,
            compact_body,
            tool_types=tool_types,
            tool_resolve=tool_resolve,
        )
        if error_response is not None:
            return SummarizationAttemptResult(
                error_response=error_response,
                upstream_context=byok_upstream_context(route),
            )
        return SummarizationAttemptResult(summary=summary, usage=usage)

    async def _compaction_tertiary_byok(
        self,
        request: CompactionRequest,
        prepared: PreparedInput,
        native_message: str,
        tertiary_slug: str,
    ) -> SummarizationAttemptResult:
        fallback_body = {**request.body, "model": tertiary_slug, "input": prepared.summarization_input}
        route = await self._route(fallback_body)
        tool_types = request.tool_types or responses_tool_type_map(request.body.get("tools"))
        tool_resolve = request.tool_resolve or responses_tool_resolve_map(request.body.get("tools"))
        compact_body = build_byok_compact_body(
            prepared,
            body=fallback_body,
            upstream_model=route.model,
            for_summarization=True,
            settings=request.settings,
            session_key=request.session_key,
        )
        log_compaction_upstream_body(
            route="tertiary-byok",
            phase="fallback-request",
            input_items=compact_body.get("input") or [],
            model=route.slug,
            sanitization_dropped=prepared.stats.get("sanitization_dropped", 0),
            sanitization_preserved=prepared.stats.get("sanitization_preserved", 0),
        )
        summary, usage, error_response = await self._fetch_byok_compact_summary(
            request.http_request,
            route,
            compact_body,
            tool_types=tool_types,
            tool_resolve=tool_resolve,
        )
        if error_response is not None:
            return SummarizationAttemptResult(
                error_response=error_response,
                upstream_context=byok_upstream_context(route),
            )
        return SummarizationAttemptResult(summary=summary, usage=usage)

    async def _run_compaction_orchestrator(
        self,
        request: web.Request,
        body: dict[str, Any],
        stripped_input: list[Any],
        *,
        provider: Literal["chatgpt", "cursor", "byok"],
        requested_slug: str,
        upstream_model: str | None = None,
        route: ShimModel | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
        transport: Literal["v2", "legacy_compact"] = "v2",
        skip_native: bool = False,
        preset_native_message: str = "",
    ):
        compaction_request = compaction_request_from_v2(
            self,
            request,
            body,
            stripped_input,
            provider=provider,
            requested_slug=requested_slug,
            upstream_model=upstream_model,
            route=route,
            tool_types=tool_types,
            tool_resolve=tool_resolve,
            transport=transport,
            skip_native=skip_native,
            preset_native_message=preset_native_message,
        )
        orchestrator = compaction_orchestrator_for(self)
        return await orchestrator.run(compaction_request)

    def app(self) -> web.Application:
        allowed_hosts = build_allowed_hosts(self.host)
        app = web.Application(
            client_max_size=64 * 1024 * 1024,
            middlewares=[host_guard_middleware(allowed_hosts)],
        )
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/chat/completions", self.chat_completions)
        app.router.add_post("/v1/messages", self.anthropic_messages)
        app.router.add_get("/v1/responses", self.responses_websocket)
        app.router.add_post("/v1/responses", self.responses)
        app.router.add_post("/v1/responses/compact", self.responses_compact)
        app.router.add_post("/v1/images/generations", self.images_generations)
        app.router.add_post("/v1/images/edits", self.images_edits)
        app.router.add_post("/v1/alpha/search", self.alpha_search)
        app.router.add_get("/picker", self.picker_page)
        app.router.add_get("/api/models", self.api_models)
        app.router.add_post("/api/switch", self.switch_model)
        app.router.add_post("/_cursor_bridge/v1/invoke", self.cursor_bridge_invoke)
        app.router.add_post("/_cursor_bridge/v1/wait", self.cursor_bridge_wait)
        app.router.add_post("/_cursor_bridge/v1/poll", self.cursor_bridge_poll)
        app.router.add_route("*", "/v1/{tail:.+}", self.proxy_chatgpt_codex_passthrough)
        return app

    async def _on_startup(self, _app: web.Application) -> None:
        try:
            self._health_snapshot = await asyncio.wait_for(
                asyncio.to_thread(self._startup_health_snapshot),
                timeout=_STARTUP_REFRESH_TIMEOUT_SEC,
            )
        except Exception:
            self._health_snapshot = {
                **self._health_snapshot,
                "chatgpt_passthrough": chatgpt_passthrough_available(),
                "cursor_passthrough": cursor_passthrough_available(),
            }
        # Warm the oc-free fingerprint version probe off the serve loop so the
        # first oc-free request never blocks on `opencode --version`.
        from .discover import detect_opencode_cli_version

        asyncio.get_running_loop().run_in_executor(None, detect_opencode_cli_version)
        if _CATALOG_REFRESH_INITIAL_DELAY_SEC is not None:
            self._catalog_refresh_task = asyncio.create_task(self._catalog_refresh_loop())
            self._local_watch_task = asyncio.create_task(self._local_servers_watch_loop())

    async def _on_cleanup(self, _app: web.Application) -> None:
        tasks = [task for task in (self._catalog_refresh_task, self._local_watch_task) if task is not None]
        self._catalog_refresh_task = None
        self._local_watch_task = None
        for task in tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _catalog_refresh_loop(self) -> None:
        delay = _CATALOG_REFRESH_INITIAL_DELAY_SEC
        if delay is None:
            return
        await asyncio.sleep(max(0.0, float(delay)))
        while True:
            try:
                await self._refresh_models_and_publish()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[catalog-refresh] failed: {exc}", flush=True)
            await asyncio.sleep(_MODELS_CACHE_TTL_SEC)

    async def _refresh_models_and_publish(self) -> None:
        from .discover import expire_models_dev_catalog_cache, expire_opencode_cli_models_cache

        expire_models_dev_catalog_cache()
        expire_opencode_cli_models_cache()
        base = await asyncio.to_thread(self.settings.load_base)
        self._models_cache = (time.monotonic(), base)
        models = await asyncio.to_thread(self.settings.with_local_servers, base)
        self._health_snapshot = self._compute_health_snapshot_from_models(models)
        self._published_local_signature = local_routes_signature(models)
        await asyncio.to_thread(self._persist_refreshed_catalogs, models)

    async def _local_servers_watch_loop(self) -> None:
        while True:
            try:
                interval = self.settings.local_servers_config().poll_interval_sec
            except (OSError, ValueError) as exc:
                print(f"[local-servers] settings unreadable, watch stopped: {exc}", flush=True)
                return
            if interval <= 0:
                return
            await asyncio.sleep(interval)
            try:
                await self._republish_if_local_servers_changed()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[local-servers] check failed: {exc}", flush=True)

    async def _republish_if_local_servers_changed(self) -> bool:
        """Republish the Desktop catalog when a local server starts, stops or changes."""
        models = await self._load_models()
        signature = local_routes_signature(models)
        previous = self._published_local_signature
        self._published_local_signature = signature
        if previous is None or previous == signature:
            return False
        slugs = ",".join(entry[0] for entry in signature) or "none"
        print(f"[local-servers] changed live={slugs}; republishing catalog", flush=True)
        self._health_snapshot = self._compute_health_snapshot_from_models(models)
        await asyncio.to_thread(self._persist_refreshed_catalogs, models)
        return True

    def _persist_refreshed_catalogs(self, models: list[ShimModel]) -> None:
        from . import cli

        try:
            desktop = cli._publish_catalog(models, self.settings.load_router(), self.settings.path)
        except Exception as exc:
            print(f"[catalog-refresh] publish failed: {exc}", flush=True)
            return
        catalog_models = 0
        try:
            catalog_models = len(json.loads(desktop.read_text()).get("models", []))
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            pass
        print(
            f"[catalog-refresh] published {catalog_models} Desktop catalog entries "
            f"chatgpt_cache={DEFAULT_CODEX_MODELS_CACHE} desktop={desktop}",
            flush=True,
        )

    def _startup_health_snapshot(self) -> dict[str, Any]:
        return self._compute_health_snapshot_from_models(self.settings.load_explicit())

    def _compute_health_snapshot_from_models(self, models: list[ShimModel]) -> dict[str, Any]:
        usable = usable_byok_models(models)
        chatgpt_ok = chatgpt_passthrough_available()
        cursor_ok = cursor_passthrough_available()
        passthrough_count = len(chatgpt_passthrough_slugs(skip_live=True)) if chatgpt_ok else 0
        if cursor_ok:
            passthrough_count += len(cursor_passthrough_display_names())
        config = self.settings.load_router()
        auto_router = bool(
            config and router_module.router_is_active(config, available_model_slugs(models))
        )
        return {
            "ok": True,
            "models": len(usable) + passthrough_count,
            "chatgpt_passthrough": chatgpt_ok,
            "cursor_passthrough": cursor_ok,
            "auto_router": auto_router,
        }

    def models_cached_or_load(self) -> list[ShimModel]:
        """Sync model list for paths that cannot await ``_load_models`` (e.g. compaction)."""
        now = time.monotonic()
        cached = self._models_cache
        if cached is not None and now - cached[0] < _MODELS_CACHE_TTL_SEC:
            return self.settings.with_local_servers(cached[1])
        base = self.settings.load_base()
        self._models_cache = (time.monotonic(), base)
        return self.settings.with_local_servers(base)

    async def _load_models(self) -> list[ShimModel]:
        return await asyncio.to_thread(self.settings.with_local_servers, await self._load_base_models())

    async def _load_base_models(self) -> list[ShimModel]:
        now = time.monotonic()
        cached = self._models_cache
        if cached is not None and now - cached[0] < _MODELS_CACHE_TTL_SEC:
            return cached[1]
        async with self._models_load_lock:
            now = time.monotonic()
            cached = self._models_cache
            if cached is not None and now - cached[0] < _MODELS_CACHE_TTL_SEC:
                return cached[1]
            base = await asyncio.to_thread(self.settings.load_base)
            self._models_cache = (time.monotonic(), base)
            return base

    async def picker_page(self, _request: web.Request) -> web.Response:
        return web.Response(text=_picker_html(self.picker_token), content_type="text/html")

    async def api_models(self, _request: web.Request) -> web.Response:
        current = _current_managed_model()
        data: list[dict[str, Any]] = []
        router_config = await self._active_router()
        if router_config is not None:
            data.append(
                {
                    "slug": router_config.slug,
                    "display_name": router_config.display_name,
                    "provider": "auto",
                    "active": current == router_config.slug,
                }
            )
        if chatgpt_passthrough_available():
            for slug, display_name in chatgpt_passthrough_display_names().items():
                data.append(
                    {
                        "slug": slug,
                        "display_name": display_name,
                        "provider": "chatgpt",
                        "active": current == slug,
                    }
                )
        if cursor_passthrough_available():
            for slug, display_name in cursor_passthrough_display_names().items():
                data.append(
                    {
                        "slug": slug,
                        "display_name": display_name,
                        "provider": "cursor",
                        "active": current == slug,
                    }
                )
        for m in usable_byok_models(await self._load_models()):
            data.append(
                {
                    "slug": m.slug,
                    "display_name": m.display_name,
                    "provider": m.provider,
                    "active": current == m.slug,
                }
            )
        return web.json_response(sort_catalog_entries(data))

    def _valid_picker_token(self, request: web.Request) -> bool:
        token = request.headers.get(PICKER_TOKEN_HEADER, "")
        return secrets.compare_digest(token, self.picker_token)

    async def switch_model(self, request: web.Request) -> web.Response:
        if not self._valid_picker_token(request):
            return web.json_response({"error": "forbidden"}, status=403)
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        slug = str(body.get("slug") or "").strip()
        if not slug:
            return web.json_response({"error": "slug is required"}, status=400)
        models = usable_byok_models(await self._load_models())
        valid = {m.slug for m in models}
        display_for: dict[str, str] = {m.slug: m.display_name for m in models}
        router_config = await self._active_router()
        if router_config is not None:
            valid.add(router_config.slug)
            display_for[router_config.slug] = router_config.display_name
        if chatgpt_passthrough_available():
            valid.update(chatgpt_passthrough_slugs())
            display_for.update(chatgpt_passthrough_display_names())
        if cursor_passthrough_available():
            valid.update(cursor_passthrough_display_names())
            display_for.update(cursor_passthrough_display_names())
        if slug not in valid:
            return web.json_response({"error": f"unknown model: {slug}"}, status=404)
        _set_active_model(slug, display_for.get(slug, slug))
        restart = bool(body.get("restart_codex"))
        if restart:
            _restart_codex_app()
        return web.json_response({"ok": True, "model": slug, "restarted": restart})

    def _auto_router_active_now(self) -> bool:
        config = self.settings.load_router()
        if not config or not config.effective_enabled:
            return False
        cached = self._models_cache
        if cached is None:
            return bool(self._health_snapshot.get("auto_router"))
        return router_module.router_is_active(config, available_model_slugs(cached[1]))

    async def health(self, _request: web.Request) -> web.Response:
        snap = dict(self._health_snapshot)
        snap["auto_router"] = self._auto_router_active_now()
        return web.json_response(snap)

    async def models(self, _request: web.Request) -> web.Response:
        now = int(time.time())
        data: list[dict[str, Any]] = []
        router_config = await self._active_router()
        if router_config is not None:
            data.append(router_module.router_models_entry(router_config, now))
        if chatgpt_passthrough_available():
            data.extend(
                {"id": slug, "object": "model", "created": now, "owned_by": "chatgpt"}
                for slug in chatgpt_passthrough_slugs()
            )
        if cursor_passthrough_available():
            data.extend(
                {
                    "id": slug,
                    "object": "model",
                    "created": now,
                    "owned_by": "cursor",
                }
                for slug in cursor_passthrough_display_names()
            )
        data.extend(
            {
                "id": model.slug,
                "object": "model",
                "created": now,
                "owned_by": "codex-shim",
            }
            for model in usable_byok_models(await self._load_models())
        )
        return web.json_response({"object": "list", "data": sort_catalog_entries(data, slug_key="id")})

    async def images_generations(self, request: web.Request) -> web.Response:
        return await self._proxy_chatgpt_codex_json(
            request,
            "https://chatgpt.com/backend-api/codex/images/generations",
            "chatgpt-images-generations",
        )

    async def images_edits(self, request: web.Request) -> web.Response:
        return await self._proxy_chatgpt_codex_json(
            request,
            "https://chatgpt.com/backend-api/codex/images/edits",
            "chatgpt-images-edits",
        )

    async def alpha_search(self, request: web.Request) -> web.Response:
        """Proxy Codex web search (``POST /v1/alpha/search``).

        The built-in web-search tool posts ``alpha/search`` on the provider
        base. A missing route is aiohttp's ``404: Not Found``.
        """
        return await self._proxy_chatgpt_codex_json(
            request,
            "https://chatgpt.com/backend-api/codex/alpha/search",
            "chatgpt-search",
            rewrite_catalog_model=True,
        )

    async def _proxy_chatgpt_codex_json(
        self,
        request: web.Request,
        url: str,
        surface: str,
        *,
        rewrite_catalog_model: bool = False,
    ) -> web.Response:
        """Forward a JSON Codex tool call to chatgpt.com with ChatGPT auth."""
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise web.HTTPBadRequest(text="invalid JSON") from exc
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="JSON object required")
        if rewrite_catalog_model:
            model = str(body.get("model") or "")
            if model and is_chatgpt_passthrough_slug(model):
                upstream_model = chatgpt_upstream_model(model)
                if upstream_model and upstream_model != model:
                    print(
                        f"[{surface}] model {model} -> {upstream_model}",
                        flush=True,
                    )
                    body["model"] = upstream_model
        access_token, account_id, auth_err = _load_chatgpt_auth_tokens()
        if not access_token:
            raise web.HTTPUnauthorized(text=auth_err or "~/.codex/auth.json not found")
        headers = _chatgpt_passthrough_upstream_headers(
            request,
            access_token=access_token,
            account_id=account_id,
            accept="application/json",
            default_beta=None,
            rewrite_ws_beta=False,
        )
        logged = _redact_codex_tool_body(body)
        if surface == "chatgpt-search":
            print(f"[chatgpt-search] {_search_log_summary(body)}", flush=True)
        log_upstream_request(surface, url, logged)

        async with ClientSession(timeout=self.timeout) as session:
            posted = await post_chatgpt_with_retry(
                session,
                url,
                json=body,
                headers=headers,
                disconnect_fn=lambda: _request_disconnected(request),
            )
            if posted.status == 401:
                refreshed = await self._refresh_chatgpt_auth(access_token)
                if refreshed is not None:
                    if posted.response is not None:
                        posted.response.release()
                    access_token, account_id = refreshed
                    headers = _chatgpt_passthrough_upstream_headers(
                        request,
                        access_token=access_token,
                        account_id=account_id,
                        accept="application/json",
                        default_beta=None,
                        rewrite_ws_beta=False,
                    )
                    posted = await post_chatgpt_with_retry(
                        session,
                        url,
                        json=body,
                        headers=headers,
                        disconnect_fn=lambda: _request_disconnected(request),
                    )
            upstream = posted.response
            upstream_forward_headers = observe_upstream_response(surface, upstream)
            if posted.status >= 400 or upstream is None:
                text = posted.error_text or ""
                log_upstream_response(
                    surface,
                    url,
                    posted.status,
                    text,
                    request_body=logged,
                )
                if upstream is not None:
                    upstream.release()
                return _upstream_text_response(
                    posted.status or 502,
                    text,
                    content_type=posted.content_type or "application/json",
                    upstream_headers=upstream_forward_headers,
                )
            try:
                raw = await upstream.read()
            finally:
                upstream.release()
        log_upstream_response(surface, url, posted.status, request_body=logged)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            response = web.Response(status=posted.status, body=raw, content_type="application/json")
            apply_upstream_headers_to_response(response, upstream_forward_headers)
            return response
        response = web.json_response(payload, status=posted.status)
        apply_upstream_headers_to_response(response, upstream_forward_headers)
        return response

    async def proxy_chatgpt_codex_passthrough(self, request: web.Request) -> web.StreamResponse:
        """Transparent catch-all proxy from ``/v1/<tail>`` to ``chatgpt.com/backend-api/codex/<tail>``.

        Ensures new ChatGPT Codex inference endpoints (``alpha/history/v2``,
        ``alpha/notes/v2/*``, ``realtime/*``, ``files``, etc.) pass straight
        through without needing per-endpoint shim handlers or payload rewrites.
        """
        tail = str(request.match_info.get("tail") or "").lstrip("/")
        if not tail:
            raise web.HTTPNotFound()
        access_token, account_id, auth_err = _load_chatgpt_auth_tokens()
        if not access_token:
            raise web.HTTPUnauthorized(text=auth_err or "~/.codex/auth.json not found")

        query = f"?{request.query_string}" if request.query_string else ""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await self._proxy_chatgpt_codex_ws(
                request,
                f"wss://chatgpt.com/backend-api/codex/{tail}{query}",
                access_token=access_token,
                account_id=account_id,
            )

        url = f"https://chatgpt.com/backend-api/codex/{tail}{query}"
        headers = chatgpt_passthrough_generic_headers(
            request.headers,
            access_token=access_token,
            account_id=account_id,
        )
        raw_body = await request.read()
        content_type = (request.headers.get("Content-Type") or "").lower()
        if raw_body and "json" in content_type:
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = None
            if isinstance(parsed, dict):
                model = str(parsed.get("model") or "")
                if model and is_chatgpt_passthrough_slug(model):
                    upstream_model = chatgpt_upstream_model(model)
                    if upstream_model and upstream_model != model:
                        parsed["model"] = upstream_model
                        raw_body = json.dumps(parsed, separators=(",", ":")).encode("utf-8")

        started = time.monotonic()
        query_keys = sorted(set(request.query.keys()))
        query_note = f" query_keys={query_keys}" if query_keys else ""
        async with ClientSession(timeout=self.timeout) as session:
            for attempt in range(2):
                async with session.request(
                    request.method,
                    url,
                    data=raw_body if raw_body else None,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    if upstream.status == 401 and attempt == 0:
                        refreshed = await self._refresh_chatgpt_auth(access_token)
                        if refreshed is not None:
                            access_token, account_id = refreshed
                            headers = chatgpt_passthrough_generic_headers(
                                request.headers,
                                access_token=access_token,
                                account_id=account_id,
                            )
                            continue
                    upstream_headers = observe_upstream_response(f"chatgpt-proxy:{tail}", upstream)
                    upstream_ct = (upstream.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" in upstream_ct:
                        print(
                            f"[chatgpt-proxy] {request.method} /v1/{tail}{query_note} "
                            f"req_bytes={len(raw_body)} status={upstream.status} ct={upstream_ct} stream=true",
                            flush=True,
                        )
                        response = web.StreamResponse(status=upstream.status)
                        apply_upstream_headers_to_response(response, upstream_headers)
                        await response.prepare(request)
                        total_bytes = 0
                        async for chunk in upstream.content.iter_any():
                            if not chunk:
                                continue
                            total_bytes += len(chunk)
                            await response.write(chunk)
                        await response.write_eof()
                        elapsed_ms = int((time.monotonic() - started) * 1000)
                        print(
                            f"[chatgpt-proxy] {request.method} /v1/{tail} stream-end "
                            f"resp_bytes={total_bytes} elapsed={elapsed_ms}ms",
                            flush=True,
                        )
                        return response
                    body = await upstream.read()
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    err_note = ""
                    if upstream.status >= 400 and body:
                        preview = body[:300].decode("utf-8", "replace").replace("\n", " ")
                        err_note = f" err={preview!r}"
                    print(
                        f"[chatgpt-proxy] {request.method} /v1/{tail}{query_note} "
                        f"req_bytes={len(raw_body)} status={upstream.status} ct={upstream_ct or '-'} "
                        f"resp_bytes={len(body)} elapsed={elapsed_ms}ms{err_note}",
                        flush=True,
                    )
                    response = web.Response(status=upstream.status, body=body)
                    apply_upstream_headers_to_response(response, upstream_headers)
                    return response
        raise web.HTTPBadGateway(text="chatgpt proxy retry exhausted")

    async def _proxy_chatgpt_codex_ws(
        self,
        request: web.Request,
        url: str,
        *,
        access_token: str,
        account_id: str,
    ) -> web.WebSocketResponse:
        started = time.monotonic()
        client_ws = web.WebSocketResponse(compress=True, heartbeat=30, max_msg_size=WS_MAX_MSG_SIZE)
        await client_ws.prepare(request)
        headers = chatgpt_passthrough_ws_upstream_headers(
            request.headers,
            access_token=access_token,
            account_id=account_id,
            default_beta=None,
        )
        print(f"[chatgpt-proxy-ws] connecting {url}", flush=True)
        try:
            async with ClientSession(timeout=self.timeout) as session:
                async with session.ws_connect(
                    url,
                    headers=headers,
                    heartbeat=30,
                    max_msg_size=WS_MAX_MSG_SIZE,
                ) as upstream_ws:
                    async def _client_to_upstream() -> None:
                        async for msg in client_ws:
                            if msg.type == WSMsgType.TEXT:
                                await upstream_ws.send_str(msg.data)
                            elif msg.type == WSMsgType.BINARY:
                                await upstream_ws.send_bytes(msg.data)
                            elif msg.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
                                break

                    async def _upstream_to_client() -> None:
                        async for msg in upstream_ws:
                            if msg.type == WSMsgType.TEXT:
                                await client_ws.send_str(msg.data)
                            elif msg.type == WSMsgType.BINARY:
                                await client_ws.send_bytes(msg.data)
                            elif msg.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
                                break

                    tasks = [
                        asyncio.create_task(_client_to_upstream()),
                        asyncio.create_task(_upstream_to_client()),
                    ]
                    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    print(f"[chatgpt-proxy-ws] closed url={url} elapsed={elapsed_ms}ms", flush=True)
        except Exception as exc:
            print(f"[chatgpt-proxy-ws] failed url={url} err={exc}", flush=True)
            if not client_ws.closed:
                await client_ws.close(code=1011, message=str(exc)[:120].encode("utf-8", "ignore"))
        return client_ws

    async def chat_completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        body = await self._maybe_apply_auto_router(body)
        route = await self._route(body)
        if route.is_openai_responses:
            raise web.HTTPBadGateway(
                text="openai-responses provider does not support /v1/chat/completions"
            )
        if route.is_openai_chat:
            forwarded = dict(body)
            forwarded["model"] = route.model
            if "messages" in forwarded:
                forwarded["messages"] = _normalize_roles(forwarded["messages"])
            return await self._post_openai_chat(request, route, forwarded, as_responses=False)
        if route.is_anthropic:
            forwarded = chat_to_anthropic(body, route.model, route.max_output_tokens)
            return await self._post_anthropic(request, route, forwarded, as_responses=False)
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    async def anthropic_messages(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        route = await self._route(body)
        if route.is_openai_chat:
            forwarded = anthropic_messages_to_chat(body, route.model, route.max_output_tokens)
            return await self._post_openai_chat_as_anthropic(request, route, forwarded)
        if route.is_anthropic:
            forwarded = dict(body)
            forwarded["model"] = route.model
            return await self._post_anthropic_messages(request, route, forwarded)
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    async def responses_websocket(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(compress=True, heartbeat=30, max_msg_size=WS_MAX_MSG_SIZE)
        await ws.prepare(request)
        passthrough: WsPassthroughSession | None = None
        holder: dict[str, WsPassthroughSession | None] = {"session": None}
        inbox: asyncio.Queue[Any] = asyncio.Queue()
        pump = asyncio.create_task(_pump_client_websocket(ws, inbox, lambda: holder["session"]))
        pinger = DownstreamPinger(lambda: ping_websocket(ws), owner_task=asyncio.current_task())
        pinger.start()
        try:
            async with ClientSession(timeout=self.timeout) as http_session:
                while True:
                    msg = await inbox.get()
                    if msg is None:
                        break
                    if msg.type == WSMsgType.TEXT:
                        try:
                            payload = json.loads(msg.data)
                        except json.JSONDecodeError:
                            await _write_ws_error(ws, 400, "invalid_request_error", "invalid JSON websocket frame")
                            continue
                        if not isinstance(payload, dict):
                            await _write_ws_error(ws, 400, "invalid_request_error", "websocket frame must be a JSON object")
                            continue
                        if payload.get("type") != "response.create":
                            frame_type = payload.get("type")
                            if frame_type in {"response.interrupt", "response.cancel"}:
                                # Late interrupt/cancel racing with turn end or closed lane is benign;
                                # injecting a synthetic 400 error frame would disrupt the client WS.
                                print(
                                    f"[ws] ignoring late frame type={frame_type!r} (no active upstream lane)",
                                    flush=True,
                                )
                                continue
                            print(
                                f"[ws] no upstream websocket for frame type={frame_type!r}",
                                flush=True,
                            )
                            await _write_ws_error(
                                ws,
                                400,
                                "invalid_request_error",
                                f"no upstream websocket for frame type {frame_type!r}",
                            )
                            continue
                        body = {k: v for k, v in payload.items() if k != "type"}
                        _log_client_request(
                            "/v1/responses/ws",
                            body,
                            transport="ws",
                            thread_id=thread_id_from_headers(request.headers),
                        )
                        if await self._maybe_handle_ws_compaction_v2(request, ws, payload):
                            continue
                        target = await self._resolve_ws_passthrough_target(payload)
                        if target is not None and ws_passthrough_enabled():
                            if passthrough is None:
                                passthrough = WsPassthroughSession(
                                    client_session=http_session,
                                    client_ws=ws,
                                    client_transport_closed=lambda: _request_transport_closed(request),
                                )
                                holder["session"] = passthrough
                                self._register_ws_passthrough(passthrough)
                            try:
                                handled = await self._handle_ws_passthrough_response_create(
                                    request,
                                    passthrough,
                                    payload,
                                    target,
                                )
                            except ClientDisconnected:
                                print("[ws-passthrough] client gone mid-relay; closing session", flush=True)
                                break
                            if handled:
                                continue
                        if target is not None and target.kind == "chatgpt":
                            await self._handle_chatgpt_response_create_websocket_http(
                                request,
                                ws,
                                payload,
                                target,
                                http_session=http_session,
                            )
                            continue
                        await self._handle_local_response_create_websocket(
                            request,
                            ws,
                            payload,
                            http_session=http_session,
                        )
                    elif msg.type == WSMsgType.BINARY:
                        await _write_ws_error(ws, 400, "invalid_request_error", "binary websocket frames are not supported")
                    elif msg.type == WSMsgType.ERROR:
                        break
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
            if passthrough is not None:
                # Also on cancellation (client gone): never leave upstream lanes open.
                self._unregister_ws_passthrough(passthrough)
                await passthrough.close_upstream()
            await pinger.stop()
        return ws

    @dataclass(frozen=True)
    class _WsPassthroughTarget:
        kind: Literal["chatgpt", "openai_responses"]
        requested_slug: str
        upstream_model: str
        response_model_override: str | None
        route: ShimModel | None = None
        access_token: str | None = None
        account_id: str | None = None

    async def _resolve_ws_passthrough_target(self, payload: dict[str, Any]) -> _WsPassthroughTarget | None:
        requested = str(payload.get("model") or "")
        if is_chatgpt_passthrough_slug(requested):
            access_token, account_id, _ = _load_chatgpt_auth_tokens()
            if not access_token:
                return None
            upstream_model = chatgpt_upstream_model(requested)
            return self._WsPassthroughTarget(
                kind="chatgpt",
                requested_slug=requested,
                upstream_model=upstream_model,
                response_model_override=requested if requested != upstream_model else None,
                access_token=access_token,
                account_id=account_id,
            )
        body = await self._maybe_apply_auto_router(dict(payload))
        model = str(body.get("model") or requested)
        if is_cursor_passthrough_slug(model):
            return None
        if self._needs_image_gen(body) or self._needs_image_followup(body):
            return None
        if is_session_title_request(body) and chatgpt_passthrough_available():
            return None
        try:
            route = await self._route(body)
        except web.HTTPException:
            return None
        if not route.is_openai_responses:
            return None
        return self._WsPassthroughTarget(
            kind="openai_responses",
            requested_slug=route.slug,
            upstream_model=route.model,
            response_model_override=route.slug if route.slug != route.model else None,
            route=route,
        )

    async def _handle_ws_passthrough_response_create(
        self,
        request: web.Request,
        passthrough: WsPassthroughSession,
        payload: dict[str, Any],
        target: _WsPassthroughTarget,
    ) -> bool:
        """Returns True when handled (including HTTP fallback). False to use local bridge."""
        if target.kind == "chatgpt":
            return await self._handle_chatgpt_ws_passthrough_response_create(
                request,
                passthrough,
                payload,
                target,
            )

        route = target.route
        assert route is not None
        raw_body = {k: v for k, v in payload.items() if k != "type"}
        body = prepare_codex_byok_responses_body(raw_body, request.headers)
        forwarded = self._apply_responses_input_pipeline(
            body,
            request,
            context="turn",
            surface=ContinuationSurface.WS,
            route=ContinuationRoute.BYOK,
        )
        tool_types = responses_tool_type_map(forwarded.get("tools"))
        forwarded = prepare_openai_responses_upstream_body(forwarded)
        forwarded["model"] = route.model
        forwarded["stream"] = True
        headers = openai_responses_ws_upstream_headers(
            request.headers,
            api_key=route.api_key or None,
            extra_headers=route.extra_headers,
        )
        upstream_url = responses_websocket_url(route.base_url)
        source = f"byok-openai-responses-ws:{route.slug}"
        collector = ChatgptPassthroughResponseCollector(forwarded)
        custom_call_ids: set[str] = set()

        def rewrite_event(event: dict[str, Any]) -> dict[str, Any]:
            return rewrite_openai_responses_custom_payload(
                event,
                tool_types,
                custom_call_ids=custom_call_ids,
            )

        def on_event(event: dict[str, Any]) -> None:
            collector.record(rewrite_event(event) if isinstance(event, dict) else event)

        try:
            await passthrough.connect_upstream(upstream_url, headers)
        except WsPassthroughConnectError as exc:
            print(f"[ws-passthrough] upstream connect failed url={upstream_url} err={exc}", flush=True)
            return False

        client_ws = passthrough.client_ws

        async def write_event(event: dict[str, Any]) -> None:
            if isinstance(event, dict):
                event = rewrite_event(event)
            await _write_ws_json(client_ws, event)

        while True:
            try:
                await passthrough.send_response_create(forwarded, upstream_url=upstream_url)
                await passthrough.relay_until_terminal(
                    source=source,
                    upstream_url=upstream_url,
                    model_override=target.response_model_override,
                    on_event=on_event,
                    rewrite_model=_rewrite_response_model,
                    write_event=write_event,
                )
                break
            except WsPassthroughConnectError as exc:
                if await await_ws_throttle(passthrough, upstream_url, exc):
                    try:
                        await passthrough.connect_upstream(upstream_url, headers)
                    except WsPassthroughConnectError as retry_exc:
                        print(
                            f"[ws-passthrough] upstream reconnect failed url={upstream_url} err={retry_exc}",
                            flush=True,
                        )
                        return False
                    continue
                print(f"[ws-passthrough] upstream relay failed url={upstream_url} err={exc}", flush=True)
                return False
        self._cache_collected_turn(request, raw_body, collector)
        return True

    async def _handle_chatgpt_ws_passthrough_response_create(
        self,
        request: web.Request,
        passthrough: WsPassthroughSession,
        payload: dict[str, Any],
        target: _WsPassthroughTarget,
    ) -> bool:
        raw_body = {k: v for k, v in payload.items() if k != "type"}
        scope = self._cache_scope(request, body=raw_body)
        access_token = target.access_token or ""
        account_id = target.account_id or ""
        headers = chatgpt_passthrough_ws_upstream_headers(
            request.headers,
            access_token=access_token,
            account_id=account_id,
        )
        upstream_url = CHATGPT_WS_URL
        source = "chatgpt-passthrough-ws"
        passthrough.note_thread_id(scope.thread_id)
        passthrough.note_session_key(scope.session_key)

        async def _fallback_to_http(reason: str) -> bool:
            print(reason, flush=True)
            await self._handle_chatgpt_response_create_websocket_http(
                request,
                passthrough.client_ws,
                payload,
                target,
                http_session=passthrough.client_session,
            )
            return True

        try:
            _, connection_reused = await passthrough.connect_upstream(
                upstream_url,
                headers,
            )
        except WsPassthroughConnectError as exc:
            if exc.status == 401 and access_token:
                refreshed = await self._refresh_chatgpt_auth(access_token)
                if refreshed is not None:
                    access_token, account_id = refreshed
                    target = self._WsPassthroughTarget(
                        kind=target.kind,
                        requested_slug=target.requested_slug,
                        upstream_model=target.upstream_model,
                        response_model_override=target.response_model_override,
                        route=target.route,
                        access_token=access_token,
                        account_id=account_id,
                    )
                    headers = chatgpt_passthrough_ws_upstream_headers(
                        request.headers,
                        access_token=access_token,
                        account_id=account_id,
                    )
                    try:
                        _, connection_reused = await passthrough.connect_upstream(
                            upstream_url,
                            headers,
                        )
                    except WsPassthroughConnectError as retry_exc:
                        return await _fallback_to_http(
                            f"[ws-passthrough] upstream connect after 401 refresh failed; "
                            f"http-fallback url={upstream_url} err={retry_exc}"
                        )
                else:
                    return await _fallback_to_http(
                        f"[ws-passthrough] upstream connect failed; http-fallback url={upstream_url} err={exc}"
                    )
            else:
                return await _fallback_to_http(
                    f"[ws-passthrough] upstream connect failed; http-fallback url={upstream_url} err={exc}"
                )

        force_expand = False
        handshake_probe = _is_ws_handshake_probe(raw_body)
        for attempt in range(2):
            forwarded = self._prepare_chatgpt_passthrough_body_ws(
                raw_body,
                scope=scope,
                upstream_connection_reused=connection_reused,
                last_upstream_chained_response_id=passthrough.last_upstream_chained_response_id(upstream_url),
                force_expand=force_expand,
                request_headers=request.headers,
            )
            forwarded["model"] = target.upstream_model
            if "stream" in raw_body:
                forwarded["stream"] = True
            _log_chatgpt_passthrough_trace(request, forwarded, headers, phase="pre-upstream-ws")
            collector = ChatgptPassthroughResponseCollector(forwarded)

            def on_event(event: dict[str, Any], *, _collector: ChatgptPassthroughResponseCollector = collector) -> None:
                _collector.record(event)

            client_ws = passthrough.client_ws
            suppress_terminal = attempt == 0 and bool(raw_body.get("previous_response_id"))

            async def write_event(event: dict[str, Any]) -> None:
                await _write_ws_json(client_ws, event)

            def forward_terminal(event: dict[str, Any]) -> bool:
                if not suppress_terminal:
                    return True
                return not is_previous_response_id_upstream_event(event)

            stale_reused_reconnect = False
            while True:
                try:
                    await passthrough.send_response_create(forwarded, upstream_url=upstream_url)
                    terminal = await passthrough.relay_until_terminal(
                        source=source,
                        upstream_url=upstream_url,
                        model_override=target.response_model_override,
                        on_event=on_event,
                        rewrite_model=_rewrite_response_model,
                        write_event=write_event,
                        forward_terminal=forward_terminal,
                        emit_failed_on_unmapped_error=not handshake_probe,
                    )
                    break
                except WsPassthroughConnectError as exc:
                    if await await_ws_throttle(passthrough, upstream_url, exc):
                        try:
                            _, connection_reused = await passthrough.connect_upstream(
                                upstream_url,
                                headers,
                            )
                        except WsPassthroughConnectError as retry_exc:
                            return await _fallback_to_http(
                                f"[ws-passthrough] upstream reconnect after throttle failed; "
                                f"http-fallback url={upstream_url} err={retry_exc}"
                            )
                        continue
                    if connection_reused and attempt == 0:
                        print(
                            f"[ws-passthrough] reused upstream lane closed ({exc}); "
                            f"reconnecting fresh WS url={upstream_url}",
                            flush=True,
                        )
                        stale_reused_reconnect = True
                        break
                    return await _fallback_to_http(
                        f"[ws-passthrough] upstream relay failed; http-fallback url={upstream_url} err={exc}"
                    )
            if stale_reused_reconnect:
                force_expand = True
                connection_reused = False
                await passthrough.close_upstream(upstream_url)
                try:
                    _, connection_reused = await passthrough.connect_upstream(
                        upstream_url,
                        headers,
                    )
                except WsPassthroughConnectError as exc:
                    return await _fallback_to_http(
                        f"[ws-passthrough] reconnect after stale lane failed; http-fallback url={upstream_url} err={exc}"
                    )
                continue
            if (
                terminal is not None
                and is_previous_response_id_upstream_event(terminal)
                and raw_body.get("previous_response_id")
                and not force_expand
            ):
                print(
                    "[chatgpt-ws] prev_id upstream error; reconnecting and retrying with cache expansion",
                    flush=True,
                )
                force_expand = True
                connection_reused = False
                await passthrough.close_upstream(upstream_url)
                try:
                    _, connection_reused = await passthrough.connect_upstream(
                        upstream_url,
                        headers,
                    )
                except WsPassthroughConnectError as exc:
                    return await _fallback_to_http(
                        f"[ws-passthrough] reconnect after prev_id error failed; http-fallback url={upstream_url} err={exc}"
                    )
                continue
            if (
                attempt == 1
                and terminal is not None
                and is_previous_response_id_upstream_event(terminal)
                and raw_body.get("previous_response_id")
            ):
                return await _fallback_to_http("[chatgpt-ws] expand retry still failed; http-fallback")
            break

        if collector.completed_response_id:
            # Only a completed response advances the native upstream chain. A
            # partial one is served from the in-memory snapshot via expansion.
            passthrough.note_chained_response(upstream_url, collector.response_id)
        self._cache_collected_turn(request, raw_body, collector)
        return True

    async def _handle_chatgpt_response_create_websocket_http(
        self,
        request: web.Request,
        ws: web.WebSocketResponse,
        payload: dict[str, Any],
        target: _WsPassthroughTarget,
        *,
        http_session: ClientSession,
    ) -> None:
        raw_body = {k: v for k, v in payload.items() if k != "type"}
        scope = self._cache_scope(request, body=raw_body)
        await self._invalidate_chatgpt_ws_native_chains(
            thread_id=scope.thread_id,
            session_key=scope.session_key,
        )
        forwarded = self._prepare_chatgpt_passthrough_body_http(
            raw_body,
            scope=scope,
            request_headers=request.headers,
        )
        forwarded["model"] = target.upstream_model
        forwarded["stream"] = True
        headers = _chatgpt_passthrough_upstream_headers(
            request,
            access_token=target.access_token or "",
            account_id=target.account_id or "",
            accept="text/event-stream",
        )
        _log_chatgpt_passthrough_trace(request, forwarded, headers, phase="pre-upstream-ws-http-fallback")
        url = "https://chatgpt.com/backend-api/codex/responses"
        print(f"[ws-passthrough] http-fallback POST {url}", flush=True)
        log_upstream_request("chatgpt-passthrough-ws-http", url, forwarded)

        posted = await post_chatgpt_with_retry(
            http_session,
            url,
            json=forwarded,
            headers=headers,
            disconnect_fn=lambda: _request_disconnected(request) or bool(getattr(ws, "closed", False)),
        )
        upstream = posted.response
        upstream_forward_headers = observe_upstream_response("chatgpt-passthrough-ws", upstream)
        if posted.status >= 400:
            text = posted.error_text or ""
            code, message = parse_upstream_error(text, posted.status)
            log_upstream_response(
                "chatgpt-passthrough-ws-http",
                url,
                posted.status,
                text,
                request_body=forwarded,
                stream=True,
            )
            if upstream is not None:
                upstream.release()
            await _write_ws_error(ws, posted.status, code, message, upstream=True)
            return
        collector = ChatgptPassthroughResponseCollector(forwarded)
        try:
            await _relay_sse_response_to_ws(
                upstream,
                request,
                ws,
                response_model_override=target.response_model_override,
                collector=collector,
                upstream_forward_headers=upstream_forward_headers,
                emit_failed_on_unmapped_error=not _is_ws_handshake_probe(raw_body),
            )
        finally:
            self._cache_collected_turn(request, raw_body, collector)
            await _close_upstream(upstream)

    async def _handle_response_create_websocket(
        self,
        request: web.Request,
        ws: web.WebSocketResponse,
        payload: dict[str, Any],
    ) -> None:
        """Legacy entrypoint kept for tests; production uses responses_websocket loop."""
        target = await self._resolve_ws_passthrough_target(payload)
        if target is not None and ws_passthrough_enabled():
            async with ClientSession(timeout=self.timeout) as http_session:
                passthrough = WsPassthroughSession(client_session=http_session, client_ws=ws)
                if await self._handle_ws_passthrough_response_create(request, passthrough, payload, target):
                    await passthrough.close_upstream()
                    return
                await self._handle_local_response_create_websocket(
                    request,
                    ws,
                    payload,
                    http_session=http_session,
                )
            return
        if is_chatgpt_passthrough_slug(str(payload.get("model") or "")):
            access_token, account_id, auth_err = _load_chatgpt_auth_tokens()
            if not access_token:
                await _write_ws_error(ws, 401, "unauthorized", auth_err or "~/.codex/auth.json not found")
                return
            upstream_model = chatgpt_upstream_model(str(payload.get("model") or ""))
            requested = str(payload.get("model") or "")
            target = self._WsPassthroughTarget(
                kind="chatgpt",
                requested_slug=requested,
                upstream_model=upstream_model,
                response_model_override=requested if requested != upstream_model else None,
                access_token=access_token,
                account_id=account_id,
            )
            async with ClientSession(timeout=self.timeout) as http_session:
                await self._handle_chatgpt_response_create_websocket_http(
                    request,
                    ws,
                    payload,
                    target,
                    http_session=http_session,
                )
            return
        async with ClientSession(timeout=self.timeout) as http_session:
            await self._handle_local_response_create_websocket(
                request,
                ws,
                payload,
                http_session=http_session,
            )

    async def _handle_local_response_create_websocket(
        self,
        request: web.Request,
        ws: web.WebSocketResponse,
        payload: dict[str, Any],
        *,
        http_session: ClientSession | None = None,
    ) -> None:
        forwarded = {k: v for k, v in payload.items() if k != "type"}
        forwarded["stream"] = True
        url = f"{request.scheme}://{request.host}/v1/responses"
        headers = openai_upstream_headers(
            request.headers,
            accept="text/event-stream",
        )
        session = http_session
        if session is None:
            async with ClientSession(timeout=self.timeout) as owned:
                await self._relay_local_response_create_over_http(owned, url, forwarded, headers, request, ws)
            return
        await self._relay_local_response_create_over_http(session, url, forwarded, headers, request, ws)

    async def _relay_local_response_create_over_http(
        self,
        session: ClientSession,
        url: str,
        forwarded: dict[str, Any],
        headers: dict[str, str],
        request: web.Request,
        ws: web.WebSocketResponse,
    ) -> None:
        posted = await retry_aiohttp_post(
            session,
            url,
            json=forwarded,
            headers=headers,
            policy=retry_policy_from_env(),
            label="local-response-create-http",
            disconnect_fn=lambda: _request_disconnected(request) or bool(getattr(ws, "closed", False)),
        )
        if posted.status >= 400:
            text = posted.error_text or ""
            code, message = parse_upstream_error(text, posted.status)
            await _write_ws_error(ws, posted.status, code, message, upstream=True)
            return
        upstream = posted.response
        try:
            await _relay_sse_response_to_ws(
                upstream,
                request,
                ws,
            )
        finally:
            await _close_upstream(upstream)

    async def responses(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        _log_incoming_request("/v1/responses", body)
        body = await self._maybe_apply_auto_router(body)
        try:
            return await self._responses_after_route(request, body)
        except QuotaWaitAborted as exc:
            model = str(body.get("model") or "")
            print(f"[quota] stopped /v1/responses model={model!r} without completing the turn", flush=True)
            response = _sse_response()
            await response.prepare(request)
            await write_quota_abort_stream(response, model=model, notice=exc.notice)
            await response.write_eof()
            return response

    async def _responses_after_route(self, request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        compaction_response = await self._maybe_handle_http_compaction_v2(request, body)
        if compaction_response is not None:
            return compaction_response
        model = str(body.get("model") or "")
        if is_chatgpt_passthrough_slug(model):
            upstream = chatgpt_upstream_model(model)
            override = model if model != upstream else None
            return await self._chatgpt_passthrough(
                request,
                body,
                response_model_override=override,
                upstream_model=upstream,
            )
        title_response = await self._maybe_session_title_passthrough(request, body)
        if title_response is not None:
            return title_response
        if is_cursor_passthrough_slug(model):
            return await self._cursor_passthrough(
                request,
                body,
                response_model_override=model,
                upstream_model=cursor_upstream_model(model),
            )
        if self._needs_image_gen(body) or self._needs_image_followup(body):
            return await self._chatgpt_passthrough(request, body, response_model_override=model)
        route = await self._route(body)
        tool_types = responses_tool_type_map(body.get("tools"))
        tool_resolve = responses_tool_resolve_map(body.get("tools"))
        body = prepare_codex_byok_responses_body(body, request.headers)
        body = self._apply_responses_input_pipeline(body, request, context="turn")
        if route.is_openai_responses:
            return await self._post_openai_responses(request, route, body)
        if route.is_openai_chat:
            forwarded = responses_to_chat(body, route.model, reasoning_efforts=chat_reasoning_efforts(route))
            return await self._post_openai_chat(
                request,
                route,
                forwarded,
                as_responses=True,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
                responses_body=body,
            )
        if route.is_anthropic:
            forwarded = responses_to_anthropic(body, route.model, route.max_output_tokens)
            return await self._post_anthropic(
                request,
                route,
                forwarded,
                as_responses=True,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
                responses_body=body,
            )
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    def _summary_from_compact_upstream_payload(self, payload: dict[str, Any]) -> str:
        item = compaction_item_from_response_payload(payload)
        if item is not None:
            return decode_shim_compaction_summary(item.get("encrypted_content")) or ""
        return compaction_summary_from_output(payload.get("output"))

    async def _maybe_handle_http_compaction_v2(
        self,
        request: web.Request,
        body: dict[str, Any],
    ) -> web.StreamResponse | web.Response | None:
        model = str(body.get("model") or "")
        if is_chatgpt_passthrough_slug(model):
            return None
        try:
            stripped_input = strip_terminal_compaction_trigger(body.get("input"))
        except CompactionTriggerError as exc:
            return web.json_response(
                _responses_error_payload(model or "unknown", "invalid_request_error", str(exc)),
                status=400,
            )
        if stripped_input is None:
            return None
        _log_client_request("/v1/responses compaction-v2", body)
        return await self._responses_compaction_v2(request, body, stripped_input)

    async def _maybe_handle_ws_compaction_v2(
        self,
        request: web.Request,
        ws: web.WebSocketResponse,
        payload: dict[str, Any],
    ) -> bool:
        body = {k: v for k, v in payload.items() if k != "type"}
        body = await self._maybe_apply_auto_router(body)
        model = str(body.get("model") or "")
        if is_chatgpt_passthrough_slug(model):
            return False
        try:
            stripped_input = strip_terminal_compaction_trigger(body.get("input"))
        except CompactionTriggerError as exc:
            await _write_ws_error(ws, 400, "invalid_request_error", str(exc))
            return True
        if stripped_input is None:
            return False
        _log_client_request("ws compaction-v2", body, transport="ws")
        compaction_item, response_slug, usage, error_response = await self._resolve_compaction_v2_result(
            request,
            body,
            stripped_input,
        )
        if error_response is not None:
            text = error_response.text if isinstance(error_response, web.Response) else ""
            code, message = parse_upstream_error(text, error_response.status)
            _log_client_response(
                "ws compaction-v2",
                error_response.status,
                detail=message,
                code=code,
            )
            await _ws_error_from_http_response(ws, error_response)
            return True
        summary_chars = len(decode_shim_compaction_summary(compaction_item.get("encrypted_content")) or "")
        _log_client_response(
            "ws compaction-v2",
            200,
            detail=f"compaction item id={compaction_item.get('id')!r} summary_chars={summary_chars}",
        )
        await _write_compaction_v2_ws(ws, response_slug, compaction_item, usage)
        return True

    async def _resolve_compaction_v2_result(
        self,
        request: web.Request,
        body: dict[str, Any],
        stripped_input: list[Any],
        *,
        route: ShimModel | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any] | None, web.StreamResponse | web.Response | None]:
        model = str(body.get("model") or "")
        log_compaction_input_snapshot(
            "pre-expand",
            stripped_input,
            model=model,
            previous_response_id=body.get("previous_response_id"),
        )
        if is_chatgpt_passthrough_slug(model) or is_cursor_passthrough_slug(model) or body.get("previous_response_id"):
            stripped_input = self._expand_responses_stripped_input(
                request,
                body,
                stripped_input,
                context="compaction",
            )
        log_compaction_input_snapshot(
            "post-expand",
            stripped_input,
            model=model,
            previous_response_id=body.get("previous_response_id"),
        )
        print(
            f"[compaction-v2] resolve model={model!r} stripped_input_items={len(stripped_input)}",
            flush=True,
        )
        try:
            if is_chatgpt_passthrough_slug(model):
                result = await self._run_compaction_orchestrator(
                    request,
                    body,
                    stripped_input,
                    provider="chatgpt",
                    requested_slug=model,
                    upstream_model=chatgpt_upstream_model(model),
                )
                return result.item, model, result.usage, None
            if is_cursor_passthrough_slug(model):
                result = await self._run_compaction_orchestrator(
                    request,
                    body,
                    stripped_input,
                    provider="cursor",
                    requested_slug=model,
                )
                return result.item, model, result.usage, None
            if route is None:
                route = await self._route(body)
            if tool_types is None:
                tool_types = responses_tool_type_map(body.get("tools"))
            if tool_resolve is None:
                tool_resolve = responses_tool_resolve_map(body.get("tools"))
            result = await self._run_compaction_orchestrator(
                request,
                body,
                stripped_input,
                provider="byok",
                requested_slug=route.slug,
                route=route,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
            )
            return result.item, route.slug, result.usage, None
        except CompactionOrchestratorError as exc:
            slug = model or (route.slug if route else "unknown")
            error_response = _compaction_orchestrator_error_response(slug, exc)
            return {}, slug, None, error_response

    async def _responses_compaction_v2(
        self,
        request: web.Request,
        body: dict[str, Any],
        stripped_input: list[Any],
        *,
        route: ShimModel | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
    ) -> web.StreamResponse:
        compaction_item, response_slug, usage, error_response = await self._resolve_compaction_v2_result(
            request,
            body,
            stripped_input,
            route=route,
            tool_types=tool_types,
            tool_resolve=tool_resolve,
        )
        if error_response is not None:
            response_slug = response_slug or str(body.get("model") or "unknown")
            text = error_response.text if isinstance(error_response, web.Response) else ""
            code, message = parse_upstream_error(text, error_response.status)
            _log_client_response(
                "http compaction-v2",
                error_response.status,
                detail=message,
                code=code,
            )
            if body.get("stream"):
                return await _stream_responses_error_from_http_response(
                    request,
                    response_slug,
                    error_response,
                    slug="compaction-v2",
                )
            text = error_response.text or ""
            code, message = parse_upstream_error(text, error_response.status)
            print(f"[err] compaction-v2 returned {error_response.status}: {message[:500]}", flush=True)
            return web.json_response(
                _responses_error_payload(response_slug, code, message),
                status=error_response.status,
            )
        summary_chars = len(decode_shim_compaction_summary(compaction_item.get("encrypted_content")) or "")
        _log_client_response(
            "http compaction-v2",
            200,
            detail=f"compaction item id={compaction_item.get('id')!r} summary_chars={summary_chars}",
        )
        return await _stream_compaction_v2_sse(request, response_slug, compaction_item, usage)

    async def _fetch_byok_compact_summary(
        self,
        request: web.Request,
        route: ShimModel,
        compact_body: dict[str, Any],
        *,
        tool_types: dict[str, str] | None,
        tool_resolve: dict[str, tuple[str | None, str]] | None,
    ) -> tuple[str, dict[str, Any] | None, web.StreamResponse | web.Response | None]:
        compact_body = prepare_codex_byok_responses_body(compact_body, request.headers)
        compact_body = self._apply_responses_input_pipeline(
            compact_body,
            request,
            context="compaction",
        )
        compact_body["stream"] = False
        _log_upstream_io_detail(
            surface="byok-compact",
            phase="pre-request",
            url=f"{route.slug}:{route.provider}",
            forwarded=compact_body,
        )
        if route.is_openai_responses:
            upstream_response = await self._post_openai_responses(request, route, compact_body)
            if not isinstance(upstream_response, web.Response) or upstream_response.status >= 400:
                _log_upstream_response_from_http(
                    "byok-compact-openai-responses",
                    route.slug,
                    upstream_response,
                )
                return "", None, upstream_response
            try:
                payload = json.loads(upstream_response.text or "{}")
            except json.JSONDecodeError:
                return "", None, upstream_response
            if not isinstance(payload, dict):
                return "", None, upstream_response
            summary = self._summary_from_compact_upstream_payload(payload)
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
            _log_upstream_status("byok-compact-openai-responses", route.slug, 200, message=f"summary_chars={len(summary)}")
            return summary, usage, None
        if route.is_openai_chat:
            forwarded = responses_to_chat(compact_body, route.model, reasoning_efforts=chat_reasoning_efforts(route))
            forwarded["stream"] = False
            upstream_response = await self._post_openai_chat(
                request,
                route,
                forwarded,
                as_responses=True,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
            )
            if not isinstance(upstream_response, web.Response) or upstream_response.status >= 400:
                _log_upstream_response_from_http("byok-compact-openai-chat", route.slug, upstream_response)
                return "", None, upstream_response
            try:
                payload = json.loads(upstream_response.text or "{}")
            except json.JSONDecodeError:
                return "", None, upstream_response
            if not isinstance(payload, dict):
                return "", None, upstream_response
            summary = self._summary_from_compact_upstream_payload(payload)
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
            _log_upstream_status("byok-compact-openai-chat", route.slug, 200, message=f"summary_chars={len(summary)}")
            return summary, usage, None
        if route.is_anthropic:
            forwarded = responses_to_anthropic(compact_body, route.model, route.max_output_tokens)
            forwarded["stream"] = False
            upstream_response = await self._post_anthropic(
                request,
                route,
                forwarded,
                as_responses=True,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
            )
            if not isinstance(upstream_response, web.Response) or upstream_response.status >= 400:
                _log_upstream_response_from_http("byok-compact-anthropic", route.slug, upstream_response)
                return "", None, upstream_response
            try:
                payload = json.loads(upstream_response.text or "{}")
            except json.JSONDecodeError:
                return "", None, upstream_response
            if not isinstance(payload, dict):
                return "", None, upstream_response
            summary = self._summary_from_compact_upstream_payload(payload)
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
            _log_upstream_status("byok-compact-anthropic", route.slug, 200, message=f"summary_chars={len(summary)}")
            return summary, usage, None
        error = web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")
        return "", None, web.json_response(
            _responses_error_payload(route.slug, "upstream_error", error.text),
            status=502,
        )

    async def responses_compact(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        _log_incoming_request("/v1/responses/compact", body)
        body = await self._maybe_apply_auto_router(body)
        model = str(body.get("model") or "")
        input_items = body.get("input") or []
        if not isinstance(input_items, list):
            input_items = [input_items] if input_items is not None else []

        async def _compact_json_response(
            *,
            provider: Literal["chatgpt", "cursor", "byok"],
            requested_slug: str,
            upstream_model: str | None = None,
            route: ShimModel | None = None,
        ) -> web.StreamResponse | web.Response:
            try:
                result = await self._run_compaction_orchestrator(
                    request,
                    body,
                    input_items,
                    provider=provider,
                    requested_slug=requested_slug,
                    upstream_model=upstream_model,
                    route=route,
                    tool_types=responses_tool_type_map(body.get("tools")),
                    tool_resolve=responses_tool_resolve_map(body.get("tools")),
                    transport="legacy_compact",
                )
            except CompactionOrchestratorError as exc:
                return _compaction_orchestrator_error_response(requested_slug, exc)
            if result.legacy_payload is not None:
                payload = copy.deepcopy(result.legacy_payload)
                _rewrite_response_model(payload, requested_slug)
                for output_item in payload.get("output") or []:
                    if isinstance(output_item, dict) and "model" in output_item:
                        output_item["model"] = requested_slug
                return web.json_response(payload)
            summary = decode_shim_compaction_summary(result.item.get("encrypted_content")) or ""
            return web.json_response(compact_response_payload(requested_slug, summary, result.usage))

        if is_chatgpt_passthrough_slug(model):
            return await self._chatgpt_compact_passthrough(
                request,
                body,
                upstream_model=chatgpt_upstream_model(model),
            )
        if is_cursor_passthrough_slug(model):
            return await _compact_json_response(provider="cursor", requested_slug=model)
        route = await self._route(body)
        return await _compact_json_response(provider="byok", requested_slug=route.slug, route=route)

    async def _maybe_session_title_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
    ) -> web.StreamResponse | None:
        """Desktop names threads via the selected model. Route those through ChatGPT title candidates."""
        if not is_session_title_request(body):
            return None
        if not chatgpt_passthrough_available():
            return None
        requested = str(body.get("model") or "")
        if is_chatgpt_passthrough_slug(requested):
            return None
        candidates = _served_session_title_candidates()
        last: web.StreamResponse | None = None
        for index, candidate in enumerate(candidates):
            title_body = apply_session_title_candidate(body, candidate)
            print(
                f"[title] {requested} -> {candidate.slug} chatgpt passthrough"
                + (f" effort={candidate.reasoning_effort}" if candidate.reasoning_effort else ""),
                flush=True,
            )
            last = await self._chatgpt_passthrough(
                request,
                title_body,
                response_model_override=requested or candidate.slug,
                upstream_model=chatgpt_upstream_model(candidate.slug),
                allow_byok_fallback=False,
                invalidate_ws_chains=False,
            )
            if last.status < 400:
                return last
            remaining = candidates[index + 1 :]
            if remaining:
                next_slug = remaining[0].slug
                print(
                    f"[title] {candidate.slug} failed status={last.status}; trying {next_slug}",
                    flush=True,
                )
        return last

    def _needs_image_gen(self, body: dict[str, Any]) -> bool:
        tools = body.get("tools") or []
        image_tool_names: set[str] = set()
        non_image_tool_count = 0
        for tool in tools:
            if not isinstance(tool, dict):
                non_image_tool_count += 1
                continue
            tool_type = str(tool.get("type") or "")
            fn = tool.get("function") or tool.get("name") or {}
            name = fn.get("name") if isinstance(fn, dict) else fn
            normalized = f"{tool_type} {name or ''}".lower()
            is_image_tool = tool_type in {"image_generation", "image_gen"} or ("image" in normalized and "gen" in normalized)
            if is_image_tool:
                image_tool_names.add(str(name or tool_type))
            else:
                non_image_tool_count += 1
        if not image_tool_names:
            return False

        tool_choice = body.get("tool_choice")
        if isinstance(tool_choice, str):
            if any(name.lower() in tool_choice.lower() for name in image_tool_names):
                return True
        elif isinstance(tool_choice, dict):
            fn = tool_choice.get("function") or {}
            choice_name = str(tool_choice.get("name") or (fn.get("name") if isinstance(fn, dict) else "") or tool_choice.get("type") or "").lower()
            if any(name.lower() in choice_name for name in image_tool_names):
                return True

        if non_image_tool_count == 0:
            return True

        latest = self._latest_user_text(body).lower()
        if not latest:
            return False
        image_intent_markers = (
            "@image",
            "imagegen",
            "image gen",
            "image_gen",
            "generate image",
            "generate an image",
            "generate a picture",
            "generate a photo",
            "generate an illustration",
            "create image",
            "create an image",
            "create a picture",
            "create a photo",
            "draw image",
            "draw an image",
            "make image",
            "make an image",
            "render image",
        )
        if any(marker in latest for marker in image_intent_markers):
            return True
        code_words = {"code", "component", "react", "tsx", "jsx", "html", "css", "svg", "file"}
        latest_words = {"".join(ch for ch in word if ch.isalnum()) for word in latest.split()}
        if latest_words & code_words:
            return False
        creative_objects = ("icon", "logo", "wallpaper", "poster", "banner", "avatar")
        creative_verbs = ("generate", "create", "draw", "design", "make", "render")
        return any(verb in latest for verb in creative_verbs) and any(obj in latest for obj in creative_objects)

    def _needs_image_followup(self, body: dict[str, Any]) -> bool:
        if not self._has_image_generation_history(body):
            return False
        latest = self._latest_user_text(body).lower()
        if not latest:
            return False
        direct_image_refs = ("image", "picture", "photo", "icon", "logo", "illustration")
        followup_actions = (
            "inspect",
            "look at",
            "view",
            "describe",
            "what do you see",
            "analyze",
            "modify",
            "edit",
            "change",
            "improve",
            "enhance",
            "upscale",
            "variation",
            "use",
            "based on",
            "same",
        )
        if any(ref in latest for ref in direct_image_refs) and any(action in latest for action in followup_actions):
            return True
        pronoun_followups = (
            "inspect it",
            "look at it",
            "view it",
            "describe it",
            "analyze it",
            "modify it",
            "edit it",
            "change it",
            "improve it",
            "enhance it",
            "upscale it",
            "make it brighter",
            "make it darker",
            "make it more",
            "use it",
            "based on it",
        )
        return any(marker in latest for marker in pronoun_followups)

    def _has_image_generation_history(self, body: dict[str, Any]) -> bool:
        inputs = body.get("input") or []
        if not isinstance(inputs, list):
            return False
        return any(isinstance(item, dict) and item.get("type") == "image_generation_call" for item in inputs)

    def _latest_user_text(self, body: dict[str, Any]) -> str:
        inputs = body.get("input") or []
        if isinstance(inputs, str):
            return inputs
        if not isinstance(inputs, list):
            return ""
        for item in reversed(inputs):
            if isinstance(item, str):
                return item
            if not isinstance(item, dict):
                continue
            if item.get("role") == "user":
                text = self._content_to_debug_text(item.get("content"))
                if text:
                    return text
            elif item.get("type") in {"input_text", "text"}:
                text = self._content_to_debug_text(item)
                if text:
                    return text
        return ""

    def _content_to_debug_text(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or part.get("content") or ""))
                else:
                    parts.append(str(part))
            return "\n".join(part for part in parts if part)
        if isinstance(content, dict):
            return str(content.get("text") or content.get("content") or "")
        return str(content)

    def _apply_responses_input_pipeline(
        self,
        body: dict[str, Any],
        request: web.Request,
        *,
        context: str = "turn",
        surface: ContinuationSurface = ContinuationSurface.HTTP,
        route: ContinuationRoute = ContinuationRoute.BYOK,
        upstream_connection_reused: bool = False,
        force_expand: bool = False,
    ) -> dict[str, Any]:
        expand = force_expand or should_expand_continuation(
            surface=surface,
            route=route,
            upstream_connection_reused=upstream_connection_reused,
            body=body,
        )
        return apply_responses_input_pipeline_to_body(
            body,
            cache=self._chatgpt_conversation_cache,
            session_key=self._session_key(request),
            thread_id=self._cache_scope(request).thread_id,
            expand_enabled=expand,
            context=context,
            strip_previous_response_id=expand,
            name_resolver=cursor_bridge_registry.tool_name_for_call,
        )

    def _expand_responses_stripped_input(
        self,
        request: web.Request,
        body: dict[str, Any],
        stripped_input: list[Any],
        *,
        context: str,
    ) -> list[Any]:
        from .responses_input_pipeline import prepare_responses_input_items

        repaired, _warnings = prepare_responses_input_items(
            cache=self._chatgpt_conversation_cache,
            session_key=self._session_key(request),
            thread_id=self._cache_scope(request).thread_id,
            previous_response_id=body.get("previous_response_id"),
            input_items=stripped_input,
            expand_enabled=True,
            context=context,
        )
        return repaired

    def _prepare_chatgpt_passthrough_body_http(
        self,
        body: dict[str, Any],
        *,
        scope: CacheScope,
        context: str = "turn",
        request_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        sanitized = _sanitize_chatgpt_passthrough_body(
            body,
            strip_previous_response_id=False,
            strip_generate=True,
            lite_mode=_has_chatgpt_responses_lite_header(request_headers),
        )
        return apply_responses_input_pipeline_to_body(
            sanitized,
            cache=self._chatgpt_conversation_cache,
            session_key=scope.session_key,
            thread_id=scope.thread_id,
            expand_enabled=True,
            context=context,
            strip_previous_response_id=True,
        )

    def _prepare_chatgpt_passthrough_body_ws(
        self,
        body: dict[str, Any],
        *,
        scope: CacheScope,
        upstream_connection_reused: bool,
        last_upstream_chained_response_id: str | None = None,
        force_expand: bool = False,
        context: str = "turn",
        request_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        expand = force_expand or should_expand_continuation(
            surface=ContinuationSurface.WS,
            route=ContinuationRoute.CHATGPT_CODEX,
            upstream_connection_reused=upstream_connection_reused,
            last_upstream_chained_response_id=last_upstream_chained_response_id,
            body=body,
        )
        if expand:
            reason = "force" if force_expand else (
                "chain_break"
                if body.get("previous_response_id") and last_upstream_chained_response_id != body.get("previous_response_id")
                else ("new_upstream_ws" if not upstream_connection_reused else "policy")
            )
            print(f"[chatgpt-ws] expanding continuation reason={reason}", flush=True)
        elif body.get("previous_response_id"):
            print("[chatgpt-ws] native passthrough (reused upstream connection)", flush=True)
        sanitized = _sanitize_chatgpt_passthrough_body(
            body,
            strip_previous_response_id=False,
            strip_generate=False,
            lite_mode=_has_chatgpt_responses_lite_header(request_headers),
        )
        if not expand and body.get("previous_response_id"):
            # Native WS delta on a reused upstream lane: forward client input
            # verbatim without running id/orphan rewrites.
            return sanitized
        orphan_synthesis = expand or not body.get("previous_response_id")
        return apply_responses_input_pipeline_to_body(
            sanitized,
            cache=self._chatgpt_conversation_cache,
            session_key=scope.session_key,
            thread_id=scope.thread_id,
            expand_enabled=expand,
            context=context,
            strip_previous_response_id=expand,
            orphan_synthesis=orphan_synthesis,
        )

    def _build_turn_cache_items(
        self,
        request: web.Request,
        raw_body: dict[str, Any],
        output_items: list[Any],
    ) -> list[Any]:
        """Full logical turn for cache storage (always expand; used after native WS too)."""
        scope = self._cache_scope(request, body=raw_body)
        prepared = apply_responses_input_pipeline_to_body(
            raw_body,
            cache=self._chatgpt_conversation_cache,
            session_key=scope.session_key,
            thread_id=scope.thread_id,
            expand_enabled=True,
            context="turn",
            strip_previous_response_id=True,
            log_warnings=False,
        )
        input_items = responses_input_items(prepared.get("input"))
        # The compaction_trigger is a consumed request marker, not conversation
        # state. Storing it poisons snapshots: replayed non-final triggers 400
        # every later append ("must be the final input item").
        input_items = [
            item
            for item in input_items
            if not (isinstance(item, dict) and item.get("type") == "compaction_trigger")
        ]
        if not input_items and not output_items:
            return []
        return [*input_items, *copy.deepcopy(output_items)]

    def _cache_collected_turn(
        self,
        request: web.Request,
        raw_body: dict[str, Any],
        collector: ChatgptPassthroughResponseCollector,
    ) -> None:
        """Snapshot one streamed turn under its response id.

        Completed: memory + disk. Any other end (``response.incomplete`` from an
        interrupt, failed after output, aborted stream): memory only. Codex
        chains its next request on an interrupted response's id, so the partial
        snapshot turns that lookup into a HIT instead of a lineage fallback,
        while the persisted chain only ever holds completed turns.
        """
        response_id = collector.response_id
        if not response_id:
            return
        items = self._build_turn_cache_items(request, raw_body, collector.output_items())
        if not collector.completed and items:
            print(
                f"[chatgpt-cache] partial snapshot (memory-only) response_id={response_id} "
                f"items={len(items)} output_items={len(collector.output_items())}",
                flush=True,
            )
        self._store_chatgpt_passthrough_conversation(
            self._cache_scope(request, body=raw_body), response_id, items, terminal=collector.completed
        )

    def _store_chatgpt_passthrough_conversation(
        self,
        scope: CacheScope,
        response_id: str | None,
        items: list[Any],
        *,
        terminal: bool = True,
    ) -> None:
        if not response_id or not items:
            return
        try:
            self._chatgpt_conversation_cache.put(
                scope.session_key,
                response_id,
                items,
                terminal=terminal,
                thread_id=scope.thread_id,
            )
        except Exception as exc:
            print(
                f"[chatgpt-cache] store failed session={scope.session_key} thread={scope.thread_id} "
                f"response_id={response_id} terminal={terminal} err={exc}",
                flush=True,
            )

    async def _store_chatgpt_passthrough_conversation_async(
        self,
        scope: CacheScope,
        response_id: str | None,
        items: list[Any],
        *,
        terminal: bool = True,
    ) -> None:
        self._store_chatgpt_passthrough_conversation(scope, response_id, items, terminal=terminal)

    def _store_responses_turn_conversation(
        self,
        request: web.Request,
        responses_body: dict[str, Any],
        response_id: str | None,
        output_items: list[Any],
    ) -> None:
        if not response_id:
            return
        items = self._build_turn_cache_items(request, responses_body, output_items)
        if not items:
            return
        self._store_chatgpt_passthrough_conversation(
            self._cache_scope(request),
            response_id,
            items,
        )

    async def _relay_chatgpt_sse_stream(
        self,
        *,
        guard: StreamGuard,
        request: web.Request,
        response: web.StreamResponse,
        upstream: Any,
        collector: ChatgptPassthroughResponseCollector,
        emitter: ChatgptRelayEmitter,
        raw_body: dict[str, Any],
        response_model_override: str | None,
        rewrite_from: set[str],
    ) -> None:
        try:
            async for line in guard.iter_sse(request=request):
                if line == "[DONE]":
                    guard.mark_upstream_done()
                    break
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    await _safe_write(response, f"data: {line}\n\n".encode())
                    continue
                collector.record(payload)
                if response_model_override:
                    _rewrite_response_model(
                        payload, response_model_override, from_models=rewrite_from
                    )
                if isinstance(payload, dict):
                    emitter.observe(payload)
                if payload.get("type") == "response.completed":
                    response_obj = payload.get("response")
                    usage = response_obj.get("usage") if isinstance(response_obj, dict) else None
                    observe_upstream_response(
                        "chatgpt-passthrough",
                        upstream,
                        usage=usage if isinstance(usage, dict) else None,
                    )
                await _write_sse(response, payload)
        except ClientError as exc:
            await guard.note_upstream_disconnect(exc)
        finally:
            self._cache_collected_turn(request, raw_body, collector)

    async def _post_chatgpt_with_auth_refresh(
        self,
        session: ClientSession,
        *,
        request: web.Request,
        url: str,
        forwarded: dict[str, Any],
        access_token: str,
        account_id: str,
        accept: str,
        disconnect_fn: Any,
    ) -> Any:
        headers = _chatgpt_passthrough_upstream_headers(
            request,
            access_token=access_token,
            account_id=account_id,
            accept=accept,
        )
        _log_chatgpt_passthrough_trace(request, forwarded, headers, phase="pre-upstream")
        posted = await post_chatgpt_with_retry(
            session,
            url,
            json=forwarded,
            headers=headers,
            disconnect_fn=disconnect_fn,
        )
        if posted.status == 401:
            refreshed = await self._refresh_chatgpt_auth(access_token)
            if refreshed is not None:
                if posted.response is not None:
                    posted.response.release()
                new_token, new_account_id = refreshed
                headers = _chatgpt_passthrough_upstream_headers(
                    request,
                    access_token=new_token,
                    account_id=new_account_id,
                    accept=accept,
                )
                posted = await post_chatgpt_with_retry(
                    session,
                    url,
                    json=forwarded,
                    headers=headers,
                    disconnect_fn=disconnect_fn,
                )
        return posted

    async def _chatgpt_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        response_model_override: str | None = None,
        upstream_model: str | None = None,
        *,
        allow_byok_fallback: bool = True,
        collect_stream: bool = False,
        invalidate_ws_chains: bool = True,
    ) -> web.StreamResponse:
        """Forward a Responses request to chatgpt.com using the user's Codex auth.

        Lets the picker expose OpenAI GPT models (ChatGPT subscription) as
        first-class models alongside configured BYOK entries.
        """
        requested = response_model_override or str(body.get("model") or "")
        if allow_byok_fallback and _input_has_compaction_trigger(body.get("input")):
            allow_byok_fallback = False
        access_token, account_id, auth_err = _load_chatgpt_auth_tokens()
        if not access_token:
            detail = auth_err or "~/.codex/auth.json not found"
            if allow_byok_fallback:
                fallback = await self._maybe_passthrough_byok_fallback(
                    request,
                    body,
                    requested=requested,
                    response_slug=requested,
                    status=401,
                    detail=detail,
                )
                if fallback is not None:
                    return fallback
            raise web.HTTPUnauthorized(text=detail)
        scope = self._cache_scope(request, body=body)
        if invalidate_ws_chains:
            await self._invalidate_chatgpt_ws_native_chains(
                thread_id=scope.thread_id,
                session_key=scope.session_key,
            )
        raw_body = body
        forwarded = self._prepare_chatgpt_passthrough_body_http(
            body,
            scope=scope,
            request_headers=request.headers,
        )
        if collect_stream:
            forwarded["stream"] = True
        forwarded["model"] = upstream_model or CHATGPT_MODEL_SLUG
        rewrite_from = _chatgpt_response_model_aliases(
            str(forwarded["model"]) if forwarded.get("model") else None
        )
        accept = "text/event-stream" if forwarded.get("stream") else "application/json"
        url = "https://chatgpt.com/backend-api/codex/responses"
        log_upstream_request("chatgpt-passthrough", url, forwarded)

        def disconnect_fn() -> bool:
            return _request_disconnected(request)

        if (
            forwarded.get("stream")
            and not collect_stream
            and not _input_has_compaction_trigger(raw_body.get("input"))
        ):
            response = _sse_response()
            await response.prepare(request)
            collector = ChatgptPassthroughResponseCollector(forwarded)
            emitter = ChatgptRelayEmitter(model=requested or "chatgpt")
            async with ClientSession(timeout=self.timeout) as session:
                async with StreamGuard(
                    response,
                    emitter,
                    label="chatgpt-passthrough",
                ) as guard:
                    posted = await self._post_chatgpt_with_auth_refresh(
                        session,
                        request=request,
                        url=url,
                        forwarded=forwarded,
                        access_token=access_token,
                        account_id=account_id,
                        accept=accept,
                        disconnect_fn=disconnect_fn,
                    )
                    upstream = posted.response
                    if posted.status >= 400:
                        observe_upstream_response("chatgpt-passthrough", upstream)
                        text = posted.error_text or ""
                        log_upstream_response(
                            "chatgpt-passthrough",
                            url,
                            posted.status,
                            text,
                            request_body=forwarded,
                            stream=True,
                        )
                        if upstream is not None:
                            upstream.release()
                        code, message = parse_upstream_error(text, posted.status)
                        await emitter.fail(response, message, code=code)
                        return response
                    observe_upstream_response("chatgpt-passthrough", upstream)
                    log_upstream_response(
                        "chatgpt-passthrough",
                        url,
                        upstream.status,
                        request_body=forwarded,
                        stream=True,
                    )
                    guard.attach_upstream(upstream)
                    await self._relay_chatgpt_sse_stream(
                        guard=guard,
                        request=request,
                        response=response,
                        upstream=upstream,
                        collector=collector,
                        emitter=emitter,
                        raw_body=raw_body,
                        response_model_override=response_model_override,
                        rewrite_from=rewrite_from,
                    )
            return response
        async with ClientSession(timeout=self.timeout) as session:
            posted = await self._post_chatgpt_with_auth_refresh(
                session,
                request=request,
                url=url,
                forwarded=forwarded,
                access_token=access_token,
                account_id=account_id,
                accept=accept,
                disconnect_fn=disconnect_fn,
            )
            upstream = posted.response
            if posted.status >= 400:
                upstream_forward_headers = observe_upstream_response("chatgpt-passthrough", upstream)
                text = posted.error_text or ""
                status = posted.status
                content_type = posted.content_type or "text/plain"
                if upstream is not None:
                    upstream.release()
                log_upstream_response(
                    "chatgpt-passthrough",
                    url,
                    status,
                    text,
                    request_body=forwarded,
                    stream=bool(forwarded.get("stream")),
                )
                if allow_byok_fallback:
                    fallback = await self._maybe_passthrough_byok_fallback(
                        request,
                        body,
                        requested=requested,
                        response_slug=requested,
                        status=status,
                        detail=text,
                    )
                    if fallback is not None:
                        return fallback
                return _upstream_text_response(
                    status,
                    text,
                    content_type=content_type,
                    upstream_headers=upstream_forward_headers,
                )
            if not forwarded.get("stream"):
                payload = await upstream.json(content_type=None)
                if isinstance(payload, dict):
                    response_id = payload.get("id")
                    output = payload.get("output")
                    if isinstance(response_id, str) and isinstance(output, list):
                        cache_items = self._build_turn_cache_items(request, raw_body, output)
                        if cache_items:
                            await self._store_chatgpt_passthrough_conversation_async(
                                scope,
                                response_id,
                                cache_items,
                                terminal=True,
                            )
                usage = payload.get("usage") if isinstance(payload, dict) else None
                upstream_forward_headers = observe_upstream_response(
                    "chatgpt-passthrough",
                    upstream,
                    usage=usage if isinstance(usage, dict) else None,
                )
                _log_upstream_status(
                    "chatgpt-passthrough",
                    url,
                    200,
                    message=f"response_id={payload.get('id') if isinstance(payload, dict) else None!r}",
                )
                log_upstream_response(
                    "chatgpt-passthrough",
                    url,
                    200,
                    json.dumps(payload, default=str)[:12_000] if isinstance(payload, dict) else "",
                    request_body=forwarded,
                    stream=False,
                )
                _rewrite_response_model(
                    payload, response_model_override, from_models=rewrite_from
                )
                response = web.json_response(payload)
                apply_upstream_headers_to_response(response, upstream_headers_from_response(upstream))
                upstream.release()
                return response
            observe_upstream_response("chatgpt-passthrough", upstream)
            log_upstream_response(
                "chatgpt-passthrough",
                url,
                upstream.status,
                request_body=forwarded,
                stream=True,
            )
            if collect_stream:
                completed: dict[str, Any] | None = None
                failed_message = ""
                collector = ChatgptPassthroughResponseCollector(forwarded)
                try:
                    async for line in _sse_lines(upstream, request):
                        if line == "[DONE]":
                            break
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        collector.record(payload)
                        if payload.get("type") == "response.failed":
                            response_obj = payload.get("response")
                            if isinstance(response_obj, dict):
                                err = response_obj.get("error")
                                if isinstance(err, dict):
                                    failed_message = str(err.get("message") or failed_message)
                            break
                        if payload.get("type") == "response.completed":
                            response_obj = payload.get("response")
                            if isinstance(response_obj, dict):
                                completed = response_obj
                            break
                finally:
                    await _close_upstream(upstream)
                if completed is None:
                    detail = failed_message or "ChatGPT passthrough stream ended without response.completed"
                    return _upstream_text_response(
                        502,
                        detail,
                        content_type="text/plain",
                    )
                collected_output = collector.output_items()
                if collected_output and not compaction_summary_from_output(completed.get("output")):
                    completed["output"] = collected_output
                usage = completed.get("usage") if isinstance(completed.get("usage"), dict) else None
                upstream_forward_headers = upstream_headers_from_response(upstream)
                log_upstream_response(
                    "chatgpt-passthrough",
                    url,
                    200,
                    json.dumps(completed, default=str)[:12_000],
                    request_body=forwarded,
                    stream=True,
                )
                _rewrite_response_model(
                    completed, response_model_override, from_models=rewrite_from
                )
                response = web.json_response(completed)
                apply_upstream_headers_to_response(response, upstream_forward_headers)
                return response
            response = prepare_downstream_sse_response(upstream)
            await response.prepare(request)
            collector = ChatgptPassthroughResponseCollector(forwarded)
            emitter = ChatgptRelayEmitter(model=requested or "chatgpt")
            async with StreamGuard(
                response,
                emitter,
                label="chatgpt-passthrough",
                upstream=upstream,
            ) as guard:
                await self._relay_chatgpt_sse_stream(
                    guard=guard,
                    request=request,
                    response=response,
                    upstream=upstream,
                    collector=collector,
                    emitter=emitter,
                    raw_body=raw_body,
                    response_model_override=response_model_override,
                    rewrite_from=rewrite_from,
                )
            return response

    async def _chatgpt_compact_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        upstream_model: str | None = None,
    ) -> web.StreamResponse:
        requested = str(body.get("model") or "")
        access_token, _, auth_err = _load_chatgpt_auth_tokens()
        if not access_token:
            detail = auth_err or "~/.codex/auth.json not found"
            fallback = await self._maybe_passthrough_byok_fallback(
                request,
                body,
                requested=requested,
                response_slug=requested,
                status=401,
                detail=detail,
                compact=True,
            )
            if fallback is not None:
                return fallback
            raise web.HTTPUnauthorized(text=detail)
        forwarded = _sanitize_chatgpt_compact_passthrough_body(
            body,
            lite_mode=_has_chatgpt_responses_lite_header(request.headers),
        )
        original_model = str(forwarded.get("model") or "")
        return await self._post_chatgpt_native_compact(
            request,
            forwarded,
            upstream_model=upstream_model or CHATGPT_MODEL_SLUG,
            requested_slug=original_model or requested,
        )

    async def _cursor_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        response_model_override: str | None = None,
        upstream_model: str | None = None,
        force_non_stream: bool = False,
    ) -> web.StreamResponse:
        """Route Composer through cursor-agent using Cursor subscription login."""
        if not cursor_passthrough_available():
            raise web.HTTPUnauthorized(
                text="Cursor subscription auth unavailable. Run `cursor-agent login`, then retry."
            )
        slug = response_model_override or CURSOR_MODEL_SLUG
        upstream = upstream_model or cursor_upstream_model(slug)
        raw_body = body
        session_key = self._session_key(request)
        scope = self._cache_scope(request)
        # Prefer continuing the agent that emitted these tool calls over spawning a new
        # one. Must run before ingest: completing the jobs unblocks the agent, which may
        # invoke again immediately, and it needs this turn's stream already attached.
        adopt_session: CursorBridgeSession | None = None
        adopt_reason = "bridge disabled for this turn"
        if cursor_bridge_enabled() and bool(raw_body.get("stream")) and not force_non_stream:
            adopt_session, adopt_reason = cursor_bridge_registry.resolve_adoption(
                raw_body.get("input"),
                session_key=session_key,
            )
        if adopt_session is not None:
            adopted = await self._cursor_adopt_inflight_turn(
                request, raw_body, slug, adopt_session
            )
            if adopted is not None:
                return adopted
            adopt_reason = "in-flight agent had nothing left to say"
        else:
            # Steer / interrupt follow-ups carry tool outputs plus new instructions. The
            # previous agent is still blocked on wait — cancel it; this turn respawns
            # from cached history (Codex's model for mid-turn steering).
            cancelled = cursor_bridge_registry.cancel_sessions_for_call_ids(
                raw_body.get("input")
            )
            if cancelled:
                print(
                    f"[cursor-bridge] cancel-orphans count={cancelled} ({adopt_reason})",
                    flush=True,
                )
        cancelled_live = cursor_bridge_registry.cancel_live_agents_for_session(session_key)
        if cancelled_live:
            print(
                f"[cursor-bridge] cancel-live count={cancelled_live} "
                f"session={session_key!r} (new turn is not adopting the in-flight agent)",
                flush=True,
            )
        # Snapshot waiter/early-close state BEFORE ingest: completing jobs wakes waiters
        # and can clear has_active_waiters() before we decide the delivery path.
        delivery_path = cursor_bridge_registry.has_active_waiters() or bool(
            cursor_bridge_registry.early_closed_sessions()
        )
        # Resolve async bridge jobs from prior turn before rewriting input.
        ingested = cursor_bridge_registry.ingest_function_call_outputs(raw_body.get("input"))
        if ingested:
            print(f"[cursor-bridge] ingested {ingested} tool output(s) into jobs", flush=True)
        # If wait/poll is blocked on those jobs, wake them and prefer any leftover
        # assistant text from the in-flight Cursor turn. Never emit a stub message —
        # an empty synthetic completion ends the Desktop turn and causes goal loops.
        if ingested > 0 and delivery_path:
            new_user_intent = cursor_bridge_registry.introduces_user_intent(raw_body.get("input"))
            # Peek decision without leftover first; only block on passthrough when needed.
            provisional = decide_tool_output_followup(
                ingested=ingested,
                delivery_path=True,
                new_user_intent=new_user_intent,
                leftover="",
            )
            if provisional in {"reuse_leftover", "continue_cursor"}:
                leftover = await cursor_bridge_registry.wait_for_delivery_passthroughs(timeout_s=180.0)
                decision = decide_tool_output_followup(
                    ingested=ingested,
                    delivery_path=True,
                    new_user_intent=new_user_intent,
                    leftover=leftover,
                )
                if decision == "reuse_leftover":
                    print(
                        f"[cursor-bridge] delivery-reuse ingested={ingested} "
                        f"leftover_chars={len(leftover)}",
                        flush=True,
                    )
                    return await self._cursor_bridge_delivery_response(
                        request,
                        raw_body,
                        slug,
                        message=leftover,
                    )
                print(
                    f"[cursor-bridge] delivery-wake ingested={ingested}; "
                    "no leftover text — continuing with Cursor passthrough",
                    flush=True,
                )

        body = self._apply_responses_input_pipeline(
            body,
            request,
            context="turn",
            surface=ContinuationSurface.HTTP,
            route=ContinuationRoute.CURSOR,
        )
        prompt = build_cursor_prompt(body)
        cursor_workspace_path = resolve_cursor_workspace(
            body,
            request_headers=dict(request.headers),
            prompt=prompt,
        )
        stream = bool(body.get("stream")) and not force_non_stream
        tool_types = responses_tool_type_map(body.get("tools"))
        tool_resolve = responses_tool_resolve_map(body.get("tools"))
        bridge_session: CursorBridgeSession | None = None

        if cursor_bridge_enabled() and body.get("tools"):
            tool_specs = bridge_tool_specs(body)
            allowed = frozenset(spec.chat_name for spec in tool_specs)
            if allowed:
                port = shim_port_from_request_host(request.headers.get("Host", ""))
                bridge_session = CursorBridgeSession.create(
                    allowed_tools=allowed,
                    tool_types=tool_types,
                    tool_resolve=tool_resolve,
                    tool_specs=tool_specs,
                )
                await cursor_bridge_registry.register(
                    bridge_session,
                    session_key=session_key,
                    input_items=raw_body.get("input"),
                )
                prompt += "\n\n" + build_bridge_suffix(
                    bridge_session,
                    port,
                    workspace=cursor_workspace_path,
                )

        try:
            if not stream:
                collector = CursorResponseCollector(
                    tool_types=tool_types,
                    tool_resolve=tool_resolve,
                )
                if bridge_session is not None:
                    bridge_session.attach_collector(collector)
                    bridge_session.mark_passthrough_started()
                usage: dict[str, Any] | None = None
                fallback_text = ""
                async for event in iter_cursor_agent_events(
                    prompt,
                    upstream,
                    workspace=cursor_workspace_path,
                ):
                    if event["type"] == "completed":
                        fallback_text = str(event.get("text") or fallback_text)
                    elif event["type"] == "usage":
                        usage = event.get("usage") if isinstance(event.get("usage"), dict) else None
                    elif event["type"] == "error":
                        raise web.HTTPBadGateway(text=str(event.get("message") or "cursor-agent failed"))
                    else:
                        collector.consume(event)
                output = collector.build_output(fallback_text=fallback_text)
                payload: dict[str, Any] = {
                    "id": f"resp_{int(time.time() * 1000)}",
                    "object": "response",
                    "model": slug,
                    "status": "completed",
                    "output": output,
                }
                normalized_usage = normalize_responses_usage(usage)
                if normalized_usage:
                    payload["usage"] = normalized_usage
                cache_items = self._build_turn_cache_items(request, raw_body, output)
                if cache_items:
                    await self._store_chatgpt_passthrough_conversation_async(
                        scope,
                        str(payload["id"]),
                        cache_items,
                    )
                return web.json_response(payload)

            response = _sse_response()
            await response.prepare(request)
            state = ResponsesStreamState(slug, tool_types=tool_types, tool_resolve=tool_resolve)
            if bridge_session is not None:

                async def _stream_emit(
                    *,
                    name: str,
                    arguments: dict[str, Any],
                    call_id: str,
                    namespace: str | None = None,
                    chat_name: str | None = None,
                ) -> None:
                    if state.terminal_emitted or state.failed:
                        raise BridgeError(
                            "bridge turn already completed; cannot emit more Codex tool calls on this session"
                        )
                    await state.emit_synthetic_function_call(
                        response,
                        name=name,
                        arguments=arguments,
                        call_id=call_id,
                        namespace=namespace,
                        chat_name=chat_name,
                    )

                async def _turn_complete() -> None:
                    if state.terminal_emitted or state.failed:
                        return
                    print(
                        f"[cursor-bridge] early-complete bridge={bridge_session.bridge_id} "
                        "so Codex can run pending tool calls",
                        flush=True,
                    )
                    await state.finish(response, upstream_saw_done=True)
                    bridge_session.mark_handoff_disconnect_expected()
                    bridge_session.mark_turn_closed()

                bridge_session.attach_stream(_stream_emit)
                bridge_session.attach_turn_complete(_turn_complete)
                bridge_session.mark_passthrough_started()
            turn_cached = False

            async def _persist_turn_cache() -> None:
                """Store this turn even if Codex hung up.

                Early-complete ends the stream mid-turn, so Codex often closes the
                connection while cursor-agent is still running. Losing the store makes
                the next `previous_response_id` miss the cache, which strips the model's
                history and restarts it from scratch every turn.
                """
                nonlocal turn_cached
                if turn_cached:
                    return
                items = self._build_turn_cache_items(request, raw_body, state.output_items())
                if not items:
                    return
                turn_cached = True
                await self._store_chatgpt_passthrough_conversation_async(
                    scope,
                    state.response_id,
                    items,
                )

            if bridge_session is not None:
                # The session owns the agent from here: this turn ends early so Codex can
                # run the tool calls, but the agent keeps going and the next turn adopts it.
                bridge_session.start_agent(
                    iter_cursor_agent_events(prompt, upstream, workspace=cursor_workspace_path)
                )
                agent_events = _bridge_agent_events(bridge_session)
            else:
                agent_events = iter_cursor_agent_events(
                    prompt, upstream, workspace=cursor_workspace_path
                )
            try:
                async with StreamGuard(
                    response,
                    ResponsesEmitter(state),
                    label=f"cursor:{slug}",
                    finish_reason=lambda: state.upstream_finish_reason,
                ) as guard:
                    try:
                        await state.start(response)
                        async for event in agent_events:
                            if state.terminal_emitted or state.failed:
                                if bridge_session is not None:
                                    break
                                continue
                            if event.get("type") == BRIDGE_TURN_CLOSED_EVENT:
                                continue
                            if event.get("type") == BRIDGE_CALL_EVENT and bridge_session is not None:
                                await bridge_session.deliver_queued_call(event)
                                continue
                            if event["type"] == "usage":
                                normalized_usage = normalize_responses_usage(event.get("usage"))
                                if normalized_usage:
                                    state.usage = normalized_usage
                            elif event["type"] == "error":
                                message = str(event.get("message") or "cursor-agent failed")
                                await state.fail(response, message, code="upstream_error")
                                break
                            else:
                                await _apply_cursor_stream_event(state, response, event)
                        guard.mark_upstream_done()
                        await _persist_turn_cache()
                    except ClientDisconnected:
                        if bridge_session is not None:
                            bridge_session.cancel_agent_on_disconnect(
                                "Codex disconnected (user cancel / steer / interrupt)"
                            )
                        raise
            finally:
                await _persist_turn_cache()
            return response
        finally:
            if bridge_session is not None:
                bridge_session.mark_passthrough_finished()
                # Keep session alive while jobs are pending so wait/poll can resolve.
                cursor_bridge_registry.release_if_idle(bridge_session.bridge_id)

    async def _cursor_adopt_inflight_turn(
        self,
        request: web.Request,
        raw_body: dict[str, Any],
        slug: str,
        session: CursorBridgeSession,
    ) -> web.StreamResponse | None:
        """Continue the agent that emitted these tool calls instead of spawning a new one.

        Returns ``None`` when the agent had nothing left to say, so the caller can fall
        back to a normal turn; completing an empty stream would end the Desktop goal.
        """
        response = _sse_response()
        state = ResponsesStreamState(
            slug,
            tool_types=session.tool_types,
            tool_resolve=session.tool_resolve,
        )
        prepared = False

        async def _ensure_prepared() -> None:
            nonlocal prepared
            if prepared:
                return
            prepared = True
            await response.prepare(request)
            await state.start(response)

        async def _stream_emit(
            *,
            name: str,
            arguments: dict[str, Any],
            call_id: str,
            namespace: str | None = None,
            chat_name: str | None = None,
        ) -> None:
            if state.terminal_emitted or state.failed:
                raise BridgeError(
                    "bridge turn already completed; cannot emit more Codex tool calls on this session"
                )
            await _ensure_prepared()
            await state.emit_synthetic_function_call(
                response,
                name=name,
                arguments=arguments,
                call_id=call_id,
                namespace=namespace,
                chat_name=chat_name,
            )

        async def _turn_complete() -> None:
            if state.terminal_emitted or state.failed:
                return
            await _ensure_prepared()
            print(
                f"[cursor-bridge] early-complete bridge={session.bridge_id} (adopted) "
                "so Codex can run pending tool calls",
                flush=True,
            )
            await state.finish(response, upstream_saw_done=True)
            session.mark_handoff_disconnect_expected()
            session.mark_turn_closed()

        session.attach_stream(_stream_emit)
        session.attach_turn_complete(_turn_complete)
        session.reopen_turn()
        session.mark_passthrough_started()

        ingested = cursor_bridge_registry.ingest_function_call_outputs(raw_body.get("input"))
        print(
            f"[cursor-bridge] adopt bridge={session.bridge_id} ingested={ingested} "
            "— continuing the in-flight cursor-agent",
            flush=True,
        )

        agent_done = False
        try:
            async with StreamGuard(
                response,
                ResponsesEmitter(state),
                label=f"cursor-adopt:{slug}",
                finish_reason=lambda: state.upstream_finish_reason,
            ) as guard:
                try:
                    async for event in _bridge_agent_events(session):
                        if state.terminal_emitted or state.failed:
                            break
                        event_type = event.get("type")
                        if event_type == BRIDGE_TURN_CLOSED_EVENT:
                            continue
                        if event_type == BRIDGE_CALL_EVENT:
                            await _ensure_prepared()
                            await session.deliver_queued_call(event)
                            continue
                        if event_type == "usage":
                            normalized_usage = normalize_responses_usage(event.get("usage"))
                            if normalized_usage:
                                state.usage = normalized_usage
                        elif event_type == "error":
                            await _ensure_prepared()
                            await state.fail(
                                response,
                                str(event.get("message") or "cursor-agent failed"),
                                code="upstream_error",
                            )
                            break
                        else:
                            await _ensure_prepared()
                            await _apply_cursor_stream_event(state, response, event)
                    else:
                        agent_done = not session.agent_alive()
                    guard.mark_upstream_done()
                except ClientDisconnected:
                    session.cancel_agent_on_disconnect(
                        "Codex disconnected mid-adopt (user cancel / steer / interrupt)"
                    )
                    if not prepared:
                        guard.abandon()
                    raise
                except Exception as exc:
                    detail = str(exc).strip() or repr(exc)
                    print(f"[err] cursor adopt {slug}: {type(exc).__name__}: {detail}", flush=True)
                    if not prepared:
                        guard.abandon()
                        session.detach_passthrough()
                        return None
                    raise
                if not prepared:
                    guard.abandon()
                    session.detach_passthrough()
                    return None
                cache_items = self._build_turn_cache_items(request, raw_body, state.output_items())
                if cache_items:
                    await self._store_chatgpt_passthrough_conversation_async(
                        self._cache_scope(request),
                        state.response_id,
                        cache_items,
                    )
        finally:
            session.mark_passthrough_finished()

        if agent_done:
            cursor_bridge_registry.release_if_idle(session.bridge_id)
        return response

    async def _cursor_bridge_delivery_response(
        self,
        request: web.Request,
        raw_body: dict[str, Any],
        slug: str,
        *,
        message: str,
    ) -> web.StreamResponse:
        """Return leftover assistant text from an in-flight Cursor turn (no stub)."""
        text = str(message or "").strip()
        if not text:
            raise web.HTTPInternalServerError(text="bridge delivery response requires non-empty message")
        if BRIDGE_DELIVERY_STUB_MARKER in text:
            raise web.HTTPInternalServerError(
                text="bridge delivery response must not use the synthetic delivery stub"
            )
        stream = bool(raw_body.get("stream"))
        response_id = f"resp_{int(time.time() * 1000)}"

        async def _persist(rid: str, output_items: list[Any]) -> None:
            # Without this the next previous_response_id misses the cache and the
            # model loses its history.
            if request is None:
                return
            items = self._build_turn_cache_items(request, raw_body, output_items)
            if items:
                await self._store_chatgpt_passthrough_conversation_async(
                    self._cache_scope(request),
                    rid,
                    items,
                )

        if not stream:
            output = [
                {
                    "type": "message",
                    "id": f"msg_{int(time.time() * 1000)}",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ]
            payload = {
                "id": response_id,
                "object": "response",
                "model": slug,
                "status": "completed",
                "output": output,
            }
            await _persist(response_id, output)
            return web.json_response(payload)

        response = _sse_response()
        await response.prepare(request)
        state = ResponsesStreamState(slug)
        await state.start(response)
        await state._text_delta(response, text)
        await state.finish(response, upstream_saw_done=True)
        await _persist(state.response_id, state.output_items())
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    def _bridge_unknown_session_response(self, bridge_id: str, action: str) -> web.Response:
        payload = bridge_unknown_session_payload(bridge_id, action)
        print(
            f"[cursor-bridge] unknown-bridge action={action} bridge={bridge_id or '-'}",
            flush=True,
        )
        return web.json_response(payload, status=404)

    async def cursor_bridge_invoke(self, request: web.Request) -> web.Response:
        if not is_loopback_peer(request.remote):
            raise web.HTTPForbidden(text="Forbidden: bridge invoke requires loopback peer")
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise web.HTTPBadRequest(text="Invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="JSON body must be an object")

        bridge_id = str(payload.get("bridge") or "").strip()
        tool = str(payload.get("tool") or "").strip()
        arguments = payload.get("arguments")
        namespace_raw = payload.get("namespace")
        namespace = str(namespace_raw).strip() if namespace_raw is not None else None
        if namespace == "":
            namespace = None

        if not bridge_id:
            raise web.HTTPBadRequest(text="bridge is required")
        if not tool:
            raise web.HTTPBadRequest(text="tool is required")
        if not isinstance(arguments, dict):
            raise web.HTTPBadRequest(text="arguments must be a JSON object")

        session = cursor_bridge_registry.get(bridge_id)
        if session is None:
            return self._bridge_unknown_session_response(bridge_id, "invoke")

        try:
            result = await session.invoke(
                tool=tool,
                arguments=arguments,
                namespace=namespace,
            )
        except BridgeToolNotAllowedError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except BridgeError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

        print(
            f"[cursor-bridge] invoke bridge={bridge_id} tool={tool} namespace={namespace or '-'} "
            f"job_id={result.get('job_id')} call_id={result.get('codex_call_id')}",
            flush=True,
        )
        return web.json_response(result)

    async def cursor_bridge_wait(self, request: web.Request) -> web.Response:
        if not is_loopback_peer(request.remote):
            raise web.HTTPForbidden(text="Forbidden: bridge wait requires loopback peer")
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise web.HTTPBadRequest(text="Invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="JSON body must be an object")

        bridge_id = str(payload.get("bridge") or "").strip()
        job_id = str(payload.get("job_id") or "").strip()
        if not bridge_id:
            raise web.HTTPBadRequest(text="bridge is required")
        if not job_id:
            raise web.HTTPBadRequest(text="job_id is required")

        timeout_ms_raw = payload.get("timeout_ms")
        timeout_s: float | None
        if timeout_ms_raw is None:
            timeout_s = None
        else:
            try:
                timeout_s = max(0.0, float(timeout_ms_raw) / 1000.0)
            except (TypeError, ValueError) as exc:
                raise web.HTTPBadRequest(text="timeout_ms must be a number") from exc

        session = cursor_bridge_registry.get(bridge_id)
        if session is None:
            return self._bridge_unknown_session_response(bridge_id, "wait")

        result = await session.wait_job(job_id, timeout_s=timeout_s)
        status = 200 if result.get("ok") else (404 if result.get("error") == "unknown_job" else 200)
        print(
            f"[cursor-bridge] wait bridge={bridge_id} job_id={job_id} ok={result.get('ok')} "
            f"error={result.get('error') or '-'}",
            flush=True,
        )
        return web.json_response(result, status=status)

    async def cursor_bridge_poll(self, request: web.Request) -> web.Response:
        if not is_loopback_peer(request.remote):
            raise web.HTTPForbidden(text="Forbidden: bridge poll requires loopback peer")
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise web.HTTPBadRequest(text="Invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="JSON body must be an object")

        bridge_id = str(payload.get("bridge") or "").strip()
        if not bridge_id:
            raise web.HTTPBadRequest(text="bridge is required")

        timeout_ms_raw = payload.get("timeout_ms", 0)
        try:
            timeout_s = max(0.0, float(timeout_ms_raw) / 1000.0)
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text="timeout_ms must be a number") from exc

        session = cursor_bridge_registry.get(bridge_id)
        if session is None:
            return self._bridge_unknown_session_response(bridge_id, "poll")

        result = await session.poll_jobs(timeout_s=timeout_s)
        print(
            f"[cursor-bridge] poll bridge={bridge_id} jobs={len(result.get('jobs') or [])} "
            f"pending={result.get('pending')}",
            flush=True,
        )
        return web.json_response(result)

    # ------------------------------------------------------------------
    # Auto Router
    # ------------------------------------------------------------------
    async def _active_router(self):
        """Return the RouterConfig only when enabled and at least one candidate
        backend is usable, so discovery never advertises a dead Auto entry."""
        config = self.settings.load_router()
        if config is None:
            return None
        models = await self._load_models()
        if router_module.router_is_active(config, available_model_slugs(models)):
            return config
        return None

    async def _maybe_apply_auto_router(self, body: dict[str, Any]) -> dict[str, Any]:
        """If the request targets the Auto Router slug, classify the task and
        rewrite ``model`` to the concrete backend that should handle it. Any
        failure leaves the body untouched so the request still routes normally."""
        config = self.settings.load_router()
        if not config or not config.effective_enabled:
            return body
        if str(body.get("model") or "") != config.slug:
            return body
        resolved = await self._resolve_auto_model(config, body)
        if resolved and resolved != config.slug:
            if router_module.router_log_enabled():
                print(f"[router] {config.slug} -> {resolved}", flush=True)
            new_body = dict(body)
            new_body["model"] = resolved
            return new_body
        return body

    async def _resolve_auto_model(self, config, body: dict[str, Any]) -> str | None:
        models = await self._load_models()
        candidates = router_module.filter_available(config, available_model_slugs(models))
        if not candidates:
            return None
        classify = None
        if config.classifier:
            classifier_model = self.settings.by_slug_or_model(config.classifier)
            if (
                classifier_model is not None
                and byok_model_has_credentials(classifier_model)
                and (classifier_model.is_openai_chat or classifier_model.is_anthropic)
            ):
                classify = self._make_classifier(classifier_model, config)
        log = (lambda message: print(message, flush=True)) if router_module.router_log_enabled() else None
        resolved, _info = await router_module.resolve_auto(config, candidates, body, classify, log=log)
        return resolved or router_module.fallback_slug(
            config, candidates, has_image_task=router_module.has_images(body)
        )

    def _make_classifier(self, model: ShimModel, config):
        timeout = ClientTimeout(total=config.timeout + 5, sock_connect=config.timeout, sock_read=config.timeout)

        async def classify(system_prompt: str, user_content: str) -> str:
            policy = retry_policy_from_env()
            async with ClientSession(timeout=timeout) as session:
                if model.is_anthropic:
                    url = _join_url(_route_base(model), "/messages")
                    payload = {
                        "model": model.model,
                        "max_tokens": config.max_tokens,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_content}],
                    }
                    posted = await retry_aiohttp_post(
                        session,
                        url,
                        json=payload,
                        headers=_anthropic_headers({}, model),
                        policy=policy,
                        label=f"auto-router-anthropic:{model.slug}",
                    )
                    if posted.status >= 400:
                        raise web.HTTPBadGateway(text=posted.error_text or f"classifier HTTP {posted.status}")
                    data = await posted.response.json(content_type=None)
                    posted.response.release()
                    return _anthropic_text(data)
                url = _join_url(_route_base(model), "/chat/completions")
                payload = {
                    "model": model.model,
                    "stream": False,
                    "temperature": 0,
                    "max_tokens": config.max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
                posted = await retry_aiohttp_post(
                    session,
                    url,
                    json=payload,
                    headers=_openai_headers({}, model),
                    policy=policy,
                    label=f"auto-router-openai:{model.slug}",
                )
                if posted.status >= 400:
                    raise web.HTTPBadGateway(text=posted.error_text or f"classifier HTTP {posted.status}")
                data = await posted.response.json(content_type=None)
                posted.response.release()
                message = (data.get("choices") or [{}])[0].get("message") or {}
                return str(message.get("content") or "")

        return classify

    async def _route(self, body: dict[str, Any]) -> ShimModel:
        requested = str(body.get("model") or "")
        models = await self._load_models()
        by_slug = {model.slug: model for model in models}
        route = by_slug.get(requested)
        if route is None:
            matches = [model for model in models if model.model == requested]
            if len(matches) == 1:
                route = matches[0]
        if route is None:
            raise web.HTTPNotFound(text=f"Unknown model slug/model: {requested}")
        if not byok_model_has_credentials(route):
            raise web.HTTPUnauthorized(text=_missing_api_key_message(route))
        return route

    def _passthrough_fallback_slug(self, requested: str) -> str | None:
        mapping = self.settings.passthrough_error_fallback()
        if requested in mapping:
            return mapping[requested]
        if is_chatgpt_passthrough_slug(requested):
            upstream = chatgpt_upstream_model(requested)
            if upstream in mapping:
                return mapping[upstream]
        return None

    async def _dispatch_byok_responses(
        self,
        request: web.Request,
        body: dict[str, Any],
        *,
        response_slug: str | None = None,
    ) -> web.StreamResponse:
        route = await self._route(body)
        client_slug = response_slug or route.slug
        tool_types = responses_tool_type_map(body.get("tools"))
        tool_resolve = responses_tool_resolve_map(body.get("tools"))
        body = prepare_codex_byok_responses_body(body, request.headers)
        body = self._apply_responses_input_pipeline(body, request, context="turn")
        if route.is_openai_responses:
            return await self._post_openai_responses(request, route, body)
        if route.is_openai_chat:
            forwarded = responses_to_chat(body, route.model, reasoning_efforts=chat_reasoning_efforts(route))
            return await self._post_openai_chat(
                request,
                route,
                forwarded,
                as_responses=True,
                response_slug=client_slug,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
                responses_body=body,
            )
        if route.is_anthropic:
            forwarded = responses_to_anthropic(body, route.model, route.max_output_tokens)
            return await self._post_anthropic(
                request,
                route,
                forwarded,
                as_responses=True,
                response_slug=client_slug,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
                responses_body=body,
            )
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    async def _dispatch_byok_compact_responses(
        self,
        request: web.Request,
        body: dict[str, Any],
        *,
        response_slug: str | None = None,
    ) -> web.StreamResponse:
        route = await self._route(body)
        client_slug = response_slug or route.slug
        tool_types = responses_tool_type_map(body.get("tools"))
        tool_resolve = responses_tool_resolve_map(body.get("tools"))
        compact_body = _compact_request_body(body, route.model)
        compact_body = prepare_codex_byok_responses_body(compact_body, request.headers)
        compact_body = self._apply_responses_input_pipeline(
            compact_body,
            request,
            context="compaction",
        )
        if route.is_openai_responses:
            compact_body["stream"] = False
            return await self._post_openai_responses(request, route, compact_body)
        if route.is_openai_chat:
            forwarded = responses_to_chat(compact_body, route.model, reasoning_efforts=chat_reasoning_efforts(route))
            forwarded["stream"] = False
            response = await self._post_openai_chat(
                request,
                route,
                forwarded,
                as_responses=True,
                response_slug=client_slug,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
            )
            return await _as_compact_response(response, client_slug)
        if route.is_anthropic:
            forwarded = responses_to_anthropic(compact_body, route.model, route.max_output_tokens)
            forwarded["stream"] = False
            response = await self._post_anthropic(
                request,
                route,
                forwarded,
                as_responses=True,
                response_slug=client_slug,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
            )
            return await _as_compact_response(response, client_slug)
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    async def _maybe_passthrough_byok_fallback(
        self,
        request: web.Request,
        body: dict[str, Any],
        *,
        requested: str,
        response_slug: str,
        status: int,
        detail: str,
        compact: bool = False,
    ) -> web.StreamResponse | None:
        fallback_slug = self._passthrough_fallback_slug(requested)
        if not fallback_slug:
            return None
        print(
            f"[fallback] {requested} chatgpt passthrough {status} -> {fallback_slug}: {detail[:200]}",
            flush=True,
        )
        fallback_body = dict(body)
        fallback_body["model"] = fallback_slug
        try:
            if compact:
                return await self._dispatch_byok_compact_responses(
                    request, fallback_body, response_slug=response_slug
                )
            return await self._dispatch_byok_responses(
                request, fallback_body, response_slug=response_slug
            )
        except web.HTTPException as exc:
            print(
                f"[fallback] {requested} -> {fallback_slug} failed ({exc.status}): {exc.text[:200]}",
                flush=True,
            )
            return None

    async def _post_openai_responses(
        self,
        request: web.Request,
        route: ShimModel,
        body: dict[str, Any],
    ) -> web.StreamResponse:
        """Forward a Responses API request directly to the upstream /responses endpoint."""
        url = _join_url(_route_base(route), "/responses")
        tool_types = responses_tool_type_map(body.get("tools"))
        custom_call_ids: set[str] = set()
        forwarded = prepare_openai_responses_upstream_body(dict(body))
        forwarded["model"] = route.model
        extra_headers = dict(route.extra_headers)
        extra_headers.setdefault("OpenAI-Beta", "responses=2026-02-06")
        headers = openai_upstream_headers(
            request.headers,
            api_key=route.api_key or None,
            extra_headers=extra_headers,
            accept="text/event-stream" if forwarded.get("stream") else None,
        )
        _dump_debug_request(route.slug, url, forwarded)
        log_upstream_request(f"byok-openai-responses:{route.slug}", url, forwarded)

        def disconnect_fn() -> bool:
            return _request_disconnected(request)

        policy = retry_policy_from_env()
        async with ClientSession(timeout=self.timeout) as session:
            if not forwarded.get("stream"):
                posted = await retry_aiohttp_post(
                    session,
                    url,
                    json=forwarded,
                    headers=headers,
                    policy=policy,
                    label=f"byok-openai-responses:{route.slug}",
                    disconnect_fn=disconnect_fn,
                )
                upstream = posted.response
                if posted.status >= 400:
                    observe_upstream_response(f"byok-openai-responses:{route.slug}", upstream)
                    text = posted.error_text or ""
                    log_upstream_response(
                        f"byok-openai-responses:{route.slug}",
                        url,
                        posted.status,
                        text,
                        request_body=forwarded,
                        stream=False,
                    )
                    code, message = parse_upstream_error(text, posted.status)
                    error = web.json_response(
                        _responses_error_payload(route.slug, code, message),
                        status=posted.status,
                    )
                    apply_upstream_headers_to_response(error, upstream_headers_from_response(upstream))
                    return error
                payload = await upstream.json(content_type=None)
                if isinstance(payload, dict):
                    payload = rewrite_openai_responses_custom_payload(
                        payload,
                        tool_types,
                        custom_call_ids=custom_call_ids,
                    )
                usage = payload.get("usage") if isinstance(payload, dict) else None
                observe_upstream_response(
                    f"byok-openai-responses:{route.slug}",
                    upstream,
                    usage=usage if isinstance(usage, dict) else None,
                )
                if isinstance(payload, dict):
                    response_id = payload.get("id")
                    output = payload.get("output") if isinstance(payload.get("output"), list) else []
                    if isinstance(response_id, str) and response_id:
                        self._store_responses_turn_conversation(
                            request,
                            body,
                            response_id,
                            output,
                        )
                response = web.json_response(payload)
                apply_upstream_headers_to_response(response, upstream_headers_from_response(upstream))
                log_upstream_response(
                    f"byok-openai-responses:{route.slug}",
                    url,
                    200,
                    json.dumps(payload, default=str)[:12_000] if isinstance(payload, dict) else "",
                    request_body=forwarded,
                )
                upstream.release()
                return response
            response = _sse_response()
            await response.prepare(request)
            emitter = ChatgptRelayEmitter(model=route.slug)
            collector = ChatgptPassthroughResponseCollector(forwarded)
            async with StreamGuard(
                response,
                emitter,
                label=f"byok-openai-responses:{route.slug}",
            ) as guard:
                posted = await retry_aiohttp_post(
                    session,
                    url,
                    json=forwarded,
                    headers=headers,
                    policy=policy,
                    label=f"byok-openai-responses:{route.slug}",
                    disconnect_fn=disconnect_fn,
                )
                upstream = posted.response
                if posted.status >= 400:
                    observe_upstream_response(f"byok-openai-responses:{route.slug}", upstream)
                    text = posted.error_text or ""
                    log_upstream_response(
                        f"byok-openai-responses:{route.slug}",
                        url,
                        posted.status,
                        text,
                        request_body=forwarded,
                        stream=True,
                    )
                    code, message = parse_upstream_error(text, posted.status)
                    await emitter.fail(response, message, code=code)
                    return response
                observe_upstream_response(f"byok-openai-responses:{route.slug}", upstream)
                log_upstream_response(
                    f"byok-openai-responses:{route.slug}",
                    url,
                    upstream.status,
                    request_body=forwarded,
                    stream=True,
                )
                guard.attach_upstream(upstream)
                try:
                    async for line in guard.iter_sse(request=request):
                        if line == "[DONE]":
                            guard.mark_upstream_done()
                            break
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            await _safe_write(response, f"data: {line}\n\n".encode())
                            continue
                        if isinstance(payload, dict):
                            payload = rewrite_openai_responses_custom_payload(
                                payload,
                                tool_types,
                                custom_call_ids=custom_call_ids,
                            )
                            collector.record(payload)
                            emitter.observe(payload)
                            if payload.get("type") in RESPONSES_TERMINAL_EVENTS:
                                guard.mark_upstream_done()
                            await _write_sse(response, payload)
                        else:
                            await _safe_write(response, f"data: {line}\n\n".encode())
                except ClientError as exc:
                    await guard.note_upstream_disconnect(exc)
            self._cache_collected_turn(request, body, collector)
            return response

    async def _post_openai_chat_completions(
        self,
        session: ClientSession,
        route: ShimModel,
        body: dict[str, Any],
        request_headers: Mapping[str, str] | None = None,
        disconnect_fn: Any | None = None,
    ) -> tuple[Any, tuple[int, str, str, str] | None]:
        url = _join_url(_route_base(route), "/chat/completions")
        headers = _openai_headers(
            request_headers or {},
            route,
            accept="text/event-stream" if body.get("stream") else None,
        )
        last_error: tuple[int, str, str, str] | None = None
        policy = retry_policy_from_env()
        for attempt in range(3):
            prepared = prepare_openai_chat_body(route, body)
            log_upstream_request(f"byok-openai-chat:{route.slug}", url, prepared)
            posted = await retry_aiohttp_post(
                session,
                url,
                json=prepared,
                headers=headers,
                policy=policy,
                label=f"byok-openai-chat:{route.slug}",
                disconnect_fn=disconnect_fn,
            )
            if posted.status < 400:
                log_upstream_response(
                    f"byok-openai-chat:{route.slug}",
                    url,
                    posted.status,
                    request_body=prepared,
                    stream=bool(body.get("stream")),
                )
                return posted.response, None
            status = posted.status
            text = posted.error_text or ""
            log_upstream_response(
                f"byok-openai-chat:{route.slug}",
                url,
                status,
                text,
                request_body=prepared,
                stream=bool(body.get("stream")),
            )
            code, message = parse_upstream_error(text, status)
            last_error = (status, text, code, message)
            if learn_parallel_tool_calls_compat_if_needed(route, status, message):
                print(
                    f"[compat] model={route.slug} retrying without parallel_tool_calls after upstream "
                    f"{status}: {message[:200]}",
                    flush=True,
                )
                continue
            if is_console_invalid_parameter_error(status, message):
                learned = learn_console_chat_compat_if_needed(route, status, message)
                if learned:
                    print(
                        f"[compat] model={route.slug} retrying with console chat sanitizer after "
                        f"upstream {status}: {message[:200]}",
                        flush=True,
                    )
                    continue
                if attempt < 2:
                    print(
                        f"[compat] model={route.slug} retrying console {status} (transient): "
                        f"{message[:200]}",
                        flush=True,
                    )
                    continue
            break
        return None, last_error

    async def _post_openai_chat(
        self, request: web.Request, route: ShimModel, body: dict[str, Any], as_responses: bool,
        *,
        response_slug: str | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
        responses_body: dict[str, Any] | None = None,
    ) -> web.StreamResponse:
        client_slug = response_slug or route.slug
        url = _join_url(_route_base(route), "/chat/completions")
        _dump_debug_request(route.slug, url, prepare_openai_chat_body(route, body))
        if body.get("stream"):
            return await self._stream_chat_loop(
                request,
                route,
                body,
                as_responses,
                response_slug=client_slug,
                tool_types=tool_types,
                tool_resolve=tool_resolve,
                responses_body=responses_body,
            )
        async with ClientSession(timeout=self.timeout) as session:
            upstream, err = await self._post_openai_chat_completions(
                session,
                route,
                body,
                request.headers,
                disconnect_fn=lambda: _request_disconnected(request),
            )
            if err is not None:
                status, text, code, message = err
                if as_responses:
                    error = web.json_response(
                        _responses_error_payload(client_slug, code, message),
                        status=status,
                    )
                    return error
                return web.Response(
                    status=status,
                    text=text,
                    content_type="text/plain",
                )
            upstream_response_headers: Mapping[str, str] = {}
            try:
                payload = await upstream.json(content_type=None)
                usage = payload.get("usage") if isinstance(payload, dict) else None
                observe_upstream_response(
                    f"byok-openai-chat:{route.slug}",
                    upstream,
                    usage=usage if isinstance(usage, dict) else None,
                )
                upstream_response_headers = upstream_headers_from_response(upstream)
            finally:
                upstream.release()
        if as_responses:
            response_payload = chat_completion_to_response(
                payload, client_slug, tool_types, tool_resolve
            )
            response_payload = await mcp_search.augment_response_with_tool_search(response_payload)
            if responses_body is not None:
                output = response_payload.get("output")
                self._store_responses_turn_conversation(
                    request,
                    responses_body,
                    str(response_payload.get("id") or ""),
                    output if isinstance(output, list) else [],
                )
            response = web.json_response(response_payload)
            apply_upstream_headers_to_response(response, upstream_response_headers)
            return response
        response = web.json_response(payload)
        apply_upstream_headers_to_response(response, upstream_response_headers)
        return response

    async def _stream_chat_loop(
        self,
        request: web.Request,
        route: ShimModel,
        body: dict[str, Any],
        as_responses: bool,
        *,
        response_slug: str | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
        max_turns: int = 6,
        responses_body: dict[str, Any] | None = None,
    ) -> web.StreamResponse:
        del max_turns
        client_slug = response_slug or route.slug
        label = f"byok-openai-chat:{route.slug}"
        state = (
            ResponsesStreamState(client_slug, tool_types=tool_types, tool_resolve=tool_resolve)
            if as_responses
            else None
        )
        emitter: Any = (
            ResponsesEmitter(state)
            if state is not None
            else RawChatEmitter()
        )
        policy = retry_policy_from_env()
        original_messages = list(body.get("messages", []))
        messages = list(original_messages)
        chat_body = {k: v for k, v in body.items() if k != "stream"}
        chat_body["stream"] = True
        response = _sse_response()
        prepared = False

        async def ensure_prepared() -> None:
            nonlocal prepared
            if not prepared:
                await response.prepare(request)
                prepared = True

        if as_responses:
            await ensure_prepared()
        async with ClientSession(timeout=self.timeout) as session:
            pending_upstream = None
            if not as_responses:
                pending_upstream, err = await self._post_openai_chat_completions(
                    session,
                    route,
                    {**chat_body, "messages": messages},
                    request.headers,
                    disconnect_fn=lambda: _request_disconnected(request),
                )
                if err is not None:
                    status, _text, code, message = err
                    print(
                        f"[stream] model={route.slug} upstream HTTP {status}: {message[:500]}",
                        flush=True,
                    )
                    return web.json_response(
                        {"error": {"message": message, "type": code, "code": code}},
                        status=status,
                    )
                await ensure_prepared()
            try:
                async with StreamGuard(
                    response,
                    emitter,
                    label=label,
                    finish_reason=(lambda: state.upstream_finish_reason if state is not None else None),
                ) as guard:
                    http_attempt = 0
                    continues = 0
                    prefill_in_flight = False
                    state_started = False
                    skipper = ReplaySkipper()

                    async def drop_upstream() -> None:
                        src = guard.upstream
                        guard.attach_upstream(None)
                        if src is not None:
                            await _close_upstream(src)

                    while True:
                        if pending_upstream is not None:
                            upstream, err = pending_upstream, None
                            pending_upstream = None
                        else:
                            turn_body = {**chat_body, "messages": messages}
                            upstream, err = await self._post_openai_chat_completions(
                                session,
                                route,
                                turn_body,
                                request.headers,
                                disconnect_fn=lambda: _request_disconnected(request),
                            )
                        if err is not None:
                            status, _text, code, message = err
                            print(
                                f"[stream] model={route.slug} upstream HTTP {status}: {message[:500]}",
                                flush=True,
                            )
                            if prefill_in_flight and status in PREFILL_REJECT_STATUS:
                                print(
                                    f"[stream] model={route.slug} assistant prefill rejected; "
                                    "ending incomplete",
                                    flush=True,
                                )
                                break
                            await ensure_prepared()
                            if state is not None:
                                if not state_started:
                                    await state.start(response)
                                    state_started = True
                                await state.fail(response, message, code=code)
                            else:
                                await emitter.fail(
                                    response,
                                    f"upstream {status}: {message[:200]}",
                                    code=code,
                                )
                            return response
                        prefill_in_flight = False
                        observe_upstream_response(f"byok-openai-chat-stream:{route.slug}", upstream)
                        guard.attach_upstream(upstream)
                        if state is not None:
                            state.upstream_finish_reason = None
                        disconnect_exc: BaseException | None = None
                        try:
                            async for line in guard.iter_sse(request=request):
                                if state is not None and not state_started:
                                    await state.start(response)
                                    state_started = True
                                if line == "[DONE]":
                                    guard.mark_upstream_done()
                                    break
                                try:
                                    event = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                if isinstance(event, dict) and event.get("type") == "ping":
                                    continue
                                if isinstance(event, dict):
                                    chunk_error = chat_chunk_upstream_error(event)
                                    if chunk_error is not None:
                                        code, message = chunk_error
                                        if state is not None:
                                            await state.fail(response, message, code=code)
                                        else:
                                            await emitter.fail(response, message, code=code)
                                        break
                                if state is not None:
                                    filtered = (
                                        skipper.filter_chunk(event)
                                        if isinstance(event, dict)
                                        else event
                                    )
                                    if filtered is None:
                                        continue
                                    await state.write_chat_delta(response, filtered)
                                else:
                                    await _write_sse(response, event)
                        except ClientError as exc:
                            disconnect_exc = exc
                        await drop_upstream()
                        if (
                            disconnect_exc is not None
                            and guard.can_retry
                            and http_attempt + 1 < policy.attempts
                        ):
                            http_attempt += 1
                            await policy.sleep(http_attempt - 1)
                            continue
                        if (
                            state is not None
                            and not state.failed
                            and should_prefill_continue(
                                finish_reason=state.upstream_finish_reason,
                                saw_done=guard.upstream_saw_done,
                                continues=continues,
                                as_responses=as_responses,
                            )
                        ):
                            prefill = assistant_prefill_message(state)
                            if prefill is not None:
                                continues += 1
                                messages = with_assistant_prefill(original_messages, prefill)
                                skipper = ReplaySkipper.from_state(state)
                                prefill_in_flight = True
                                http_attempt = 0
                                print(
                                    f"[stream] model={route.slug} silent EOF; "
                                    f"prefill continue {continues}/{MAX_PREFILL_CONTINUES}",
                                    flush=True,
                                )
                                continue
                        if disconnect_exc is not None and guard.can_retry:
                            await guard.note_upstream_disconnect(disconnect_exc)
                            return response
                        break
            finally:
                if as_responses and state is not None and responses_body is not None:
                    self._store_responses_turn_conversation(
                        request,
                        responses_body,
                        state.response_id,
                        state.output_items(),
                    )
        return response

    async def _post_openai_chat_as_anthropic(
        self, request: web.Request, route: ShimModel, body: dict[str, Any]
    ) -> web.StreamResponse:
        url = _join_url(_route_base(route), "/chat/completions")
        headers = _openai_headers(request.headers, route)
        _dump_debug_request(route.slug, url, body)
        async with ClientSession(timeout=self.timeout) as session:
            posted = await retry_aiohttp_post(
                session,
                url,
                json=body,
                headers=headers,
                policy=retry_policy_from_env(),
                label=f"byok-openai-chat-anthropic:{route.slug}",
                disconnect_fn=lambda: _request_disconnected(request),
            )
            upstream = posted.response
            if posted.status >= 400:
                observe_upstream_response(f"byok-openai-chat-anthropic:{route.slug}", upstream)
                return await _anthropic_error_response(upstream)
            observe_upstream_response(f"byok-openai-chat-anthropic:{route.slug}", upstream)
            if body.get("stream"):
                return await self._stream_openai_chat_as_anthropic(request, upstream, route)
            payload = await upstream.json(content_type=None)
            upstream_response_headers = upstream_headers_from_response(upstream)
            upstream.release()
        response = web.json_response(chat_completion_to_anthropic_message(payload, route.slug))
        apply_upstream_headers_to_response(response, upstream_response_headers)
        return response

    async def _post_anthropic_messages(
        self, request: web.Request, route: ShimModel, body: dict[str, Any]
    ) -> web.StreamResponse:
        url = _join_url(_route_base(route), "/messages")
        headers = _anthropic_headers(request.headers, route)
        log_upstream_request(f"byok-anthropic-messages:{route.slug}", url, body)
        async with ClientSession(timeout=self.timeout) as session:
            posted = await retry_aiohttp_post(
                session,
                url,
                json=body,
                headers=headers,
                policy=retry_policy_from_env(),
                label=f"byok-anthropic-messages:{route.slug}",
                disconnect_fn=lambda: _request_disconnected(request),
            )
            upstream = posted.response
            if posted.status >= 400:
                observe_upstream_response(f"byok-anthropic-messages:{route.slug}", upstream)
                text = posted.error_text or ""
                status = posted.status
                content_type = posted.content_type or "text/plain"
                log_upstream_response(
                    f"byok-anthropic-messages:{route.slug}",
                    url,
                    status,
                    text,
                    request_body=body,
                    stream=bool(body.get("stream")),
                )
                upstream.release()
                return _upstream_text_response(
                    status,
                    text,
                    content_type=content_type,
                    upstream_headers=upstream_headers_from_response(upstream),
                )
            observe_upstream_response(f"byok-anthropic-messages:{route.slug}", upstream)
            log_upstream_response(
                f"byok-anthropic-messages:{route.slug}",
                url,
                upstream.status,
                request_body=body,
                stream=bool(body.get("stream")),
            )
            if body.get("stream"):
                return await self._stream_raw_sse(request, upstream, route.slug)
            payload = await upstream.json(content_type=None)
            upstream_response_headers = upstream_headers_from_response(upstream)
            upstream.release()
        if isinstance(payload, dict):
            payload["model"] = route.slug
        response = web.json_response(payload)
        apply_upstream_headers_to_response(response, upstream_response_headers)
        return response

    async def _post_anthropic(
        self, request: web.Request, route: ShimModel, body: dict[str, Any], as_responses: bool,
        *,
        response_slug: str | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
        responses_body: dict[str, Any] | None = None,
    ) -> web.StreamResponse:
        client_slug = response_slug or route.slug
        url = _join_url(_route_base(route), "/messages")
        headers = _anthropic_headers(
            request.headers,
            route,
            accept="text/event-stream" if body.get("stream") else None,
        )
        log_upstream_request(f"byok-anthropic:{route.slug}", url, body)
        async with ClientSession(timeout=self.timeout) as session:
            posted = await retry_aiohttp_post(
                session,
                url,
                json=body,
                headers=headers,
                policy=retry_policy_from_env(),
                label=f"byok-anthropic:{route.slug}",
                disconnect_fn=lambda: _request_disconnected(request),
            )
            upstream = posted.response
            if posted.status >= 400:
                observe_upstream_response(f"byok-anthropic:{route.slug}", upstream)
                if as_responses and body.get("stream"):
                    return await _stream_responses_upstream_error(
                        request,
                        client_slug,
                        upstream,
                        slug=route.slug,
                    )
                text = posted.error_text or ""
                status = posted.status
                content_type = posted.content_type or "text/plain"
                log_upstream_response(
                    f"byok-anthropic:{route.slug}",
                    url,
                    status,
                    text,
                    request_body=body,
                    stream=bool(body.get("stream")),
                )
                upstream.release()
                return _upstream_text_response(
                    status,
                    text,
                    content_type=content_type,
                    upstream_headers=upstream_headers_from_response(upstream),
                )
            observe_upstream_response(f"byok-anthropic:{route.slug}", upstream)
            log_upstream_response(
                f"byok-anthropic:{route.slug}",
                url,
                upstream.status,
                request_body=body,
                stream=bool(body.get("stream")),
            )
            if body.get("stream"):
                return await self._stream_anthropic(
                    request,
                    upstream,
                    route,
                    as_responses,
                    response_slug=client_slug,
                    tool_types=tool_types,
                    tool_resolve=tool_resolve,
                    responses_body=responses_body,
                )
            payload = await upstream.json(content_type=None)
            upstream_response_headers = upstream_headers_from_response(upstream)
            upstream.release()
        if as_responses:
            response_payload = anthropic_to_response(payload, client_slug, tool_types, tool_resolve)
            if responses_body is not None:
                output = response_payload.get("output")
                self._store_responses_turn_conversation(
                    request,
                    responses_body,
                    str(response_payload.get("id") or ""),
                    output if isinstance(output, list) else [],
                )
            response = web.json_response(response_payload)
            apply_upstream_headers_to_response(response, upstream_response_headers)
            return response
        response = web.json_response(anthropic_to_chat_response(payload, client_slug))
        apply_upstream_headers_to_response(response, upstream_response_headers)
        return response

    async def _stream_openai_chat_as_anthropic(
        self, request: web.Request, upstream, route: ShimModel
    ) -> web.StreamResponse:
        response = prepare_downstream_sse_response(upstream)
        await response.prepare(request)
        state = AnthropicMessagesStreamState(route.slug)
        emitter = AnthropicMessagesEmitter(state)
        async with StreamGuard(
            response,
            emitter,
            label=f"byok-openai-chat-anthropic:{route.slug}",
            upstream=upstream,
        ) as guard:
            try:
                await state.start(response)
                async for line in guard.iter_sse(request=request):
                    if line == "[DONE]":
                        guard.mark_upstream_done()
                        break
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    await state.write_chat_delta(response, event)
            except ClientError as exc:
                await guard.note_upstream_disconnect(exc)
        return response

    async def _stream_anthropic(
        self,
        request: web.Request,
        upstream,
        route: ShimModel,
        as_responses: bool,
        *,
        response_slug: str | None = None,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
        responses_body: dict[str, Any] | None = None,
    ) -> web.StreamResponse:
        client_slug = response_slug or route.slug
        response = prepare_downstream_sse_response(upstream)
        await response.prepare(request)
        state = (
            ResponsesStreamState(client_slug, tool_types=tool_types, tool_resolve=tool_resolve)
            if as_responses
            else None
        )
        emitter: Any = ResponsesEmitter(state) if state is not None else RawChatEmitter()
        async with StreamGuard(
            response,
            emitter,
            label=f"byok-anthropic:{route.slug}",
            finish_reason=(lambda: state.upstream_finish_reason if state is not None else None),
            upstream=upstream,
        ) as guard:
            state_started = False
            try:
                async for line in guard.iter_sse(request=request):
                    if state is not None and not state_started:
                        await state.start(response)
                        state_started = True
                    if line == "[DONE]":
                        guard.mark_upstream_done()
                        break
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict) and event.get("error"):
                        code, message = parse_upstream_error(json.dumps(event), 502)
                        if state is not None:
                            await state.fail(response, message, code=code)
                        else:
                            await emitter.fail(response, message, code=code)
                        break
                    if state is not None:
                        await state.write_anthropic_delta(response, event)
                    else:
                        await _write_sse(response, _anthropic_stream_to_chat_chunk(event, client_slug))
            except ClientError as exc:
                await guard.note_upstream_disconnect(exc)
        if as_responses and state is not None and responses_body is not None:
            self._store_responses_turn_conversation(
                request,
                responses_body,
                state.response_id,
                state.output_items(),
            )
        return response

    async def _stream_raw_sse(self, request: web.Request, upstream, model_slug: str | None = None) -> web.StreamResponse:
        response = prepare_downstream_sse_response(upstream)
        await response.prepare(request)
        emitter = AnthropicRelayEmitter(model=model_slug or "anthropic")
        async with StreamGuard(
            response,
            emitter,
            label=f"byok-anthropic-messages:{model_slug or 'anthropic'}",
            upstream=upstream,
        ) as guard:
            try:
                async for line in guard.iter_sse(request=request):
                    if line == "[DONE]":
                        guard.mark_upstream_done()
                        break
                    if model_slug and line.startswith("{"):
                        try:
                            event = json.loads(line)
                            if isinstance(event, dict) and event.get("type") == "message_start":
                                msg = event.get("message")
                                if isinstance(msg, dict):
                                    msg["model"] = model_slug
                            if isinstance(event, dict):
                                emitter.observe(event)
                            await _write_anthropic_sse(response, event.get("type", "message"), event)
                            continue
                        except json.JSONDecodeError:
                            pass
                    await _safe_write(response, f"data: {line}\n\n".encode())
            except ClientError as exc:
                await guard.note_upstream_disconnect(exc)
        return response


_DROP_ITEM = object()


def _chatgpt_input_items(input_value: Any) -> list[Any]:
    if isinstance(input_value, list):
        return copy.deepcopy(input_value)
    if input_value is None:
        return []
    return [{"type": "message", "role": "user", "content": copy.deepcopy(input_value)}]


class ChatgptPassthroughResponseCollector:
    def __init__(self, forwarded: dict[str, Any]):
        self._input = _chatgpt_input_items(forwarded.get("input"))
        self.response_id: str | None = None
        self.completed = False
        self._output: list[Any] = []

    @property
    def completed_response_id(self) -> str | None:
        """Response id only once upstream completed it; failed/errored turns never advance cache or chain."""
        return self.response_id if self.completed else None

    def record(self, event: dict[str, Any]) -> None:
        if event.get("type") == "response.completed":
            self.completed = True
        response = event.get("response")
        if isinstance(response, dict):
            response_id = response.get("id")
            if isinstance(response_id, str):
                self.response_id = response_id
            output = response.get("output")
            if isinstance(output, list) and output:
                self._output = copy.deepcopy(output)
                return
        if event.get("type") == "response.output_item.done":
            item = event.get("item")
            if isinstance(item, dict):
                self._output.append(copy.deepcopy(item))

    def conversation_items(self) -> list[Any]:
        return [*copy.deepcopy(self._input), *copy.deepcopy(self._output)]

    def output_items(self) -> list[Any]:
        return copy.deepcopy(self._output)


def _sanitize_chatgpt_passthrough_body(
    body: dict[str, Any],
    *,
    strip_previous_response_id: bool = False,
    strip_generate: bool = True,
    lite_mode: bool = False,
) -> dict[str, Any]:
    sanitized = _sanitize_chatgpt_passthrough_value(body)
    if not isinstance(sanitized, dict):
        return {}
    if strip_previous_response_id:
        sanitized.pop("previous_response_id", None)
    return _finalize_chatgpt_passthrough_body(
        sanitized,
        strip_generate=strip_generate,
        lite_mode=lite_mode,
    )


def _finalize_chatgpt_passthrough_body(
    body: dict[str, Any],
    *,
    strip_generate: bool = True,
    lite_mode: bool = False,
) -> dict[str, Any]:
    # Force store=false (ChatGPT Codex). Keep passthrough payloads as untouched
    # as possible: only strip HTTP-unsupported `generate` on HTTP (never on WS
    # prewarm frames), and only fill missing Lite defaults when Lite is active.
    forwarded = dict(body)
    forwarded["store"] = False
    if strip_generate:
        forwarded.pop("generate", None)
    if lite_mode:
        return _apply_chatgpt_lite_constraints(forwarded)
    return forwarded


# /codex/responses/compact 400s on store and stream.
_CHATGPT_COMPACT_UNSUPPORTED_REQUEST_KEYS = (
    "store",
    "stream",
)


def _finalize_chatgpt_compact_passthrough_body(
    body: dict[str, Any],
    *,
    lite_mode: bool = False,
) -> dict[str, Any]:
    forwarded = dict(body)
    for key in _CHATGPT_COMPACT_UNSUPPORTED_REQUEST_KEYS:
        forwarded.pop(key, None)
    if lite_mode:
        return _apply_chatgpt_lite_constraints(forwarded)
    return forwarded


CHATGPT_LITE_REASONING_CONTEXT = "all_turns"


def _apply_chatgpt_lite_constraints(body: dict[str, Any]) -> dict[str, Any]:
    """Fill missing Lite defaults when ``X-OpenAI-Internal-Codex-Responses-Lite`` is set.

    Lite ``/codex/responses`` currently 400s when ``reasoning.context`` or
    ``parallel_tool_calls`` are omitted (e.g. shim-synthesized compaction
    fallbacks). Never overwrite values explicitly supplied by the client so new
    Lite capabilities (parallel tool calls, ``current_turn``, etc.) pass
    through untouched.
    """
    forwarded = dict(body)
    reasoning = forwarded.get("reasoning")
    if isinstance(reasoning, dict):
        if "context" not in reasoning:
            updated = dict(reasoning)
            updated["context"] = CHATGPT_LITE_REASONING_CONTEXT
            forwarded["reasoning"] = updated
    else:
        forwarded["reasoning"] = {"context": CHATGPT_LITE_REASONING_CONTEXT}
    if "parallel_tool_calls" not in forwarded:
        forwarded["parallel_tool_calls"] = False
    return forwarded


def _sanitize_chatgpt_compact_passthrough_body(
    body: dict[str, Any],
    *,
    lite_mode: bool = False,
) -> dict[str, Any]:
    sanitized = _sanitize_chatgpt_passthrough_value(body)
    if not isinstance(sanitized, dict):
        return {}
    return _finalize_chatgpt_compact_passthrough_body(sanitized, lite_mode=lite_mode)


def _sanitize_chatgpt_passthrough_value(value: Any) -> Any:
    if isinstance(value, list):
        output = []
        for item in value:
            sanitized = _sanitize_chatgpt_passthrough_value(item)
            if sanitized is not _DROP_ITEM:
                output.append(sanitized)
        return output
    if isinstance(value, dict):
        if value.get("type") == "reasoning" and _has_shim_encrypted_content(value):
            return _DROP_ITEM
        if value.get("type") == "compaction":
            return _sanitize_chatgpt_passthrough_compaction(value)
        output = {}
        for key, item in value.items():
            if key == "encrypted_content" and isinstance(item, str) and _is_shim_opaque_encrypted_content(item):
                continue
            sanitized = _sanitize_chatgpt_passthrough_value(item)
            if sanitized is not _DROP_ITEM:
                output[key] = sanitized
        if output.get("type") == "function_call":
            item_id = output.get("id")
            call_id = output.get("call_id")
            if (
                isinstance(item_id, str)
                and item_id.startswith("fc_")
                and isinstance(call_id, str)
                and call_id.startswith("call_")
            ):
                return output
            return tool_translate.apply_function_call_ids(output)
        if output.get("type") == "function_call_output":
            return tool_translate.strip_function_call_output_item_id(output)
        return output
    return value


def _is_shim_opaque_encrypted_content(value: str) -> bool:
    return value.startswith(SHIM_ENCRYPTED_CONTENT_PREFIX) or value.startswith(SHIM_COMPACTION_PREFIX)


def _sanitize_chatgpt_passthrough_compaction(value: dict[str, Any]) -> Any:
    """Keep OpenAI-native compaction blobs; rewrite shim-encoded summaries to text.

    After native ChatGPT compact, Desktop resends the returned ``compaction`` item
    on the next turn. Dropping those blobs strips the compacted thread state and
    breaks goal-following between compactions. Shim-encoded summaries are not valid
    ChatGPT ciphertext, so those still become developer messages.
    """
    encrypted = value.get("encrypted_content")
    if isinstance(encrypted, str) and encrypted.startswith(SHIM_COMPACTION_PREFIX):
        summary = decode_shim_compaction_summary(encrypted)
        if not summary:
            return _DROP_ITEM
        return {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": f"Compacted conversation state:\n{summary}"}],
        }
    if isinstance(encrypted, str) and encrypted.strip() and not _is_shim_opaque_encrypted_content(encrypted):
        # OpenAI-native compaction ciphertext — forward unchanged for ChatGPT round-trip.
        return value
    return _DROP_ITEM


def _has_shim_encrypted_content(value: dict[str, Any]) -> bool:
    encrypted_content = value.get("encrypted_content")
    return isinstance(encrypted_content, str) and encrypted_content.startswith(SHIM_ENCRYPTED_CONTENT_PREFIX)


def _chatgpt_response_model_aliases(*extra: str | None) -> set[str]:
    aliases = {CHATGPT_MODEL_SLUG, *(candidate.slug for candidate in SESSION_TITLE_PASSTHROUGH_CANDIDATES)}
    for slug in extra:
        if slug:
            aliases.add(slug)
    return aliases


def _is_rewritable_chatgpt_model(current: Any, aliases: set[str]) -> bool:
    if not isinstance(current, str) or not current:
        return False
    if current in aliases:
        return True
    return any(
        current.startswith(f"{alias}-") or current.startswith(f"{alias}.")
        for alias in aliases
    )


def _rewrite_response_model(
    payload: Any,
    model: str | None,
    *,
    from_models: set[str] | None = None,
) -> None:
    if not model:
        return
    aliases = from_models if from_models is not None else _chatgpt_response_model_aliases()
    if isinstance(payload, dict):
        if _is_rewritable_chatgpt_model(payload.get("model"), aliases):
            payload["model"] = model
        for value in payload.values():
            _rewrite_response_model(value, model, from_models=aliases)
    elif isinstance(payload, list):
        for item in payload:
            _rewrite_response_model(item, model, from_models=aliases)


# Desktop accumulates `response.reasoning_summary_text.delta` during the turn.
# llama.cpp often emits reasoning in one large chunk; split so the UI updates live.
_REASONING_DELTA_CHUNK_CHARS = 80


def _iter_reasoning_delta_chunks(text: str, chunk_size: int = _REASONING_DELTA_CHUNK_CHARS) -> list[str]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end
    return chunks


def _tool_call_arguments_complete(tc: dict[str, Any], *, at_stream_end: bool = False) -> bool:
    name = tc.get("name") or ""
    if not name:
        return False
    args = tc.get("arguments") or ""
    if not isinstance(args, str) or not args.strip():
        return False
    stripped = args.strip()
    looks_json = stripped.startswith("{") or stripped.startswith("[")
    if looks_json:
        try:
            json.loads(args)
        except json.JSONDecodeError:
            return False
        return True
    if tc.get("output_type") == "custom_tool_call":
        return at_stream_end
    try:
        json.loads(args)
    except json.JSONDecodeError:
        return False
    return True


def _responses_output_type_for_tool(name: str, tool_types: dict[str, str] | None = None) -> str:
    original_type = original_responses_tool_type(name, tool_types)
    if original_type in {"apply_patch", "custom", "freeform"}:
        return "custom_tool_call"
    if original_type.startswith("web_search"):
        return "web_search_call"
    return "function_call"


def _stream_tool_added_item(state: dict[str, Any], status: str = "in_progress") -> dict[str, Any]:
    output_type = state.get("output_type", "function_call")
    if output_type == "custom_tool_call":
        return {
            "id": state["id"],
            "type": "custom_tool_call",
            "status": status,
            "call_id": state["call_id"],
            "name": state["name"],
            "input": "" if status == "in_progress" else unwrap_custom_tool_input(state.get("arguments", "")),
        }
    if output_type == "web_search_call":
        return _web_search_stream_item(state, status)
    item: dict[str, Any] = {
        "id": state["id"],
        "type": "function_call",
        "status": status,
        "call_id": state["call_id"],
        "name": state["name"],
        "arguments": "" if status == "in_progress" else state.get("arguments", ""),
    }
    if state.get("namespace"):
        item["namespace"] = state["namespace"]
    return item


def _tool_argument_delta_payload(state: dict[str, Any], delta: str) -> dict[str, Any] | None:
    if not delta:
        return None
    output_type = state.get("output_type", "function_call")
    if output_type == "custom_tool_call":
        args = str(state.get("arguments") or "")
        stripped = args.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            return None
        return {
            "type": "response.custom_tool_call_input.delta",
            "item_id": state["id"],
            "output_index": state["output_index"],
            "delta": delta,
        }
    if output_type == "web_search_call":
        return {
            "type": "response.function_call_arguments.delta",
            "item_id": state["id"],
            "output_index": state["output_index"],
            "delta": delta,
        }
    return {
        "type": "response.function_call_arguments.delta",
        "item_id": state["id"],
        "output_index": state["output_index"],
        "delta": delta,
    }


def _web_search_stream_item(state: dict[str, Any], status: str) -> dict[str, Any]:
    query = ""
    raw_arguments = state.get("arguments") or ""
    try:
        parsed = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError:
        parsed = {"query": raw_arguments}
    if isinstance(parsed, dict):
        query = str(parsed.get("query") or parsed.get("q") or parsed.get("search_query") or "")
    return {
        "id": state["id"],
        "type": "web_search_call",
        "status": status,
        "call_id": state["call_id"],
        "action": {"type": "search", "query": query},
    }


def _should_defer_tool_name(name: str) -> bool:
    if not name:
        return True
    if mcp_search.is_tool_search_call(name) or mcp_search.parse_mcp_tool_reference(name):
        return False
    return name.startswith("mcp")


class AnthropicMessagesStreamState:
    """Translates OpenAI chat-completions chunks into Anthropic Messages SSE."""

    def __init__(self, model: str):
        self.message_id = f"msg_{uuid.uuid4().hex[:24]}"
        self.model = model
        self.next_index = 0
        self.text_index: int | None = None
        self.reasoning_index: int | None = None
        self.text_open = False
        self.reasoning_open = False
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.stop_reason = "end_turn"
        self.failed = False
        self.terminal_emitted = False

    async def start(self, response: web.StreamResponse) -> None:
        await _write_anthropic_sse(
            response,
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    async def write_chat_delta(self, response: web.StreamResponse, chunk: dict[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage = normalize_responses_usage(usage)
        choice = (chunk.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self.stop_reason = _chat_finish_to_anthropic_stop(finish_reason)
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            await self._reasoning_delta(response, str(reasoning))
        content = delta.get("content")
        if content:
            if self.reasoning_open:
                await self._close_reasoning(response)
            await self._text_delta(response, str(content))
        for call in delta.get("tool_calls") or []:
            await self._tool_delta(response, call)

    async def finish(self, response: web.StreamResponse) -> None:
        if self.failed or self.terminal_emitted:
            return
        if self.reasoning_open:
            await self._close_reasoning(response)
        if self.text_open:
            await self._close_text(response)
        for index in sorted(self.tool_calls):
            state = self.tool_calls[index]
            if not state.get("closed"):
                await self._close_tool(response, index, state)
        await _write_anthropic_sse(
            response,
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                "usage": _responses_usage_to_anthropic_usage(self.usage) or {"output_tokens": 0},
            },
        )
        await _write_anthropic_sse(response, "message_stop", {"type": "message_stop"})
        self.terminal_emitted = True

    async def fail(self, response: web.StreamResponse, message: str, *, code: str = "upstream_error") -> None:
        if self.failed or self.terminal_emitted:
            return
        if self.reasoning_open:
            await self._close_reasoning(response)
        if self.text_open:
            await self._close_text(response)
        for index in sorted(self.tool_calls):
            state = self.tool_calls[index]
            if state.get("open") and not state.get("closed"):
                await self._close_tool(response, index, state)
        await _write_anthropic_sse(
            response,
            "error",
            {"type": "error", "error": {"type": code, "message": message}},
        )
        self.failed = True
        self.terminal_emitted = True

    async def _text_delta(self, response: web.StreamResponse, text: str) -> None:
        if self.text_index is None:
            self.text_index = self.next_index
            self.next_index += 1
            self.text_open = True
            await _write_anthropic_sse(
                response,
                "content_block_start",
                {"type": "content_block_start", "index": self.text_index, "content_block": {"type": "text", "text": ""}},
            )
        await _write_anthropic_sse(
            response,
            "content_block_delta",
            {"type": "content_block_delta", "index": self.text_index, "delta": {"type": "text_delta", "text": text}},
        )

    async def _close_text(self, response: web.StreamResponse) -> None:
        if self.text_index is None:
            return
        await _write_anthropic_sse(response, "content_block_stop", {"type": "content_block_stop", "index": self.text_index})
        self.text_index = None
        self.text_open = False

    async def _reasoning_delta(self, response: web.StreamResponse, text: str) -> None:
        if self.reasoning_index is None:
            self.reasoning_index = self.next_index
            self.next_index += 1
            self.reasoning_open = True
            await _write_anthropic_sse(
                response,
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": self.reasoning_index,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            )
        await _write_anthropic_sse(
            response,
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": self.reasoning_index,
                "delta": {"type": "thinking_delta", "thinking": text},
            },
        )

    async def _close_reasoning(self, response: web.StreamResponse) -> None:
        if self.reasoning_index is None:
            return
        await _write_anthropic_sse(
            response,
            "content_block_stop",
            {"type": "content_block_stop", "index": self.reasoning_index},
        )
        self.reasoning_index = None
        self.reasoning_open = False

    async def _tool_delta(self, response: web.StreamResponse, call: dict[str, Any]) -> None:
        index = int(call.get("index", 0))
        fn = call.get("function") or {}
        state = self.tool_calls.setdefault(
            index,
            {
                "id": "",
                "name": "",
                "arguments": "",
                "emitted": 0,
                "block_index": None,
                "open": False,
                "closed": False,
            },
        )
        if call.get("id"):
            state["id"] = call["id"]
        if fn.get("name"):
            state["name"] += fn["name"]
        if fn.get("arguments"):
            state["arguments"] += fn["arguments"]
        if not state["open"] and state["name"]:
            if self.reasoning_open:
                await self._close_reasoning(response)
            if self.text_open:
                await self._close_text(response)
            await self._open_tool(response, index, state)
        if state["open"] and len(state["arguments"]) > state["emitted"]:
            delta = state["arguments"][state["emitted"] :]
            state["emitted"] = len(state["arguments"])
            await _write_anthropic_sse(
                response,
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": state["block_index"],
                    "delta": {"type": "input_json_delta", "partial_json": delta},
                },
            )

    async def _open_tool(self, response: web.StreamResponse, index: int, state: dict[str, Any]) -> None:
        state["block_index"] = self.next_index
        self.next_index += 1
        state["open"] = True
        if not state["id"]:
            state["id"] = f"call_{index}"
        await _write_anthropic_sse(
            response,
            "content_block_start",
            {
                "type": "content_block_start",
                "index": state["block_index"],
                "content_block": {
                    "type": "tool_use",
                    "id": state["id"],
                    "name": state["name"] or "tool",
                    "input": {},
                },
            },
        )

    async def _close_tool(self, response: web.StreamResponse, index: int, state: dict[str, Any]) -> None:
        if not state["open"]:
            await self._open_tool(response, index, state)
            if len(state["arguments"]) > state["emitted"]:
                delta = state["arguments"][state["emitted"] :]
                state["emitted"] = len(state["arguments"])
                await _write_anthropic_sse(
                    response,
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": state["block_index"],
                        "delta": {"type": "input_json_delta", "partial_json": delta},
                    },
                )
        await _write_anthropic_sse(
            response,
            "content_block_stop",
            {"type": "content_block_stop", "index": state["block_index"]},
        )
        state["open"] = False
        state["closed"] = True


class ResponsesStreamState:
    """Translates upstream chat-completions / anthropic stream events into the
    Codex Desktop Responses-API event sequence. Keeps the message item and
    each tool call as separate output items with stable indices, and emits
    proper .added / .delta / .done / .completed events plus a final
    proper .added / .delta / .done / .completed events. Emits ``response.completed``
    only when every open item was fully received, and ``response.incomplete``
    otherwise; either way the turn always ends with a terminal event."""

    def __init__(
        self,
        model: str,
        tool_types: dict[str, str] | None = None,
        tool_resolve: dict[str, tuple[str | None, str]] | None = None,
    ):
        self.response_id = f"resp_{int(time.time() * 1000)}"
        self.message_item_id = f"msg_{int(time.time() * 1000)}"
        self.model = model
        self.failed = False
        self.terminal_emitted = False
        self.terminal_event: str | None = None
        self.message_index: int | None = None  # output_index for the assistant message
        self.message_text = ""
        self.message_opened = False
        self.message_closed = False
        self.usage: dict[str, Any] | None = None
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.mcp_tool_calls: dict[int, dict[str, Any]] = {}
        self.tool_search_calls: dict[int, dict[str, Any]] = {}
        # Reasoning (extended thinking) blocks, keyed by upstream index.
        self.reasoning_blocks: dict[Any, dict[str, Any]] = {}
        # Cursor thinking is split at tool/text boundaries into separate items so
        # Desktop can render them as distinct bubbles; a singleton key would drop
        # every thought after the first tool.
        self._cursor_thinking_seq = 0
        self.finished_messages: list[tuple[int, dict[str, Any]]] = []
        self.next_output_index = 0
        self.completed_turns: list[dict[str, Any]] = []
        self.upstream_finish_reason: str | None = None
        self.upstream_native_finish_reason: str | None = None
        self.tool_types = tool_types or {}
        self.tool_resolve = tool_resolve or {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self, response: web.StreamResponse) -> None:
        await _write_sse(response, {"type": "response.created", "response": self._response("in_progress")})

    async def fail(
        self,
        response: web.StreamResponse,
        message: str,
        *,
        code: str = "upstream_error",
    ) -> None:
        if self.failed or self.terminal_emitted:
            return
        await self.close_turn_items(response)
        await _write_sse(
            response,
            {
                "type": "error",
                "code": code,
                "message": message,
            },
        )
        failed_response = self._response("failed", final=True)
        failed_response["error"] = {"code": code, "message": message}
        await _write_sse(
            response,
            {"type": "response.failed", "response": failed_response},
        )
        await _safe_write(response, b"data: [DONE]\n\n")
        self.failed = True
        self.terminal_emitted = True
        self.terminal_event = "response.failed"

    async def finish(self, response: web.StreamResponse, *, upstream_saw_done: bool) -> None:
        """Terminate the turn, always emitting a terminal event.

        Plenty of OpenAI-compatible upstreams (and any proxy that cuts a long
        stream) end the SSE with a bare EOF instead of ``data: [DONE]``. Closing
        our own stream without a terminal event makes Codex Desktop abort the
        turn with "stream closed before response.completed" and lose the whole
        turn, so a missing sentinel is downgraded to ``response.incomplete``
        rather than silence.
        """
        if self.failed or self.terminal_emitted:
            return
        await self.close_turn_items(response)
        if not upstream_saw_done:
            print(
                f"[stream] model={self.model} upstream ended without [DONE]; "
                "synthesizing terminal event",
                flush=True,
            )
        error_reason = self._upstream_error_finish_reason()
        if error_reason or (
            not self._has_visible_output()
            and not upstream_saw_done
            and not self._has_open_incomplete_items()
        ):
            code = error_reason or "upstream_empty_stream"
            message = (
                f"Upstream finished with {error_reason}"
                if error_reason
                else "Upstream stream ended without content"
            )
            await self.fail(response, message, code=code)
            return
        conclusive = is_conclusive_finish(
            self.upstream_finish_reason, saw_done=upstream_saw_done
        )
        if (
            not self._has_open_incomplete_items()
            and conclusive
            and self.upstream_finish_reason != "length"
        ):
            await _write_sse(
                response,
                {"type": "response.completed", "response": self._response("completed", final=True)},
            )
            self.terminal_event = "response.completed"
        else:
            self._log_incomplete_tool_calls()
            incomplete_response = self._response("incomplete", final=True)
            if self.upstream_finish_reason == "length":
                incomplete_response["incomplete_details"] = {"reason": "max_output_tokens"}
            await _write_sse(
                response,
                {"type": "response.incomplete", "response": incomplete_response},
            )
            self.terminal_event = "response.incomplete"
        await _safe_write(response, b"data: [DONE]\n\n")
        self.terminal_emitted = True

    def _upstream_error_finish_reason(self) -> str | None:
        native = str(self.upstream_native_finish_reason or "").strip().lower()
        finish = str(self.upstream_finish_reason or "").strip().lower()
        if native in {"error", "network_error", "provider_error", "internal_error", "unknown_error"}:
            return native
        if finish in {"error", "network_error", "provider_error", "internal_error", "unknown_error"}:
            return finish
        return None

    def _has_visible_output(self) -> bool:
        if str(self.message_text or "").strip():
            return True
        for tc in (
            *self.tool_calls.values(),
            *self.mcp_tool_calls.values(),
            *self.tool_search_calls.values(),
        ):
            if str(tc.get("name") or "").strip() or str(tc.get("arguments") or "").strip():
                return True
        return False

    def _has_open_incomplete_items(self) -> bool:
        if self.message_opened and not self.message_closed:
            return True
        for state in self.reasoning_blocks.values():
            if not state.get("closed"):
                return True
        for tc in (
            *self.tool_calls.values(),
            *self.mcp_tool_calls.values(),
            *self.tool_search_calls.values(),
        ):
            if tc.get("closed"):
                continue
            if not _tool_call_arguments_complete(tc):
                return True
        return False

    async def close_turn_items(self, response: web.StreamResponse) -> None:
        for state in sorted(self.reasoning_blocks.values(), key=lambda s: s["output_index"]):
            if not state.get("closed"):
                await self._close_reasoning(response, state)
        if self.message_opened and not self.message_closed and self.message_text:
            await self._close_message(response)
        for state in sorted(self.tool_calls.values(), key=lambda s: s["output_index"]):
            if state.get("closed"):
                continue
            if mcp_search.is_tool_search_call(state.get("name") or ""):
                continue
            if mcp_search.parse_mcp_tool_reference(state.get("name") or ""):
                continue
            if _tool_call_arguments_complete(state, at_stream_end=True):
                await self._close_tool(response, state, at_stream_end=True)
        for state in sorted(self.mcp_tool_calls.values(), key=lambda s: s["output_index"]):
            if not state.get("closed") and _tool_call_arguments_complete(state):
                await self._close_mcp_tool(response, state)
        for state in sorted(self.tool_search_calls.values(), key=lambda s: s["output_index"]):
            if not state.get("closed") and _tool_call_arguments_complete(state):
                await self._close_tool_search(response, state)

    def _log_incomplete_tool_calls(self) -> None:
        incomplete: list[str] = []
        for tc in (
            *self.tool_calls.values(),
            *self.mcp_tool_calls.values(),
            *self.tool_search_calls.values(),
        ):
            if tc.get("closed"):
                continue
            name = tc.get("name") or "?"
            args = tc.get("arguments") or ""
            if _tool_call_arguments_complete(tc):
                continue
            incomplete.append(f"{name}({len(args)} arg chars)")
        if incomplete:
            print(
                f"[stream] model={self.model} incomplete_tool_calls_at_stream_end={incomplete}",
                flush=True,
            )

    def snapshot_turn(self) -> None:
        self.completed_turns.append(self._current_turn_dict())

    def reset_for_next_turn(self) -> None:
        turn_num = len(self.completed_turns)
        self.message_item_id = f"msg_{int(time.time() * 1000)}_{turn_num}"
        self.message_index = None
        self.message_text = ""
        self.message_opened = False
        self.message_closed = False
        self.tool_calls = {}
        self.mcp_tool_calls = {}
        self.tool_search_calls = {}
        self.reasoning_blocks = {}
        self.finished_messages = []
        self.upstream_finish_reason = None
        self.upstream_native_finish_reason = None

    def _current_turn_dict(self) -> dict[str, Any]:
        return {
            "message_item_id": self.message_item_id,
            "message_index": self.message_index,
            "message_text": self.message_text,
            "message_opened": self.message_opened,
            "message_closed": self.message_closed,
            "tool_calls": dict(self.tool_calls),
            "mcp_tool_calls": dict(self.mcp_tool_calls),
            "tool_search_calls": dict(self.tool_search_calls),
            "reasoning_blocks": dict(self.reasoning_blocks),
        }

    # ------------------------------------------------------------------
    # Chat-completions (OpenAI-style) deltas
    # ------------------------------------------------------------------
    async def write_chat_delta(
        self,
        response: web.StreamResponse,
        chunk: dict[str, Any],
    ) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage = normalize_responses_usage(usage)
        choice = (chunk.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None:
            self.upstream_finish_reason = str(finish_reason)
        native_finish = choice.get("native_finish_reason")
        if native_finish is not None:
            self.upstream_native_finish_reason = str(native_finish)
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            await self._chat_reasoning_delta(response, reasoning)
        for call in delta.get("tool_calls") or []:
            await self._chat_tool_delta(response, call)
        message = choice.get("message") or {}
        for call in message.get("tool_calls") or []:
            await self._chat_tool_delta(response, call)
        content = delta.get("content")
        if content:
            for state in list(self.reasoning_blocks.values()):
                if not state.get("closed"):
                    await self._close_reasoning(response, state)
            await self._text_delta(response, content)

    async def _emit_reasoning_summary_deltas(
        self, response: web.StreamResponse, state: dict[str, Any], text: str
    ) -> None:
        for delta in _iter_reasoning_delta_chunks(text):
            await _write_sse(
                response,
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "summary_index": 0,
                    "delta": delta,
                },
            )

    async def _chat_reasoning_delta(self, response: web.StreamResponse, text: str) -> None:
        state = self.reasoning_blocks.get(("chat",))
        if state is None:
            state = await self._open_reasoning(response, key=("chat",))
        state["text"] += text
        await self._emit_reasoning_summary_deltas(response, state, text)

    async def _chat_tool_delta(
        self,
        response: web.StreamResponse,
        call: dict[str, Any],
    ) -> None:
        index = int(call.get("index", 0))
        fn = call.get("function") or {}
        pending = self.tool_calls.get(index)
        if pending is not None and not pending.get("emitted"):
            pending["name"] = mcp_search.normalize_upstream_tool_name(
                (pending.get("name") or "") + (fn.get("name") or "")
            )
            arg_delta = fn.get("arguments") or ""
            if arg_delta:
                pending["arguments"] += arg_delta
            await self._finalize_pending_tool(response, index)
            if index in self.mcp_tool_calls:
                await self._chat_mcp_tool_delta(
                    response,
                    index,
                    call,
                    fn,
                    self.mcp_tool_calls[index]["name"],
                )
                return
            if index in self.tool_search_calls:
                await self._chat_tool_search_delta(
                    response,
                    index,
                    call,
                    fn,
                    self.tool_search_calls[index]["name"],
                )
                return
            pending = self.tool_calls.get(index)
            if pending is None or not pending.get("emitted"):
                return

        existing = (
            self.tool_calls.get(index)
            or self.mcp_tool_calls.get(index)
            or self.tool_search_calls.get(index)
        )
        name = existing.get("name") if existing else mcp_search.normalize_upstream_tool_name(fn.get("name") or "")
        if existing is not None and fn.get("name") and existing is not pending:
            existing["name"] = mcp_search.normalize_upstream_tool_name(
                (existing.get("name") or "") + (fn.get("name") or "")
            )
            name = existing["name"]
        if mcp_search.is_tool_search_call(name) or index in self.tool_search_calls:
            await self._chat_tool_search_delta(response, index, call, fn, name)
            return
        if mcp_search.parse_mcp_tool_reference(name) or index in self.mcp_tool_calls:
            await self._chat_mcp_tool_delta(response, index, call, fn, name)
            return
        state = self.tool_calls.get(index)
        if state is None:
            call_id = call.get("id") or f"call_{index}"
            output_type = _responses_output_type_for_tool(name, self.tool_types)
            item_id, normalized_call_id = call_id, call_id
            if output_type == "function_call":
                item_id, normalized_call_id = tool_translate.responses_function_call_ids(call_id)
            if _should_defer_tool_name(name):
                self.tool_calls[index] = {
                    "id": item_id,
                    "call_id": normalized_call_id,
                    "name": name,
                    "arguments": fn.get("arguments") or "",
                    "output_type": output_type,
                    "closed": False,
                    "emitted": False,
                }
                await self._finalize_pending_tool(response, index)
                return
            namespace, tool_name = resolve_namespaced_tool_name(name, self.tool_resolve)
            state = await self._open_tool(
                response,
                key=index,
                call_id=normalized_call_id,
                name=tool_name,
                namespace=namespace,
            )
            state["emitted"] = True
            arg_delta = fn.get("arguments") or ""
            if arg_delta:
                state["arguments"] = arg_delta
                payload = _tool_argument_delta_payload(state, arg_delta)
                if payload is not None:
                    await _write_sse(response, payload)
        else:
            if fn.get("name"):
                state["name"] = name
            arg_delta = fn.get("arguments") or ""
            if arg_delta:
                state["arguments"] += arg_delta
            if not state.get("emitted"):
                await self._finalize_pending_tool(response, index)
                state = self.tool_calls.get(index)
                if state is None or not state.get("emitted"):
                    return
            if arg_delta:
                payload = _tool_argument_delta_payload(state, arg_delta)
                if payload is not None:
                    await _write_sse(response, payload)
        state = self.tool_calls.get(index)
        if (
            state
            and state.get("emitted")
            and _tool_call_arguments_complete(state)
            and not state.get("closed")
        ):
            await self._close_tool(response, state)

    async def _finalize_pending_tool(self, response: web.StreamResponse, index: int) -> None:
        state = self.tool_calls.get(index)
        if state is None or state.get("emitted"):
            return
        name = state.get("name") or ""
        if mcp_search.is_tool_search_call(name):
            pending = self.tool_calls.pop(index)
            self.tool_search_calls[index] = {
                **pending,
                "opened": False,
                "closed": False,
            }
            return
        if mcp_search.parse_mcp_tool_reference(name):
            pending = self.tool_calls.pop(index)
            self.mcp_tool_calls[index] = {
                **pending,
                "opened": False,
                "closed": False,
            }
            return
        if _should_defer_tool_name(name):
            return
        if self.message_opened and not self.message_closed:
            await self._close_message(response)
        output_index = self.next_output_index
        self.next_output_index += 1
        namespace, tool_name = resolve_namespaced_tool_name(name, self.tool_resolve)
        if namespace is not None:
            state["namespace"] = namespace
            state["name"] = tool_name
            name = tool_name
        state.update(
            {
                "output_index": output_index,
                "emitted": True,
                "output_type": _responses_output_type_for_tool(name, self.tool_types),
            }
        )
        item = _stream_tool_added_item(state)
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item,
            },
        )
        if _tool_call_arguments_complete(state) and not state.get("closed"):
            await self._close_tool(response, state)

    async def _chat_tool_search_delta(
        self,
        response: web.StreamResponse,
        index: int,
        call: dict[str, Any],
        fn: dict[str, Any],
        name: str,
    ) -> None:
        state = self.tool_search_calls.get(index)
        if state is None:
            call_id = call.get("id") or f"call_{index}"
            state = {
                "id": call_id,
                "call_id": call_id,
                "name": fn.get("name") or "",
                "arguments": "",
                "closed": False,
                "opened": False,
            }
            self.tool_search_calls[index] = state
        elif fn.get("name"):
            state["name"] += fn.get("name")
        if not state.get("opened") and mcp_search.is_tool_search_call(state.get("name") or ""):
            state = await self._open_tool_search(response, index, state)
        arg_delta = fn.get("arguments") or ""
        if arg_delta:
            state["arguments"] += arg_delta
        if _tool_call_arguments_complete(state) and not state.get("closed"):
            await self._close_tool_search(response, state)

    async def _open_tool_search(
        self,
        response: web.StreamResponse,
        index: int,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        for reasoning in list(self.reasoning_blocks.values()):
            if not reasoning.get("closed"):
                await self._close_reasoning(response, reasoning)
        output_index = self.next_output_index
        self.next_output_index += 1
        state.update({"output_index": output_index, "opened": True})
        self.tool_search_calls[index] = state
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": tool_translate.tool_search_call_from_raw(
                    state["id"],
                    "",
                    "in_progress",
                ),
            },
        )
        return state

    async def _close_tool_search(
        self, response: web.StreamResponse, state: dict[str, Any]
    ) -> None:
        if state.get("closed"):
            return
        if not state.get("opened"):
            for index, candidate in self.tool_search_calls.items():
                if candidate is state:
                    state = await self._open_tool_search(response, index, state)
                    break
        state["closed"] = True
        raw_arguments = state.get("arguments") or ""
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": tool_translate.tool_search_call_from_raw(
                    state["id"],
                    raw_arguments,
                    "completed",
                ),
            },
        )

    async def _chat_mcp_tool_delta(
        self,
        response: web.StreamResponse,
        index: int,
        call: dict[str, Any],
        fn: dict[str, Any],
        name: str,
    ) -> None:
        state = self.mcp_tool_calls.get(index)
        if state is None:
            call_id = call.get("id") or f"call_{index}"
            item_id, normalized_call_id = tool_translate.responses_function_call_ids(call_id)
            state = {
                "id": item_id,
                "call_id": normalized_call_id,
                "name": name or fn.get("name") or "",
                "arguments": "",
                "closed": False,
                "opened": False,
            }
            self.mcp_tool_calls[index] = state
        elif mcp_search.parse_mcp_tool_reference(name):
            state["name"] = name
        elif fn.get("name"):
            state["name"] = mcp_search.normalize_upstream_tool_name(
                (state.get("name") or "") + fn.get("name")
            )
        if not state.get("opened") and mcp_search.parse_mcp_tool_reference(state.get("name") or ""):
            state = await self._open_mcp_tool(response, index, state)
        arg_delta = fn.get("arguments") or ""
        if arg_delta:
            state["arguments"] += arg_delta
            if state.get("opened"):
                await _write_sse(
                    response,
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": state["id"],
                        "output_index": state["output_index"],
                        "delta": arg_delta,
                    },
                )
        if _tool_call_arguments_complete(state) and not state.get("closed"):
            await self._close_mcp_tool(response, state)

    async def _open_mcp_tool(
        self,
        response: web.StreamResponse,
        index: int,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        parsed = mcp_search.parse_mcp_tool_reference(state.get("name") or "")
        if parsed is None:
            return state
        server, tool = parsed
        for reasoning in list(self.reasoning_blocks.values()):
            if not reasoning.get("closed"):
                await self._close_reasoning(response, reasoning)
        output_index = self.next_output_index
        self.next_output_index += 1
        state.update(
            {
                "output_index": output_index,
                "server": server,
                "tool": tool,
                "opened": True,
            }
        )
        self.mcp_tool_calls[index] = state
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": tool_translate.mcp_function_call_item(
                    state["id"],
                    server,
                    tool,
                    "",
                    "in_progress",
                ),
            },
        )
        prior_args = state.get("arguments") or ""
        if prior_args:
            await _write_sse(
                response,
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": state["id"],
                    "output_index": output_index,
                    "delta": prior_args,
                },
            )
        return state

    async def _close_mcp_tool(
        self, response: web.StreamResponse, state: dict[str, Any]
    ) -> None:
        if state.get("closed"):
            return
        if not _tool_call_arguments_complete(state):
            return
        if not state.get("opened"):
            for index, candidate in self.mcp_tool_calls.items():
                if candidate is state:
                    state = await self._open_mcp_tool(response, index, state)
                    break
        state["closed"] = True
        arguments = state.get("arguments") or ""
        await _write_sse(
            response,
            {
                "type": "response.function_call_arguments.done",
                "item_id": state["id"],
                "output_index": state["output_index"],
                "arguments": arguments,
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": tool_translate.mcp_function_call_item(
                    state["id"],
                    state["server"],
                    state["tool"],
                    arguments,
                    "completed",
                ),
            },
        )

    # ------------------------------------------------------------------
    # Anthropic deltas
    # ------------------------------------------------------------------
    async def write_anthropic_delta(self, response: web.StreamResponse, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "message_start":
            message = event.get("message") or {}
            usage = message.get("usage")
            if isinstance(usage, dict):
                self.usage = normalize_responses_usage(usage)
        if event_type == "content_block_start":
            block = event.get("content_block") or {}
            idx = int(event.get("index", 0))
            btype = block.get("type")
            if btype == "text":
                seed = block.get("text") or ""
                if seed:
                    await self._text_delta(response, seed)
            elif btype == "tool_use":
                raw_name = block.get("name") or ""
                namespace, tool_name = resolve_namespaced_tool_name(raw_name, self.tool_resolve)
                await self._open_tool(
                    response,
                    key=("anthropic", idx),
                    call_id=block.get("id") or f"call_{idx}",
                    name=tool_name,
                    namespace=namespace,
                )
            elif btype in {"thinking", "redacted_thinking"}:
                await self._open_reasoning(
                    response,
                    key=("anthropic_thinking", idx),
                    initial_text=block.get("thinking") or "",
                    initial_signature=block.get("signature") or "",
                    redacted=(btype == "redacted_thinking"),
                    redacted_data=block.get("data") or "",
                )
        elif event_type == "content_block_delta":
            idx = int(event.get("index", 0))
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                await self._text_delta(response, delta.get("text", ""))
            elif dtype == "input_json_delta":
                state = self.tool_calls.get(("anthropic", idx))
                if state is not None:
                    arg_delta = delta.get("partial_json") or ""
                    if arg_delta:
                        state["arguments"] += arg_delta
                        payload = _tool_argument_delta_payload(state, arg_delta)
                        if payload is not None:
                            await _write_sse(response, payload)
            elif dtype == "thinking_delta":
                state = self.reasoning_blocks.get(("anthropic_thinking", idx))
                if state is None:
                    state = await self._open_reasoning(response, key=("anthropic_thinking", idx))
                txt = delta.get("thinking") or ""
                if txt:
                    state["text"] += txt
                    await self._emit_reasoning_summary_deltas(response, state, txt)
            elif dtype == "signature_delta":
                state = self.reasoning_blocks.get(("anthropic_thinking", idx))
                if state is None:
                    state = await self._open_reasoning(response, key=("anthropic_thinking", idx))
                state["signature"] += delta.get("signature") or ""
        elif event_type == "message_delta":
            usage = event.get("usage")
            if isinstance(usage, dict):
                if self.usage is None or any(
                    key in usage for key in ("input_tokens", "prompt_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                ):
                    normalized = normalize_responses_usage(usage)
                    if normalized is not None:
                        self.usage = normalized if self.usage is None else {**self.usage, **normalized}
                output_tokens = usage.get("output_tokens")
                if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
                    if self.usage is None:
                        self.usage = normalize_responses_usage(usage)
                    else:
                        self.usage["output_tokens"] = output_tokens
                        self.usage["total_tokens"] = int(self.usage.get("input_tokens") or 0) + output_tokens
        elif event_type == "content_block_stop":
            idx = int(event.get("index", 0))
            tool_state = self.tool_calls.get(("anthropic", idx))
            if tool_state is not None and not tool_state.get("closed"):
                await self._close_tool(response, tool_state)
            r_state = self.reasoning_blocks.get(("anthropic_thinking", idx))
            if r_state is not None and not r_state.get("closed"):
                await self._close_reasoning(response, r_state)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    async def _open_message(self, response: web.StreamResponse) -> None:
        self.message_index = self.next_output_index
        self.next_output_index += 1
        self.message_opened = True
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": self.message_index,
                "item": {
                    "id": self.message_item_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.content_part.added",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        )

    async def _close_message(self, response: web.StreamResponse) -> None:
        if not self.message_opened or self.message_closed:
            return
        self.message_closed = True
        await _write_sse(
            response,
            {
                "type": "response.output_text.done",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "text": self.message_text,
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.content_part.done",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": self.message_text, "annotations": []},
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": self.message_index,
                "item": self._message_item("completed"),
            },
        )
        if self.message_index is not None:
            self.finished_messages.append((self.message_index, self._message_item("completed")))

    async def close_message_segment(self, response: web.StreamResponse) -> None:
        if self.message_opened and not self.message_closed and self.message_text:
            await self._close_message(response)

    async def reopen_message_segment(self, response: web.StreamResponse) -> None:
        self.message_item_id = f"msg_{int(time.time() * 1000)}_{self.next_output_index}"
        self.message_text = ""
        self.message_closed = False
        self.message_opened = False
        self.message_index = None
        await self._open_message(response)

    async def open_cursor_tool_activity(
        self,
        response: web.StreamResponse,
        call_id: str,
        markdown: str,
    ) -> None:
        key = ("cursor_tool", call_id)
        await self._open_reasoning(response, key=key, initial_text=markdown)

    async def append_cursor_tool_activity(
        self,
        response: web.StreamResponse,
        call_id: str,
        markdown: str,
    ) -> None:
        if not markdown:
            return
        key = ("cursor_tool", call_id)
        state = self.reasoning_blocks.get(key)
        if state is None:
            await self.open_cursor_tool_activity(response, call_id, markdown)
            return
        state["text"] = str(state.get("text") or "") + markdown
        await self._emit_reasoning_summary_deltas(response, state, markdown)

    async def close_cursor_tool_activity(
        self,
        response: web.StreamResponse,
        call_id: str,
    ) -> None:
        key = ("cursor_tool", call_id)
        state = self.reasoning_blocks.get(key)
        if state is not None and not state.get("closed"):
            await self._close_reasoning(response, state)

    async def append_cursor_thinking_activity(
        self,
        response: web.StreamResponse,
        delta: str,
    ) -> None:
        if not delta:
            return
        key = ("cursor_thinking", self._cursor_thinking_seq)
        state = self.reasoning_blocks.get(key)
        if state is not None and state.get("closed"):
            self._cursor_thinking_seq += 1
            key = ("cursor_thinking", self._cursor_thinking_seq)
            state = None
        if state is None:
            await self._open_reasoning(
                response,
                key=key,
                initial_text=f"**cursor-agent · thinking**\n\n{delta}",
            )
            return
        state["text"] = str(state.get("text") or "") + delta
        await self._emit_reasoning_summary_deltas(response, state, delta)

    async def close_cursor_thinking_activity(self, response: web.StreamResponse) -> None:
        key = ("cursor_thinking", self._cursor_thinking_seq)
        state = self.reasoning_blocks.get(key)
        if state is not None and not state.get("closed"):
            await self._close_reasoning(response, state)

    async def interrupt_cursor_tool_activities(
        self,
        response: web.StreamResponse,
        message: str,
    ) -> None:
        for key, state in list(self.reasoning_blocks.items()):
            if not isinstance(key, tuple) or key[0] != "cursor_tool":
                continue
            if state.get("closed"):
                continue
            state["text"] = str(state.get("text") or "") + message
            await self._emit_reasoning_summary_deltas(response, state, message)
            await self._close_reasoning(response, state)

    async def _text_delta(self, response: web.StreamResponse, text: str) -> None:
        if not text:
            return
        if self.message_closed:
            await self.reopen_message_segment(response)
        elif not self.message_opened:
            await self._open_message(response)
        self.message_text += text
        await _write_sse(
            response,
            {
                "type": "response.output_text.delta",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "delta": text,
            },
        )

    async def emit_synthetic_function_call(
        self,
        response: web.StreamResponse,
        *,
        name: str,
        arguments: dict[str, Any],
        call_id: str,
        namespace: str | None = None,
        chat_name: str | None = None,
    ) -> None:
        await self.close_cursor_thinking_activity(response)
        await self.close_message_segment(response)
        lookup_name = chat_name or name
        state = await self._open_tool(
            response,
            key=call_id,
            call_id=call_id,
            name=name,
            namespace=namespace,
        )
        state["output_type"] = _responses_output_type_for_tool(lookup_name, self.tool_types)
        state["arguments"] = json.dumps(arguments, separators=(",", ":"))
        await self._close_tool(response, state)

    async def _open_tool(
        self,
        response: web.StreamResponse,
        *,
        key: Any,
        call_id: str,
        name: str,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        if self.message_opened and not self.message_closed:
            await self._close_message(response)
        output_index = self.next_output_index
        self.next_output_index += 1
        output_type = _responses_output_type_for_tool(name, self.tool_types)
        item_id, normalized_call_id = call_id, call_id
        if output_type == "function_call":
            item_id, normalized_call_id = tool_translate.responses_function_call_ids(call_id)
        state: dict[str, Any] = {
            "id": item_id,
            "call_id": normalized_call_id,
            "name": name,
            "namespace": namespace,
            "arguments": "",
            "output_index": output_index,
            "output_type": output_type,
            "closed": False,
        }
        self.tool_calls[key] = state
        item = _stream_tool_added_item(state)
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item,
            },
        )
        return state

    async def _close_tool(
        self,
        response: web.StreamResponse,
        state: dict[str, Any],
        *,
        at_stream_end: bool = False,
    ) -> None:
        if state.get("closed"):
            return
        if not _tool_call_arguments_complete(state, at_stream_end=at_stream_end):
            return
        state["closed"] = True
        if state.get("output_type") == "custom_tool_call":
            state["arguments"] = unwrap_custom_tool_input(state.get("arguments") or "")
            await _write_sse(
                response,
                {
                    "type": "response.custom_tool_call_input.done",
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "input": state["arguments"],
                },
            )
        elif state.get("output_type", "function_call") == "function_call":
            await _write_sse(
                response,
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "arguments": state["arguments"],
                },
            )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": self._tool_item(state, "completed"),
            },
        )

    async def _open_reasoning(
        self,
        response: web.StreamResponse,
        *,
        key: Any,
        initial_text: str = "",
        initial_signature: str = "",
        redacted: bool = False,
        redacted_data: str = "",
    ) -> dict[str, Any]:
        # Reasoning items are emitted before the assistant message/tool calls
        # so we open them eagerly. If a message/tool was already opened we
        # still slot them in at the next available output_index; Codex orders
        # by output_index when reconciling.
        output_index = self.next_output_index
        self.next_output_index += 1
        item_id = f"rs_{int(time.time() * 1000)}_{output_index}"
        state: dict[str, Any] = {
            "id": item_id,
            "output_index": output_index,
            "text": initial_text,
            "signature": initial_signature,
            "redacted": redacted,
            "redacted_data": redacted_data,
            "closed": False,
        }
        self.reasoning_blocks[key] = state
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": {
                    "id": item_id,
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                    "encrypted_content": None,
                },
            },
        )
        if initial_text:
            await self._emit_reasoning_summary_deltas(response, state, initial_text)
        return state

    async def _close_reasoning(self, response: web.StreamResponse, state: dict[str, Any]) -> None:
        state["closed"] = True
        # Emit summary_text.done so renderers can finalize the reasoning bubble.
        await _write_sse(
            response,
            {
                "type": "response.reasoning_summary_text.done",
                "item_id": state["id"],
                "output_index": state["output_index"],
                "summary_index": 0,
                "text": state["text"],
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": self._reasoning_item(state, "completed"),
            },
        )

    def _reasoning_item(self, state: dict[str, Any], status: str) -> dict[str, Any]:
        # Encode the original Anthropic thinking block in encrypted_content so
        # we can roundtrip it back on the next turn. Codex preserves this
        # field verbatim across turns.
        if state.get("redacted"):
            payload = {"type": "redacted_thinking", "data": state.get("redacted_data", "")}
        else:
            payload = {
                "type": "thinking",
                "thinking": state.get("text", ""),
                "signature": state.get("signature", ""),
            }
        encrypted = _encode_thinking_payload(payload)
        # Streamed deltas drive live UI; completed summary must be populated
        # because Desktop replaces the whole reasoning item on item/completed.
        return {
            "id": state["id"],
            "type": "reasoning",
            "status": status,
            "summary": (
                [{"type": "summary_text", "text": state.get("text", "")}]
                if state.get("text") and not state.get("redacted")
                else []
            ),
            "encrypted_content": encrypted,
        }

    def _message_item(self, status: str) -> dict[str, Any]:
        return {
            "id": self.message_item_id,
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": self.message_text, "annotations": []}
            ] if self.message_text else [],
        }

    def _mcp_tool_item(self, state: dict[str, Any], status: str = "completed") -> dict[str, Any]:
        return tool_translate.mcp_function_call_item(
            state["id"],
            state["server"],
            state["tool"],
            state.get("arguments") or "",
            status,
        )

    def _tool_search_item(self, state: dict[str, Any], status: str = "completed") -> dict[str, Any]:
        return tool_translate.tool_search_call_from_raw(
            state["id"],
            state.get("arguments") or "",
            status,
        )

    def _tool_item(self, state: dict[str, Any], status: str) -> dict[str, Any]:
        output_type = state.get("output_type", "function_call")
        if output_type in {"custom_tool_call", "web_search_call"}:
            return _stream_tool_added_item(state, status)
        item: dict[str, Any] = {
            "id": state["id"],
            "type": state.get("output_type", "function_call"),
            "status": status,
            "call_id": state["call_id"],
            "name": state["name"],
            "arguments": state["arguments"],
        }
        if state.get("namespace"):
            item["namespace"] = state["namespace"]
        return item

    def _response(self, status: str, *, final: bool = False) -> dict[str, Any]:
        output: list[dict[str, Any]] = []
        if final:
            collected: list[tuple[int, dict[str, Any]]] = []
            for turn in [*self.completed_turns, self._current_turn_dict()]:
                for state in turn["reasoning_blocks"].values():
                    collected.append((state["output_index"], self._reasoning_item(state, "completed")))
                if (
                    turn["message_opened"]
                    and turn["message_text"]
                    and turn["message_index"] is not None
                    and not turn["message_closed"]
                ):
                    collected.append((turn["message_index"], self._message_item_for_turn(turn, "completed")))
                for state in turn["tool_calls"].values():
                    if mcp_search.parse_mcp_tool_reference(state.get("name") or ""):
                        continue
                    if mcp_search.is_tool_search_call(state.get("name") or ""):
                        continue
                    collected.append((state["output_index"], self._tool_item(state, "completed")))
                for state in turn.get("mcp_tool_calls", {}).values():
                    collected.append((state["output_index"], self._mcp_tool_item(state)))
                for state in turn.get("tool_search_calls", {}).values():
                    collected.append((state["output_index"], self._tool_search_item(state)))
            for output_index, item in self.finished_messages:
                collected.append((output_index, item))
            collected.sort(key=lambda pair: pair[0])
            output = [item for _, item in collected]
        payload = {
            "id": self.response_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": status,
            "model": self.model,
            "output": output,
        }
        if self.usage is not None:
            payload["usage"] = self.usage
        elif final:
            payload["usage"] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        return payload

    def output_items(self) -> list[dict[str, Any]]:
        return self._response("completed", final=True)["output"]

    def _message_item_for_turn(self, turn: dict[str, Any], status: str) -> dict[str, Any]:
        return {
            "id": turn["message_item_id"],
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": turn["message_text"], "annotations": []}
            ] if turn["message_text"] else [],
        }


async def _bridge_agent_events(
    session: CursorBridgeSession,
) -> AsyncIterator[dict[str, Any]]:
    """Buffered + live events from the agent the session owns.

    Stops on end-of-agent or when it has been quiet long enough that no Codex turn
    should keep waiting on it.
    """
    idle_timeout_s = max(30.0, bridge_wait_timeout_ms() / 1000.0)
    while True:
        try:
            event = await session.next_event(timeout_s=idle_timeout_s)
        except TimeoutError:
            return
        if event is None:
            return
        yield event


async def _apply_cursor_stream_event(
    state: ResponsesStreamState,
    response: web.StreamResponse,
    event: dict[str, Any],
) -> None:
    event_type = event.get("type")
    if event_type == "text_delta":
        await state.close_cursor_thinking_activity(response)
        await state.write_chat_delta(
            response,
            {"choices": [{"delta": {"content": event.get("delta") or ""}}]},
        )
        return
    if event_type == "segment_boundary":
        await state.close_cursor_thinking_activity(response)
        await state.close_message_segment(response)
        return
    if event_type == "tool_started":
        await state.close_cursor_thinking_activity(response)
        await state.close_message_segment(response)
        await state.open_cursor_tool_activity(
            response,
            str(event.get("call_id") or ""),
            str(event.get("markdown") or ""),
        )
        return
    if event_type == "tool_completed":
        call_id = str(event.get("call_id") or "")
        await state.append_cursor_tool_activity(
            response,
            call_id,
            str(event.get("markdown") or ""),
        )
        await state.close_cursor_tool_activity(response, call_id)
        return
    if event_type == "thinking_delta":
        await state.append_cursor_thinking_activity(response, str(event.get("delta") or ""))
        return
    if event_type == "thinking_completed":
        await state.close_cursor_thinking_activity(response)
        return
    if event_type == "connection_interrupted":
        await state.interrupt_cursor_tool_activities(
            response,
            str(event.get("message") or ""),
        )
        return
    if event_type == "completed":
        await state.close_message_segment(response)


_THINKING_MAGIC = "anthropic-thinking-v1:"


def _encode_thinking_payload(payload: dict[str, Any]) -> str:
    import base64

    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return _THINKING_MAGIC + base64.urlsafe_b64encode(raw).decode("ascii")


_VERSIONED_BASE_RE = re.compile(r"(?:^|/)v\d+$")


def _join_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    if _VERSIONED_BASE_RE.search(base):
        # Already ends with /v<n> (e.g. /v1, /api/coding/v3) — append
        # the endpoint as-is rather than injecting another /v1/.
        return base + endpoint
    if endpoint == "/messages":
        return base + "/v1/messages"
    return urljoin(base + "/", "v1" + endpoint)


def _route_base(route: ShimModel) -> str:
    base = route.base_url
    if is_opencode_free_route(route):
        return opencode_free_inference_base(base)
    return base


def _openai_headers(
    request_headers: Mapping[str, str],
    route: ShimModel,
    *,
    accept: str | None = None,
) -> dict[str, str]:
    headers = openai_upstream_headers(
        request_headers,
        api_key=route.api_key or None,
        extra_headers=route.extra_headers,
        accept=accept,
    )
    if not is_opencode_free_route(route):
        return headers
    signal = "codex-shim"
    for name in ("session-id", "thread-id"):
        for key, value in request_headers.items():
            if key.lower() == name and str(value).strip():
                signal = str(value).strip()
                break
        else:
            continue
        break
    return apply_opencode_free_client_headers(headers, session_signal=signal)


def _anthropic_headers(
    request_headers: Mapping[str, str],
    route: ShimModel,
    *,
    accept: str | None = None,
) -> dict[str, str]:
    return anthropic_upstream_headers(
        request_headers,
        api_key=route.api_key or None,
        extra_headers=route.extra_headers,
        accept=accept,
    )


def _anthropic_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    parts = [
        str(block.get("text") or "")
        for block in (payload.get("content") or [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "".join(parts)


def _sse_response() -> web.StreamResponse:
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    return response


def _stream_log_enabled() -> bool:
    return os.environ.get("CODEX_SHIM_STREAM_LOG", "").lower() in {"1", "true", "yes", "on"}


def _log_stream_event(payload: dict[str, Any]) -> None:
    if not _stream_log_enabled():
        return
    event_type = payload.get("type", "?")
    detail = ""
    if event_type == "response.output_item.added":
        item = payload.get("item") or {}
        extra = item.get("name") or ""
        if not extra and item.get("type") == "function_call" and item.get("namespace"):
            extra = f"{item.get('namespace')}/{item.get('name')}"
        detail = f" item={item.get('type')} name={extra}"
    elif event_type == "response.output_item.done":
        item = payload.get("item") or {}
        extra = item.get("name") or ""
        if not extra and item.get("type") == "function_call" and item.get("namespace"):
            extra = f"{item.get('namespace')}/{item.get('name')}"
        elif not extra:
            extra = (item.get("action") or {}).get("query", "")
        detail = f" item={item.get('type')} name={extra}"
    elif event_type == "response.reasoning_summary_text.delta":
        detail = f" len={len(payload.get('delta') or '')}"
    print(f"[sse] {event_type}{detail}", flush=True)


async def _write_sse(response: web.StreamResponse, payload: dict[str, Any]) -> None:
    _log_stream_event(payload)
    await _net_write_sse(response, payload)


async def _write_ws_json(ws: web.WebSocketResponse, payload: dict[str, Any]) -> None:
    _log_stream_event(payload)
    await ws.send_str(json.dumps(payload, separators=(",", ":")))


async def _write_compaction_v2_ws(
    ws: web.WebSocketResponse,
    response_slug: str,
    compaction_item: dict[str, Any],
    usage: dict[str, Any] | None,
) -> None:
    response_id = f"resp_compact_{int(time.time() * 1000)}"
    completed_response: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "status": "completed",
        "model": response_slug,
        "output": [compaction_item],
    }
    if usage is not None:
        completed_response["usage"] = usage
    await _write_ws_json(
        ws,
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": compaction_item,
        },
    )
    await _write_ws_json(
        ws,
        {
            "type": "response.completed",
            "response": completed_response,
        },
    )


async def _ws_error_from_http_response(ws: web.WebSocketResponse, response: web.StreamResponse | web.Response) -> None:
    text = ""
    if isinstance(response, web.Response):
        text = response.text or ""
    code, message = parse_upstream_error(text, response.status)
    await _write_ws_error(ws, response.status, code, message, upstream=True)


async def _stream_compaction_v2_sse(
    request: web.Request,
    response_slug: str,
    compaction_item: dict[str, Any],
    usage: dict[str, Any] | None,
) -> web.StreamResponse:
    response = _sse_response()
    await response.prepare(request)
    response_id = f"resp_compact_{int(time.time() * 1000)}"
    completed_response: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "status": "completed",
        "model": response_slug,
        "output": [compaction_item],
    }
    if usage is not None:
        completed_response["usage"] = usage
    try:
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": compaction_item,
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.completed",
                "response": completed_response,
            },
        )
        await response.write(b"data: [DONE]\n\n")
    except ClientDisconnected:
        pass
    try:
        await response.write_eof()
    except Exception:
        pass
    return response


async def _pump_client_websocket(
    ws: web.WebSocketResponse,
    inbox: asyncio.Queue[Any],
    passthrough: Any,
) -> None:
    """Read the client socket while a relay is in progress.

    ``response.create`` is the only frame the shim interprets (model rewrite,
    lane selection, relay). Every other JSON object is copied to the active
    upstream lane unchanged, so new Codex frame types do not need a shim allowlist.
    """
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    payload = None
                if isinstance(payload, dict) and payload.get("type") != "response.create":
                    session = passthrough()
                    forwarded = False
                    if session is not None:
                        forwarded = await session.forward_client_frame(msg.data, payload.get("type"))
                    if forwarded:
                        print(f"[ws] forwarded frame type={payload.get('type')!r}", flush=True)
                        continue
            await inbox.put(msg)
            if msg.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING, WSMsgType.ERROR}:
                break
    finally:
        await inbox.put(None)


async def _write_ws_error(
    ws: web.WebSocketResponse,
    status: int,
    code: str,
    message: str,
    *,
    upstream: bool = False,
) -> None:
    if not upstream:
        message = shim_error_message(message)
    await _write_ws_json(
        ws,
        {
            "type": "error",
            "status": status,
            "error": {
                "type": code,
                "code": code,
                "message": message,
            },
        },
    )


async def _relay_sse_response_to_ws(
    upstream,
    request: web.Request,
    ws: web.WebSocketResponse,
    *,
    response_model_override: str | None = None,
    collector: ChatgptPassthroughResponseCollector | None = None,
    upstream_forward_headers: dict[str, str] | None = None,
    emit_failed_on_unmapped_error: bool = True,
) -> None:
    _ = upstream_forward_headers

    async def _emit(event: dict[str, Any]) -> None:
        await _write_ws_json(ws, event)

    emitter = WsRelayEmitter(
        _emit,
        model=response_model_override or "chatgpt",
        emit_failed_on_unmapped_error=emit_failed_on_unmapped_error,
    )
    async for line in _sse_lines(upstream, request):
        if line == "[DONE]":
            break
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            await _write_ws_error(ws, 502, "upstream_protocol_error", "upstream emitted non-JSON SSE data")
            continue
        if collector is not None:
            collector.record(event)
        if response_model_override:
            _rewrite_response_model(event, response_model_override)
        if isinstance(event, dict):
            emitter.observe(event)
        if event.get("type") == "response.completed":
            response_obj = event.get("response")
            usage = response_obj.get("usage") if isinstance(response_obj, dict) else None
            observe_upstream_response(
                "chatgpt-passthrough-ws",
                upstream,
                usage=usage if isinstance(usage, dict) else None,
            )
        await _write_ws_json(ws, event)
    if not emitter.saw_terminal:
        print(
            "[ws] upstream SSE ended before a terminal event; closing client websocket",
            flush=True,
        )
        if not getattr(ws, "closed", False):
            await ws.close()


async def _write_anthropic_sse(response: web.StreamResponse, event: str, payload: dict[str, Any]) -> None:
    await _net_write_anthropic_sse(response, event, payload)


def _passthrough_trace_enabled() -> bool:
    return os.environ.get("CODEX_SHIM_PASSTHROUGH_TRACE", "").lower() in {"1", "true", "yes", "on"}


def _shim_io_log_enabled() -> bool:
    return shim_io_log_enabled()


def _input_has_compaction_trigger(input_items: Any) -> bool:
    if not isinstance(input_items, list):
        return False
    return any(isinstance(item, dict) and item.get("type") == "compaction_trigger" for item in input_items)


def _summarize_input_items(input_items: Any, *, tail: int = 6) -> tuple[int, list[str]]:
    if not isinstance(input_items, list):
        return 0, []
    summary: list[str] = []
    for item in input_items[-tail:]:
        if not isinstance(item, dict):
            summary.append("?")
            continue
        item_type = str(item.get("type") or item.get("role") or "?")
        extra = ""
        if item_type == "function_call":
            extra = f"({item.get('name', '?')})"
        elif item_type == "function_call_output":
            extra = f"(call_id={str(item.get('call_id', ''))[:24]})"
        elif item_type == "web_search_call":
            action = item.get("action") or {}
            extra = f"(query={str(action.get('query', ''))[:40]})"
        elif item_type == "mcp_tool_call":
            extra = f"({item.get('server', '?')}/{item.get('tool', '?')})"
        elif item_type == "message":
            role = item.get("role")
            if role:
                extra = f"(role={role})"
        elif item_type == "agent_message":
            author = str(item.get("author") or "")
            recipient = str(item.get("recipient") or "")
            extra = f"(from={author} to={recipient})" if author or recipient else "(self)"
        summary.append(f"{item_type}{extra}")
    return len(input_items), summary


def _request_transport_closed(request: web.Request) -> bool:
    transport = request.transport
    return transport is None or transport.is_closing()


def _log_client_request(
    endpoint: str,
    body: dict[str, Any],
    *,
    transport: str = "http",
    thread_id: str | None = None,
) -> None:
    try:
        tools = body.get("tools") or []
        names = []
        for tool in tools[:80]:
            if isinstance(tool, dict):
                name = tool.get("name") or (tool.get("function") or {}).get("name") or tool.get("type")
                if name:
                    names.append(str(name))
        tail = 12 if _input_has_compaction_trigger(body.get("input")) else 6
        input_count, input_summary = _summarize_input_items(body.get("input"), tail=tail)
        cache_suffix = format_prompt_cache_req_suffix(body)
        print(
            f"[req] {endpoint} transport={transport} model={body.get('model')!r} stream={body.get('stream')!r} "
            f"previous_response_id={body.get('previous_response_id')!r} "
            f"tools={len(tools)} ({names[:8]}) "
            f"input={input_count} ({input_summary})"
            f"{cache_suffix}"
            f"{f' thread_id={thread_id}' if thread_id else ''}",
            flush=True,
        )
    except Exception as exc:
        print(f"[req] failed to log: {exc}", flush=True)


def _log_client_response(
    surface: str,
    status: int,
    *,
    detail: str | None = None,
    code: str | None = None,
) -> None:
    parts = [f"[resp] {surface} status={status}"]
    if code:
        parts.append(f"code={code!r}")
    if detail:
        parts.append(f"detail={detail[:500]!r}")
    print(" ".join(parts), flush=True)


def _log_upstream_status(
    surface: str,
    url: str,
    status: int,
    *,
    message: str | None = None,
) -> None:
    line = f"[upstream] {surface} url={url} status={status}"
    if message:
        line += f" {message[:500]}"
    print(line, flush=True)


def _log_upstream_response_from_http(
    surface: str,
    route_slug: str,
    response: web.StreamResponse | web.Response | None,
) -> None:
    if response is None:
        _log_upstream_status(surface, route_slug, 0, message="no response")
        return
    text = response.text if isinstance(response, web.Response) else ""
    _, message = parse_upstream_error(text, response.status)
    _log_upstream_status(surface, route_slug, response.status, message=message)
    _log_upstream_io_detail(
        surface=surface,
        phase="response",
        url=route_slug,
        status=response.status,
        response_text=text,
    )


def _log_upstream_io_detail(
    *,
    surface: str,
    phase: str,
    url: str,
    forwarded: dict[str, Any] | None = None,
    status: int | None = None,
    response_text: str | None = None,
) -> None:
    if not _shim_io_log_enabled():
        return
    payload: dict[str, Any] = {"surface": surface, "phase": phase, "url": url}
    if forwarded is not None:
        input_items = forwarded.get("input")
        input_types = _summarize_compaction_input_items(input_items)
        payload.update(
            {
                "model": forwarded.get("model"),
                "stream": forwarded.get("stream"),
                "input_item_count": len(input_items) if isinstance(input_items, list) else 0,
                "input_item_types": input_types,
                "instructions_chars": len(str(forwarded.get("instructions") or "")),
                "max_output_tokens": forwarded.get("max_output_tokens"),
            }
        )
    if status is not None:
        payload["status"] = status
    if response_text is not None:
        payload["response_text"] = response_text[:2000]
    print(f"[io] {json.dumps(payload, separators=(',', ':'), default=str)}", flush=True)


def _log_chatgpt_passthrough_trace(
    request: web.Request,
    forwarded: dict[str, Any],
    upstream_headers: dict[str, str],
    *,
    phase: str,
) -> None:
    if not _passthrough_trace_enabled():
        return
    trace_headers = {}
    for key in request.headers:
        lowered = key.lower()
        if lowered in {
            "session_id",
            "chatgpt-account-id",
            "authorization",
            "openai-beta",
            "originator",
            "accept-encoding",
        } or lowered.startswith("x-codex-"):
            value = request.headers.get(key, "")
            if lowered == "authorization":
                value = "<redacted>"
            trace_headers[key] = value
    input_items = forwarded.get("input")
    input_count = len(input_items) if isinstance(input_items, list) else 1 if input_items else 0
    reasoning = forwarded.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    print(
        "[chatgpt-trace] "
        f"phase={phase} "
        f"previous_response_id={forwarded.get('previous_response_id')!r} "
        f"input_items={input_count} "
        f"reasoning_effort={effort!r} "
        f"client_headers={json.dumps(trace_headers, separators=(',', ':'))} "
        f"upstream_header_keys={sorted(upstream_headers)}",
        flush=True,
    )


def _log_compaction_upstream_trace(
    *,
    phase: str,
    url: str,
    forwarded: dict[str, Any],
    status: int | None = None,
    response_text: str | None = None,
) -> None:
    _log_upstream_io_detail(
        surface="compaction",
        phase=phase,
        url=url,
        forwarded=forwarded,
        status=status,
        response_text=response_text,
    )
    if status is not None:
        _, message = parse_upstream_error(response_text or "", status)
        _log_upstream_status("compaction", url, status, message=message)


def _log_incoming_request(endpoint: str, body: dict[str, Any]) -> None:
    _log_client_request(endpoint, body)


def _anthropic_stream_to_chat_chunk(event: dict[str, Any], model: str) -> dict[str, Any]:
    content = ""
    if event.get("type") == "content_block_delta":
        delta = event.get("delta") or {}
        if delta.get("type") == "text_delta":
            content = delta.get("text", "")
    return {"object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}


def _compact_request_body(body: dict[str, Any], upstream_model: str) -> dict[str, Any]:
    instructions = body.get("instructions") or _default_compact_instructions()
    return {
        "model": upstream_model,
        "instructions": instructions,
        "input": body.get("input") or [],
        "max_output_tokens": body.get("max_output_tokens") or body.get("max_tokens") or 4096,
        "stream": False,
    }


def _default_compact_instructions() -> str:
    return (
        "Compact the conversation into a concise state handoff for the next Codex turn. "
        "Preserve the active task, user requirements, important file paths, commands already run, "
        "tool results, decisions, blockers, and the latest state. Omit filler and repeated text."
    )


async def _as_compact_response(response: web.StreamResponse, model: str) -> web.Response:
    if not isinstance(response, web.Response) or response.status >= 400:
        return response
    try:
        payload = json.loads(response.text or "{}")
    except json.JSONDecodeError:
        return response
    output = payload.get("output") if isinstance(payload, dict) else None
    summary = compaction_summary_from_output(output)
    compacted = compact_response_payload(model, summary, payload.get("usage") if isinstance(payload, dict) else None)
    return web.json_response(compacted)


def _compaction_orchestrator_error_response(
    slug: str,
    exc: CompactionOrchestratorError,
) -> web.Response:
    status = 502
    code = "compaction_failed"
    if exc.error_response is not None:
        status = getattr(exc.error_response, "status", 502)
        text = getattr(exc.error_response, "text", "") or ""
        parsed_code, _ = parse_upstream_error(text, status)
        if parsed_code:
            code = parsed_code
    return web.json_response(
        _responses_error_payload(slug, code, str(exc)),
        status=status,
    )


def _responses_error_payload(model: str, code: str, message: str) -> dict[str, Any]:
    return {
        "id": f"resp_{int(time.time() * 1000)}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "failed",
        "model": model,
        "output": [],
        "error": {"code": code, "message": message},
    }


async def _stream_responses_upstream_error(
    request: web.Request,
    client_slug: str,
    upstream,
    *,
    slug: str | None = None,
) -> web.StreamResponse:
    text = await upstream.text()
    status = upstream.status
    upstream.release()
    return await _stream_responses_error_from_body(request, client_slug, status, text, slug=slug)


async def _stream_responses_error_from_http_response(
    request: web.Request,
    client_slug: str,
    error_response: web.Response,
    *,
    slug: str | None = None,
) -> web.StreamResponse:
    return await _stream_responses_error_from_body(
        request,
        client_slug,
        error_response.status,
        error_response.text or "",
        slug=slug,
    )


async def _stream_responses_error_from_body(
    request: web.Request,
    client_slug: str,
    status: int,
    text: str,
    *,
    slug: str | None = None,
) -> web.StreamResponse:
    code, message = parse_upstream_error(text, status)
    if slug:
        print(f"[err] upstream {slug} returned {status}: {message[:500]}", flush=True)
    response = _sse_response()
    await response.prepare(request)
    state = ResponsesStreamState(client_slug)
    await state.start(response)
    await state.fail(response, message, code=code)
    try:
        await response.write_eof()
    except Exception:
        pass
    return response


def _upstream_text_response(
    status: int,
    text: str,
    *,
    content_type: str,
    upstream_headers: Mapping[str, str] | None = None,
    client_surface: str | None = None,
) -> web.Response:
    if status >= 400:
        code, message = parse_upstream_error(text, status)
        _log_client_response(client_surface or "downstream", status, detail=message, code=code)
    response = web.Response(status=status, text=text, content_type=content_type)
    if upstream_headers:
        apply_upstream_headers_to_response(response, upstream_headers)
    return response


async def _anthropic_error_response(upstream) -> web.Response:
    observe_upstream_response("upstream-error:anthropic", upstream)
    text = await upstream.text()
    message = text
    error_type = "api_error"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or message)
            error_type = str(err.get("type") or error_type)
        elif payload.get("message"):
            message = str(payload["message"])
    status_type = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
    }.get(upstream.status)
    if status_type:
        error_type = status_type
    body = {
        "type": "error",
        "error": {"type": error_type, "message": message},
    }
    request_id = upstream.headers.get("request-id") or upstream.headers.get("x-request-id")
    if request_id:
        body["request_id"] = request_id
    upstream_response_headers = upstream_headers_from_response(upstream)
    upstream.release()
    response = web.json_response(body, status=upstream.status)
    apply_upstream_headers_to_response(response, upstream_response_headers)
    return response


def _missing_api_key_message(route: ShimModel) -> str:
    env_name = route.raw.get("api_key_env") or route.raw.get("apiKeyEnv")
    if env_name:
        return f"Model {route.slug} has no API key. Set {env_name} or add api_key/apiKey for this model."
    return f"Model {route.slug} has no API key. Add api_key/apiKey or api_key_env/apiKeyEnv for this model."


def _normalize_roles(messages: list[dict]) -> list[dict]:
    result = []
    for message in messages:
        if isinstance(message, dict):
            message = dict(message)
            if message.get("role") == "developer":
                message["role"] = "system"
        result.append(message)
    return result


def _dump_debug_request(slug: str, url: str, body: dict[str, Any]) -> None:
    """Best-effort dump of the last forwarded request body for debugging.

    Writes ``.codex-shim/last_request.json`` next to the rest of the runtime
    state (catalog, pid, log). Failures are silently swallowed — this is a
    debug aid, not a code path the request should depend on.
    """
    try:
        dump_path = DEBUG_DIR / "last_request.json"
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"slug": slug, "url": url, "body": body}
        full = json.dumps(payload, indent=2, default=str)
        if len(full) > 2_000_000:
            messages = body.get("messages") or []
            summary = {
                "slug": slug,
                "url": url,
                "_truncated": True,
                "_full_size": len(full),
                "message_count": len(messages),
                "tool_count": len(body.get("tools") or []),
                "last_3_messages": messages[-3:],
            }
            dump_path.write_text(json.dumps(summary, indent=2, default=str))
        else:
            dump_path.write_text(full)
    except OSError as exc:
        print(f"[debug] dump failed: {exc}", flush=True)


def _current_managed_model() -> str | None:
    """Return the first ``model = "..."`` value from ~/.codex/config.toml."""
    if not CODEX_CONFIG_PATH.exists():
        return None
    try:
        text = CODEX_CONFIG_PATH.read_text()
    except OSError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("model = "):
            return stripped.split("=", 1)[1].strip().strip('"')
    return None


_MODEL_LINE_RE = re.compile(r'(?m)^(\s*model\s*=\s*")[^"]*(")')


def _set_active_model(slug: str, display_name: str | None = None) -> None:
    """Rewrite the active model in ~/.codex/config.toml."""
    if not CODEX_CONFIG_PATH.exists():
        return
    try:
        text = CODEX_CONFIG_PATH.read_text()
    except OSError:
        return
    text = _MODEL_LINE_RE.sub(rf'\g<1>{slug}\g<2>', text, count=1)
    try:
        CODEX_CONFIG_PATH.write_text(text)
    except OSError as exc:
        print(f"[switch] failed to write {CODEX_CONFIG_PATH}: {exc}", flush=True)
        return
    label = display_name or slug
    print(f"[switch] set active model to {slug} ({label})", flush=True)


def _restart_codex_app() -> None:
    """Quit and relaunch Codex Desktop in a background thread (non-blocking).

    Cross-platform: ``taskkill`` + ``Codex.exe`` on Windows, ``osascript`` +
    ``open -a Codex`` on macOS. Linux has no Codex Desktop build today, so
    the branch is a no-op there.
    """
    import os as _os
    import subprocess as _subprocess
    import threading as _threading
    import time as _time

    def _do_restart() -> None:
        try:
            if _os.name == "nt":
                _subprocess.run(
                    ["taskkill", "/IM", "Codex.exe", "/F"],
                    check=False,
                    stdout=_subprocess.DEVNULL,
                    stderr=_subprocess.DEVNULL,
                )
                _time.sleep(1.5)
                local_appdata = _os.environ.get("LOCALAPPDATA", "")
                codex_exe = Path(local_appdata) / "Programs" / "Codex" / "Codex.exe"
                if codex_exe.exists():
                    _subprocess.Popen([str(codex_exe)])
                else:
                    _subprocess.Popen(["Codex.exe"], shell=True)
            elif sys.platform == "darwin":
                quit_script = 'tell application "Codex" to if it is running then quit'
                _subprocess.run(
                    ["osascript", "-e", quit_script],
                    check=False,
                    stdout=_subprocess.DEVNULL,
                    stderr=_subprocess.DEVNULL,
                )
                _time.sleep(1.5)
                _subprocess.Popen(["open", "-a", "Codex"])
        except OSError:
            pass

    _threading.Thread(target=_do_restart, daemon=True).start()


def _picker_html(picker_token: str) -> str:
    token_json = json.dumps(picker_token).replace("<", "\\u003c")
    html = '''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Codex Shim - Model Picker</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0d1117; color: #c9d1d9;
    display: flex; justify-content: center; align-items: center;
    min-height: 100vh; padding: 20px;
  }
  .container { max-width: 500px; width: 100%; }
  h1 { font-size: 24px; margin-bottom: 8px; color: #f0f6fc; }
  .subtitle { color: #8b949e; margin-bottom: 24px; font-size: 14px; }
  .model-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 8px;
    padding: 16px; margin-bottom: 12px; cursor: pointer;
    transition: all 0.15s ease; display: flex; align-items: center;
    justify-content: space-between;
  }
  .model-card:hover { border-color: #58a6ff; background: #1c2333; }
  .model-card.active { border-color: #3fb950; background: #1a2e1a; }
  .model-info { flex: 1; }
  .model-name { font-size: 16px; font-weight: 600; color: #f0f6fc; }
  .model-provider { font-size: 12px; color: #8b949e; margin-top: 4px; }
  .model-badge {
    font-size: 11px; padding: 2px 8px; border-radius: 12px;
    font-weight: 600; text-transform: uppercase;
  }
  .badge-active { background: #1a4d2e; color: #3fb950; }
  .badge-switch { background: #1c2333; color: #58a6ff; }
  .status { text-align: center; margin-top: 16px; font-size: 14px; min-height: 20px; }
  .status.ok { color: #3fb950; }
  .status.err { color: #f85149; }
  .status.loading { color: #d29922; }
  .restart-note { color: #8b949e; font-size: 12px; text-align: center; margin-top: 8px; }
  .opt { display: flex; align-items: center; justify-content: center; gap: 8px; margin-top: 12px; }
  .opt label { font-size: 13px; color: #8b949e; cursor: pointer; }
  .opt input { cursor: pointer; }
</style>
</head>
<body>
<div class="container">
  <h1>Model Picker</h1>
  <p class="subtitle">Choose the active model for Codex Desktop</p>
  <div id="models"><div class="status loading">Loading models...</div></div>
  <div class="opt">
    <input type="checkbox" id="autoRestart" checked>
    <label for="autoRestart">Auto-restart Codex after switching</label>
  </div>
  <div id="status" class="status"></div>
  <p class="restart-note">Codex needs to restart to use the new model</p>
</div>
<script>
const PICKER_TOKEN = @@TOKEN_JSON@@;
async function loadModels() {
  const res = await fetch('/api/models');
  const models = await res.json();
  const container = document.getElementById('models');
  container.innerHTML = '';
  models.forEach(m => {
    const card = document.createElement('div');
    card.className = 'model-card' + (m.active ? ' active' : '');
    const info = document.createElement('div');
    info.className = 'model-info';
    const name = document.createElement('div');
    name.className = 'model-name';
    name.textContent = m.display_name;
    const prov = document.createElement('div');
    prov.className = 'model-provider';
    prov.textContent = m.provider + ' \u00b7 ' + m.slug;
    info.appendChild(name);
    info.appendChild(prov);
    const badge = document.createElement('span');
    badge.className = 'model-badge ' + (m.active ? 'badge-active' : 'badge-switch');
    badge.textContent = m.active ? 'Active' : 'Switch';
    card.appendChild(info);
    card.appendChild(badge);
    if (!m.active) {
      card.onclick = () => switchModel(m.slug);
    }
    container.appendChild(card);
  });
}
async function switchModel(slug) {
  const status = document.getElementById('status');
  const restart = document.getElementById('autoRestart').checked;
  status.className = 'status loading';
  status.textContent = 'Switching to ' + slug + '...';
  try {
    const res = await fetch('/api/switch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', '@@PICKER_HEADER@@': PICKER_TOKEN},
      body: JSON.stringify({slug, restart_codex: restart})
    });
    const data = await res.json();
    if (data.ok) {
      status.className = 'status ok';
      status.textContent = 'Switched to ' + slug + (restart ? ' \u2014 Codex restarting...' : '');
      setTimeout(loadModels, 1000);
    } else {
      status.className = 'status err';
      status.textContent = data.error || 'Failed';
    }
  } catch(e) {
    status.className = 'status err';
    status.textContent = 'Error: ' + e.message;
  }
}
loadModels();
</script>
</body>
</html>'''
    return (
        html.replace("@@TOKEN_JSON@@", token_json, 1)
        .replace("@@PICKER_HEADER@@", PICKER_TOKEN_HEADER, 1)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    from .nous_auth import refresh_nous_oauth_on_startup

    refresh_nous_oauth_on_startup()
    shim = ShimServer(args.settings, host=args.host)
    web.run_app(
        shim.app(),
        host=args.host,
        port=args.port,
        handle_signals=True,
        handler_cancellation=True,
        shutdown_timeout=5.0,
    )


if __name__ == "__main__":
    main()
