"""Responses API input preparation: cache expansion and orphan tool repair.

**Expansion** replays ``previous_response_id`` deltas from the session cache and
strips the field before upstream HTTP (or WS after a new connect / prev_id error).

**Orphan synthesis** runs when expanding or on stateless surfaces. It is skipped for
native ChatGPT Codex WS deltas (reused connection + ``previous_response_id``) because
the upstream connection already holds the prior tool call.
"""

from __future__ import annotations

import copy
import re
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from .tool_translate import (
    apply_function_call_ids,
    responses_function_call_ids,
    strip_function_call_output_item_id,
)

if TYPE_CHECKING:
    from .compaction.input_audit import CompactionSanitizationAudit

UNKNOWN_FUNCTION_TOOL_NAME = "unknown_tool"
UNKNOWN_CUSTOM_TOOL_NAME = "unknown_custom_tool"
STALE_TOOL_OUTPUT_MESSAGE = (
    "This tool output is old and no longer available. "
    "Do not assume a previous result is still valid; continue without it or retry the tool if still needed."
)

_TOOL_CALL_ITEM_TYPES = frozenset({"function_call", "custom_tool_call"})
_TOOL_OUTPUT_ITEM_TYPES = frozenset({"function_call_output", "custom_tool_call_output"})
# Hex item ids (no hyphens) are server-minted. rustponsesapi looks them up in
# persisted storage, which store=false cannot do. 32 hex is a UUID without
# hyphens (fc_ec30...); 40+ hex is the longer response id.
_PERSISTED_ITEM_ID = re.compile(r"^[a-z][a-z0-9]*_[0-9a-f]{32,}$")
_TOOL_CALL_ID_PREFIX = {"function_call": "fc", "custom_tool_call": "ctc"}


class ConversationCache(Protocol):
    def get(self, session_key: str, previous_response_id: str) -> list[Any] | None: ...

    def latest(self, session_key: str, *, thread_id: str | None = None) -> list[Any] | None: ...


def responses_input_items(input_value: Any) -> list[Any]:
    if isinstance(input_value, list):
        return copy.deepcopy(input_value)
    if input_value is None:
        return []
    return [{"type": "message", "role": "user", "content": copy.deepcopy(input_value)}]


def _tool_item_call_id(item: dict[str, Any]) -> str | None:
    call_id = item.get("call_id")
    if isinstance(call_id, str) and call_id:
        return call_id
    return None


def _synthetic_tool_call_item(
    call_id: str,
    *,
    output_type: str,
    name: str | None = None,
) -> dict[str, Any]:
    if output_type == "custom_tool_call_output":
        return {
            "type": "custom_tool_call",
            "call_id": call_id,
            "name": name or UNKNOWN_CUSTOM_TOOL_NAME,
            "input": "",
        }
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name or UNKNOWN_FUNCTION_TOOL_NAME,
        "arguments": "{}",
    }


def synthesize_orphan_tool_calls(
    input_items: list[Any],
    *,
    name_resolver: Callable[[str], str | None] | None = None,
) -> tuple[list[Any], list[str]]:
    """Insert synthetic tool calls before orphan tool outputs in Responses input.

    Bridge results arrive detached from the ``function_call`` the shim emitted on an
    earlier, early-completed stream. ``name_resolver`` recovers the real tool name so
    the model does not see the result attributed to a placeholder.
    """
    if not input_items:
        return [], []

    from .compaction.input_audit import compaction_input_item_ref

    warnings: list[str] = []
    seen_call_ids: set[str] = set()
    for raw in input_items:
        if not isinstance(raw, dict):
            continue
        if raw.get("type") in _TOOL_CALL_ITEM_TYPES:
            call_id = _tool_item_call_id(raw)
            if call_id:
                seen_call_ids.add(call_id)

    repaired: list[Any] = []
    for index, raw in enumerate(input_items):
        if not isinstance(raw, dict):
            repaired.append(raw)
            continue
        item_type = raw.get("type")
        if item_type in _TOOL_CALL_ITEM_TYPES:
            call_id = _tool_item_call_id(raw)
            if call_id:
                seen_call_ids.add(call_id)
            repaired.append(raw)
            continue
        if item_type in _TOOL_OUTPUT_ITEM_TYPES:
            call_id = _tool_item_call_id(raw)
            if call_id and call_id not in seen_call_ids:
                resolved = name_resolver(call_id) if name_resolver else None
                synth = _synthetic_tool_call_item(
                    call_id, output_type=item_type, name=resolved
                )
                repaired.append(copy.deepcopy(synth))
                seen_call_ids.add(call_id)
                ref = compaction_input_item_ref(index, raw)
                warnings.append(
                    f"synthesized {synth.get('type')} before orphan {ref.label()} "
                    f"(name={synth.get('name')!r})"
                )
            repaired.append(raw)
            continue
        repaired.append(raw)

    return repaired, warnings


def _synthetic_tool_output_item(call_id: str, *, call_type: str) -> dict[str, Any]:
    if call_type == "custom_tool_call":
        return {
            "type": "custom_tool_call_output",
            "call_id": call_id,
            "output": STALE_TOOL_OUTPUT_MESSAGE,
        }
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": STALE_TOOL_OUTPUT_MESSAGE,
    }


def align_responses_tool_call_ids(input_items: list[Any]) -> list[Any]:
    """Canonicalize tool ``call_id``s so calls and outputs still pair after expand.

    Cache snapshots from other providers (bare UUIDs) are prepended *after*
    ChatGPT passthrough sanitization. Rewrite them here so pairing/stubs see the
    same ``call_*`` ids the Responses API uses. Do not treat a provider switch as
    a compaction retry.
    """
    aligned: list[Any] = []
    for raw in input_items:
        if not isinstance(raw, dict):
            aligned.append(raw)
            continue
        item_type = raw.get("type")
        if item_type == "function_call":
            aligned.append(apply_function_call_ids(raw))
            continue
        if item_type in _TOOL_OUTPUT_ITEM_TYPES:
            aligned.append(strip_function_call_output_item_id(raw))
            continue
        if item_type == "custom_tool_call":
            item = dict(raw)
            raw_call = item.get("call_id")
            if isinstance(raw_call, str) and raw_call.strip():
                _, call_id = responses_function_call_ids(raw_call)
                item["call_id"] = call_id
            aligned.append(item)
            continue
        aligned.append(raw)
    return aligned


def synthesize_missing_tool_outputs(
    input_items: list[Any],
) -> tuple[list[Any], list[str]]:
    """Insert a stale-output stub after function calls that have no result.

    ChatGPT Responses rejects ``input`` that contains a ``function_call`` without a
    matching ``function_call_output``. Stub instead of dropping the call so the
    model can continue; keep the real output when ids can be aligned.
    """
    if not input_items:
        return [], []

    answered: set[str] = set()
    for raw in input_items:
        if not isinstance(raw, dict) or raw.get("type") not in _TOOL_OUTPUT_ITEM_TYPES:
            continue
        call_id = _tool_item_call_id(raw)
        if call_id:
            answered.add(call_id)

    warnings: list[str] = []
    repaired: list[Any] = []
    for raw in input_items:
        repaired.append(raw)
        if not isinstance(raw, dict) or raw.get("type") not in _TOOL_CALL_ITEM_TYPES:
            continue
        call_id = _tool_item_call_id(raw)
        if not call_id or call_id in answered:
            continue
        synth = _synthetic_tool_output_item(call_id, call_type=str(raw.get("type") or ""))
        repaired.append(synth)
        answered.add(call_id)
        warnings.append(
            f"synthesized {synth.get('type')} for unanswered {raw.get('type')} "
            f"call_id={call_id!r} (tool output old/unavailable)"
        )
    return repaired, warnings


def _drop_replayed_compaction_triggers(cached: list[Any]) -> list[Any]:
    """Drop ``compaction_trigger`` items from replayed cached history.

    The trigger is a consumed request marker, not conversation state. Old
    snapshots stored it mid-list (cache input + stored outputs after it), and
    replaying such a history puts a non-final trigger into the upstream
    conversation — every later append then 400s with ``The 'compaction_trigger'
    item must be the final input item``.
    """
    kept: list[Any] = []
    dropped = 0
    for item in cached:
        if isinstance(item, dict) and item.get("type") == "compaction_trigger":
            dropped += 1
            continue
        kept.append(item)
    if dropped:
        print(
            f"[warn] responses-input: dropped {dropped} replayed compaction_trigger "
            "item(s); the upstream requires the trigger to be final",
            flush=True,
        )
    return kept


def expand_cached_responses_input(
    *,
    cache: ConversationCache | None,
    session_key: str,
    previous_response_id: Any,
    delta_input: list[Any],
    expand_enabled: bool,
    context: str,
    thread_id: str | None = None,
) -> list[Any]:
    if not expand_enabled or cache is None:
        return delta_input
    if not isinstance(previous_response_id, str) or not previous_response_id:
        return delta_input

    from .compaction.input_audit import summarize_compaction_input_items
    from .compaction.logging import log_compaction_cache_expansion

    _, delta_summary = summarize_compaction_input_items(delta_input, tail=6)
    cached = cache.get(session_key, previous_response_id)
    if cached is None:
        # Thread-scoped: a subagent shares the parent's session key, and the
        # session-wide latest snapshot is often the other thread's history.
        cached = cache.latest(session_key, thread_id=thread_id)
        if cached is None:
            if context == "compaction":
                log_compaction_cache_expansion(
                    context=context,
                    session_key=session_key,
                    previous_response_id=previous_response_id,
                    cached_items=None,
                    delta_items=len(delta_input),
                    total_items=None,
                    delta_summary=delta_summary,
                )
            else:
                print(
                    f"[chatgpt-cache] {context} MISS session={session_key} "
                    f"previous_response_id={previous_response_id} delta_items={len(delta_input)} "
                    f"thread={thread_id}",
                    flush=True,
                )
            return delta_input
        print(
            f"[chatgpt-cache] {context} MISS-FALLBACK session={session_key} "
            f"previous_response_id={previous_response_id} latest_items={len(cached)} "
            f"delta_items={len(delta_input)} thread={thread_id}",
            flush=True,
        )

    cached_items = _drop_replayed_compaction_triggers(copy.deepcopy(cached))
    expanded = [*cached_items, *copy.deepcopy(delta_input)]
    if context == "compaction":
        log_compaction_cache_expansion(
            context=context,
            session_key=session_key,
            previous_response_id=previous_response_id,
            cached_items=len(cached),
            delta_items=len(delta_input),
            total_items=len(expanded),
            delta_summary=delta_summary,
        )
    else:
        print(
            f"[chatgpt-cache] {context} HIT session={session_key} "
            f"previous_response_id={previous_response_id} cached={len(cached)} "
            f"delta={len(delta_input)} total={len(expanded)}",
            flush=True,
        )
    return expanded


def is_persisted_response_item_id(value: Any) -> bool:
    return isinstance(value, str) and _PERSISTED_ITEM_ID.fullmatch(value) is not None


def clear_persisted_lookup_ids(items: list[Any], *, drop_all: bool = False) -> tuple[list[Any], int]:
    """Drop or replace ids that rustponsesapi would resolve from storage.

    ``drop_all`` is for a stateless replay: ``previous_response_id`` is removed
    and the full history is inlined, so every supplied id is a lookup. Tool
    calls keep a fresh ``fc_``/``ctc_`` id so Lite still accepts the item.
    ``call_id`` is unchanged. Every other item keeps its body and loses the id.
    """
    cleared = 0
    output: list[Any] = []
    for raw in items:
        if not isinstance(raw, dict):
            output.append(raw)
            continue
        item_id = raw.get("id")
        if not isinstance(item_id, str) or not item_id:
            output.append(raw)
            continue
        if not drop_all and not is_persisted_response_item_id(item_id):
            output.append(raw)
            continue
        item = dict(raw)
        prefix = _TOOL_CALL_ID_PREFIX.get(str(item.get("type") or ""))
        if prefix:
            item["id"] = f"{prefix}_{uuid.uuid4()}"
        else:
            item.pop("id", None)
        cleared += 1
        output.append(item)
    return output, cleared


def relocate_terminal_compaction_trigger(items: list[Any]) -> list[Any]:
    """Enforce the upstream contract: a live trigger must be the final item.

    Orphan synthesis can append items after a client-sent trailing trigger;
    move the last trigger back to the end (stale earlier ones are dropped).
    """
    trigger_indexes = [
        index
        for index, item in enumerate(items)
        if isinstance(item, dict) and item.get("type") == "compaction_trigger"
    ]
    if not trigger_indexes or trigger_indexes[-1] == len(items) - 1:
        return items
    last_trigger = items[trigger_indexes[-1]]
    stale = set(trigger_indexes)
    kept = [item for index, item in enumerate(items) if index not in stale]
    return [*kept, last_trigger]


def prepare_responses_input_items(
    *,
    cache: ConversationCache | None,
    session_key: str,
    previous_response_id: Any,
    input_items: list[Any],
    expand_enabled: bool,
    context: str,
    orphan_synthesis: bool = True,
    name_resolver: Callable[[str], str | None] | None = None,
    thread_id: str | None = None,
) -> tuple[list[Any], list[str]]:
    expanded = expand_cached_responses_input(
        cache=cache,
        session_key=session_key,
        previous_response_id=previous_response_id,
        delta_input=input_items,
        expand_enabled=expand_enabled,
        context=context,
        thread_id=thread_id,
    )
    aligned = align_responses_tool_call_ids(expanded)
    warnings: list[str] = []
    if orphan_synthesis:
        aligned, warnings = synthesize_orphan_tool_calls(aligned, name_resolver=name_resolver)
        aligned, extra = synthesize_missing_tool_outputs(aligned)
        warnings = [*warnings, *extra]
    aligned = relocate_terminal_compaction_trigger(aligned)
    stateless_replay = expand_enabled and isinstance(previous_response_id, str) and bool(previous_response_id)
    cleared_items, cleared = clear_persisted_lookup_ids(aligned, drop_all=stateless_replay)
    if cleared:
        kind = "replayed" if stateless_replay else "persisted"
        warnings.append(
            f"cleared {cleared} {kind} item id(s); rustponsesapi cannot look them up"
        )
    return cleared_items, warnings


def _log_pipeline_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        if warning:
            print(f"[warn] responses-input: {warning}", flush=True)


def apply_responses_input_pipeline_to_body(
    body: dict[str, Any],
    *,
    cache: ConversationCache | None,
    session_key: str,
    expand_enabled: bool,
    context: str,
    strip_previous_response_id: bool = False,
    orphan_synthesis: bool = True,
    name_resolver: Callable[[str], str | None] | None = None,
    thread_id: str | None = None,
    log_warnings: bool = True,
) -> dict[str, Any]:
    prepared = dict(body)
    raw_input = prepared.get("input")
    if isinstance(raw_input, list):
        repaired, warnings = prepare_responses_input_items(
            cache=cache,
            session_key=session_key,
            previous_response_id=prepared.get("previous_response_id"),
            input_items=responses_input_items(raw_input),
            expand_enabled=expand_enabled,
            context=context,
            orphan_synthesis=orphan_synthesis,
            name_resolver=name_resolver,
            thread_id=thread_id,
        )
        if log_warnings:
            _log_pipeline_warnings(warnings)
        prepared["input"] = repaired
    if strip_previous_response_id:
        prepared.pop("previous_response_id", None)
    return prepared


def sanitize_compaction_input_with_pipeline(
    input_items: list[Any],
) -> tuple[list[Any], list[str], CompactionSanitizationAudit]:
    from .compaction.input_audit import CompactionSanitizationAudit

    audit = CompactionSanitizationAudit(incoming_items=len(input_items))
    if not input_items:
        audit.outgoing_items = 0
        return [], [], audit

    repaired, warnings = synthesize_orphan_tool_calls(input_items)
    repaired, extra = synthesize_missing_tool_outputs(repaired)
    warnings = [*warnings, *extra]
    audit.outgoing_items = len(repaired)
    audit.synthesized = warnings
    return repaired, audit.warning_lines(), audit
