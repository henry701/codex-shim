"""Quota waits that are long enough to abort, with a thinking note for Codex.

A usage-limit response is not a completed assistant turn. The shim writes a
reasoning summary so Desktop shows it as thinking, then either sleeps (the
reset is within the abort threshold) or stops the request without
``response.completed`` so the user can switch models.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass

from .errors import parse_reset_phrase_seconds, parse_resets_in_seconds
from .sse import write_sse

DEFAULT_QUOTA_ABORT_AFTER = 5 * 3600.0

QuotaThinkingFn = Callable[["QuotaNotice"], Awaitable[None]]
_quota_thinking: ContextVar[QuotaThinkingFn | None] = ContextVar(
    "codex_shim_quota_thinking",
    default=None,
)


@dataclass(frozen=True)
class QuotaNotice:
    wait_seconds: float
    abort_after: float
    abort: bool
    upstream_message: str


class QuotaWaitAborted(Exception):
    """The upstream quota reset is longer than the configured abort threshold."""

    def __init__(self, notice: QuotaNotice) -> None:
        self.notice = notice
        super().__init__(quota_thinking_text(notice))


def quota_wait_seconds(
    *,
    retry_after: float | None = None,
    body: str | None = None,
) -> float | None:
    """Longest delay advertised by Retry-After, resets_in_seconds, or the error text."""
    values: list[float] = []
    if retry_after is not None and retry_after > 0:
        values.append(float(retry_after))
    resets = parse_resets_in_seconds(body)
    if resets is not None and resets > 0:
        values.append(float(resets))
    phrase = parse_reset_phrase_seconds(body)
    if phrase is not None and phrase > 0:
        values.append(float(phrase))
    if not values:
        return None
    return max(values)


def quota_should_abort(wait_seconds: float, abort_after: float) -> bool:
    return wait_seconds > max(0.0, abort_after)


def format_delay(seconds: float) -> str:
    remaining = max(0, int(round(seconds)))
    days, rest = divmod(remaining, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes and not days:
        parts.append(f"{minutes}m")
    if secs and not days and not hours:
        parts.append(f"{secs}s")
    return " ".join(parts) or "0s"


def quota_thinking_text(notice: QuotaNotice) -> str:
    detail = (notice.upstream_message or "Upstream usage limit reached.").strip()
    if not detail.startswith("[codex-shim]"):
        detail = f"[codex-shim] {detail}"
    wait = format_delay(notice.wait_seconds)
    limit = format_delay(notice.abort_after)
    if notice.abort:
        action = (
            f"Reset is in {wait}, longer than {limit}, so this request was stopped. "
            "Switch models or try again after the reset."
        )
    else:
        action = (
            f"Reset is in {wait}, within {limit}, so this request will wait and then retry."
        )
    return f"{detail}\n{action}"


def set_quota_thinking(handler: QuotaThinkingFn | None):
    return _quota_thinking.set(handler)


def reset_quota_thinking(token) -> None:
    _quota_thinking.reset(token)


async def notify_quota_thinking(notice: QuotaNotice) -> None:
    handler = _quota_thinking.get()
    if handler is None:
        return
    await handler(notice)


async def write_quota_abort_stream(response, *, model: str, notice: QuotaNotice) -> None:
    """Open a Responses stream, write the thinking note, and do not complete the turn."""
    created = int(time.time())
    await write_sse(
        response,
        {
            "type": "response.created",
            "response": {
                "id": f"resp_quota_{created}",
                "object": "response",
                "created_at": created,
                "status": "in_progress",
                "model": model,
                "output": [],
            },
        },
    )
    await emit_quota_thinking(response, {}, notice)


async def emit_quota_thinking(response, state: dict, notice: QuotaNotice) -> None:
    """Append a reasoning summary. Close the item only when the request is aborting."""
    text = quota_thinking_text(notice)
    if not state.get("opened"):
        state["id"] = f"rs_quota_{int(time.time() * 1000)}"
        state["output_index"] = int(state.get("output_index") or 0)
        state["text"] = ""
        state["opened"] = True
        await write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": state["output_index"],
                "item": {
                    "id": state["id"],
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                    "encrypted_content": None,
                },
            },
        )
    delta = text if not state["text"] else f"\n{text}"
    state["text"] += delta
    await write_sse(
        response,
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": state["id"],
            "output_index": state["output_index"],
            "summary_index": 0,
            "delta": delta,
        },
    )
    if not notice.abort or state.get("closed"):
        return
    state["closed"] = True
    await write_sse(
        response,
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": state["id"],
            "output_index": state["output_index"],
            "summary_index": 0,
            "text": state["text"],
        },
    )
    await write_sse(
        response,
        {
            "type": "response.output_item.done",
            "output_index": state["output_index"],
            "item": {
                "id": state["id"],
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": state["text"]}],
            },
        },
    )
