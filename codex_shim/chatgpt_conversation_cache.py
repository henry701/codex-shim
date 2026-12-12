from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_MAX_PATH_SEGMENT_LEN = 200
_CACHE_VERSION = 1
_MAX_CACHED_RESPONSES_PER_SESSION = 4096
_DEFAULT_MAX_CACHE_BYTES = 512 * 1024 * 1024
_DEFAULT_MAX_MEMORY_ENTRIES = 1024
_BYTE_SUFFIX_MULTIPLIERS = {"k": 1024, "m": 1024**2, "g": 1024**3}

_UNSAFE_SEGMENT = re.compile(r"[^\w.\-]+")
_UNSCOPED_SESSION_KEY = "_unscoped"
# ``thread_id`` is written ahead of ``items`` so the owner is readable from the
# file head without parsing a multi-MB snapshot.
_THREAD_HEAD_BYTES = 4096
_THREAD_HEAD = re.compile(r'^\{"version":\d+,"thread_id":("(?:[^"\\]|\\.)*")')
_unscoped_warned = False


def _header_ci(headers: Mapping[str, str], *names: str) -> str | None:
    wanted = {name.lower() for name in names}
    for name in names:
        raw = headers.get(name)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    for key, value in headers.items():
        if key.lower() in wanted and isinstance(value, str) and value.strip():
            return value.strip()
    return None


def session_key_from_headers(
    headers: Mapping[str, str],
    *,
    fallback_key: str | None = None,
) -> str:
    global _unscoped_warned
    raw = _header_ci(headers, "session-id", "session_id", "thread-id", "thread_id")
    if raw:
        return sanitize_path_segment(raw)
    if isinstance(fallback_key, str) and fallback_key.strip():
        return sanitize_path_segment(fallback_key.strip())
    if not _unscoped_warned:
        _unscoped_warned = True
        print(
            "[chatgpt-cache] request missing session-id and thread-id; using _unscoped partition",
            flush=True,
        )
    return _UNSCOPED_SESSION_KEY


def thread_id_from_headers(headers: Mapping[str, str]) -> str | None:
    """Codex Desktop thread id for subagent isolation.

    Prefer explicit ``thread-id`` / ``thread_id``, then
    ``x-codex-turn-metadata.thread_id``, then the thread portion of
    ``x-codex-window-id`` (``<thread>:<window>``).
    Parent and spawned reviewer threads share ``session_id`` but have distinct
    ``thread_id`` values — callers that must not cross subagent boundaries
    should use this, not ``session_key_from_headers``.
    """
    raw = _header_ci(headers, "thread-id", "thread_id")
    if raw:
        return raw
    meta_raw = _header_ci(headers, "x-codex-turn-metadata")
    if meta_raw:
        try:
            meta = json.loads(meta_raw)
        except json.JSONDecodeError:
            meta = None
        if isinstance(meta, dict):
            thread_id = meta.get("thread_id")
            if isinstance(thread_id, str) and thread_id.strip():
                return thread_id.strip()
    window = _header_ci(headers, "x-codex-window-id")
    if window:
        return window.split(":", 1)[0]
    return None


@dataclass(frozen=True)
class CacheScope:
    """Where a turn snapshot lives (``session_key``) and which Codex thread owns it."""

    session_key: str
    thread_id: str | None


def cache_scope_from_headers(
    headers: Mapping[str, str],
    *,
    fallback_key: str | None = None,
) -> CacheScope:
    return CacheScope(
        session_key=session_key_from_headers(headers, fallback_key=fallback_key),
        thread_id=thread_id_from_headers(headers),
    )


def sanitize_path_segment(value: str) -> str:
    cleaned = value.replace("/", "_").replace("\\", "_").replace("..", "_")
    cleaned = _UNSAFE_SEGMENT.sub("_", cleaned).strip("._")
    if len(cleaned) > _MAX_PATH_SEGMENT_LEN:
        digest = hashlib.sha256(value.encode()).hexdigest()[:16]
        cleaned = f"{cleaned[:_MAX_PATH_SEGMENT_LEN - 17]}_{digest}"
    if not cleaned:
        return hashlib.sha256(value.encode()).hexdigest()[:32]
    return cleaned


def sanitize_response_filename(response_id: str) -> str:
    return f"{sanitize_path_segment(response_id)}.json"


def parse_cache_byte_limit(raw: str) -> int | None:
    value = raw.strip()
    if not value:
        return None
    lower = value.lower()
    for suffix, multiplier in _BYTE_SUFFIX_MULTIPLIERS.items():
        if lower.endswith(suffix):
            return int(float(lower[:-1]) * multiplier)
    return int(value)


def max_cache_bytes() -> int:
    raw = os.environ.get("CODEX_SHIM_CHATGPT_CACHE_MAX_BYTES", "").strip()
    if not raw:
        return _DEFAULT_MAX_CACHE_BYTES
    parsed = parse_cache_byte_limit(raw)
    return parsed if parsed is not None and parsed > 0 else _DEFAULT_MAX_CACHE_BYTES


def configured_max_memory_entries() -> int:
    raw = os.environ.get("CODEX_SHIM_CHATGPT_CACHE_MAX_MEMORY_ENTRIES", "").strip()
    if not raw:
        return _DEFAULT_MAX_MEMORY_ENTRIES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_MAX_MEMORY_ENTRIES
    return parsed if parsed > 0 else _DEFAULT_MAX_MEMORY_ENTRIES


class ChatgptConversationCache:
    """Session conversation snapshots: RAM LRU + disk LRU with an incremental index.

    Callers see ``get`` / ``put`` / ``aput``. Disk I/O stays on the caller thread;
    the event loop is fine once eviction is O(1) instead of a full tree walk.
    """

    def __init__(
        self,
        root: Path,
        *,
        max_memory_entries: int | None = None,
        max_responses_per_session: int | None = None,
    ) -> None:
        self.root = root.expanduser()
        self._max_memory_entries = (
            max_memory_entries if max_memory_entries is not None else configured_max_memory_entries()
        )
        self._max_responses_per_session = (
            max_responses_per_session
            if max_responses_per_session is not None
            else _MAX_CACHED_RESPONSES_PER_SESSION
        )
        self._memory: OrderedDict[tuple[str, str], list[Any]] = OrderedDict()
        self._disk: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._disk_bytes = 0
        self._session_counts: dict[str, int] = {}
        # Codex thread that produced each snapshot. Parent and subagent threads
        # share one session key, so a lineage fallback must filter by thread.
        # Absent key = not yet known (indexed from disk); read lazily.
        self._threads: dict[tuple[str, str], str | None] = {}
        self._index_loaded = False
        self._lock = threading.RLock()

    def get(self, session_key: str, response_id: str) -> list[Any] | None:
        if not response_id:
            return None
        key = (session_key, response_id)
        with self._lock:
            cached = self._memory.get(key)
            if cached is not None:
                self._touch_locked(key)
                return copy.deepcopy(cached)
        path = self._entry_path(session_key, response_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        items = payload.get("items")
        if not isinstance(items, list) or not items:
            return None
        with self._lock:
            self._ensure_index_locked()
            if key not in self._disk:
                try:
                    self._note_disk_locked(key, path.stat().st_size)
                except OSError:
                    pass
            self._remember_locked(key, items)
            self._touch_locked(key)
            return copy.deepcopy(items)

    def put(
        self,
        session_key: str,
        response_id: str,
        items: list[Any],
        *,
        terminal: bool = True,
        thread_id: str | None = None,
    ) -> None:
        if not response_id or not items:
            return
        key = (session_key, response_id)
        with self._lock:
            self._threads[key] = thread_id
            self._remember_locked(key, items)
            if not terminal:
                return
            self._ensure_index_locked()
        size = self._atomic_write(self._entry_path(session_key, response_id), items, thread_id=thread_id)
        with self._lock:
            self._note_disk_locked(key, size)
            self._evict_locked()

    def latest(self, session_key: str, *, thread_id: str | None = None) -> list[Any] | None:
        """Most recently stored snapshot for this session, or None.

        With ``thread_id`` only snapshots stored by that Codex thread qualify.
        Parent and spawned subagent threads share the session key; an unscoped
        fallback hands one thread the other's conversation.

        Check in-memory entries first (ordered by recency, including fresh
        partial snapshots after ``response.interrupt``) before older disk-only
        snapshots so a recent partial turn is never shadowed by a stale disk entry.
        """
        if not session_key:
            return None
        with self._lock:
            self._ensure_index_locked()
            memory_keys = [key for key in reversed(self._memory) if key[0] == session_key]
            seen = set(memory_keys)
            disk_keys = [
                key for key in reversed(self._disk) if key[0] == session_key and key not in seen
            ]
        for key in memory_keys:
            if thread_id is None or self._thread_of(key) == thread_id:
                with self._lock:
                    cached = self._memory.get(key)
                    if cached is not None:
                        return copy.deepcopy(cached)
        for key in disk_keys:
            if thread_id is None or self._thread_of(key) == thread_id:
                return self.get(*key)
        return None

    def _thread_of(self, key: tuple[str, str]) -> str | None:
        with self._lock:
            if key in self._threads:
                return self._threads[key]
        thread_id: str | None = None
        try:
            with self._entry_path(*key).open("rb") as handle:
                head = handle.read(_THREAD_HEAD_BYTES).decode("utf-8", errors="replace")
        except OSError:
            head = ""
        match = _THREAD_HEAD.match(head)
        if match:
            raw = json.loads(match.group(1))
            if isinstance(raw, str) and raw:
                thread_id = raw
        with self._lock:
            if key in self._disk or key in self._memory:
                self._threads[key] = thread_id
        return thread_id

    def prune_until(self, max_bytes: int) -> dict[str, int]:
        limit = max(0, int(max_bytes))
        with self._lock:
            self._ensure_index_locked()
            while self._disk_bytes > limit and self._disk:
                victim = next(iter(self._disk))
                self._drop_disk_locked(victim)
            return {
                "session_dirs": len(self._session_counts),
                "file_count": len(self._disk),
                "total_bytes": self._disk_bytes,
                "max_bytes": max_cache_bytes(),
                "read_cache_entries": len(self._memory),
            }

    async def aput(
        self,
        session_key: str,
        response_id: str,
        items: list[Any],
        *,
        terminal: bool = True,
    ) -> None:
        self.put(session_key, response_id, items, terminal=terminal)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._ensure_index_locked()
            return {
                "session_dirs": len(self._session_counts),
                "file_count": len(self._disk),
                "total_bytes": self._disk_bytes,
                "max_bytes": max_cache_bytes(),
                "read_cache_entries": len(self._memory),
            }

    def _entry_path(self, session_key: str, response_id: str) -> Path:
        session_dir = sanitize_path_segment(session_key)
        return self.root / session_dir / sanitize_response_filename(response_id)

    def _remember_locked(self, key: tuple[str, str], items: list[Any]) -> None:
        self._memory[key] = copy.deepcopy(items)
        self._memory.move_to_end(key)
        while len(self._memory) > self._max_memory_entries:
            evicted, _ = self._memory.popitem(last=False)
            if evicted not in self._disk:
                self._threads.pop(evicted, None)

    def _touch_locked(self, key: tuple[str, str]) -> None:
        if key in self._memory:
            self._memory.move_to_end(key)
        if key in self._disk:
            self._disk.move_to_end(key)

    def _ensure_index_locked(self) -> None:
        if self._index_loaded:
            return
        self._disk.clear()
        self._disk_bytes = 0
        self._session_counts.clear()
        if self.root.is_dir():
            entries: list[tuple[float, tuple[str, str], int]] = []
            for session_dir in self.root.iterdir():
                if not session_dir.is_dir():
                    continue
                session_key = session_dir.name
                for path in session_dir.glob("*.json"):
                    if not path.is_file():
                        continue
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    response_id = self._response_id_from_filename(path.name)
                    entries.append((stat.st_mtime, (session_key, response_id), stat.st_size))
            entries.sort(key=lambda item: item[0])
            for _, key, size in entries:
                self._disk[key] = size
                self._disk_bytes += size
                self._session_counts[key[0]] = self._session_counts.get(key[0], 0) + 1
        self._index_loaded = True

    def _atomic_write(self, path: Path, items: list[Any], *, thread_id: str | None) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload: dict[str, Any] = {"version": _CACHE_VERSION}
        if thread_id:
            payload["thread_id"] = thread_id
        payload["items"] = copy.deepcopy(items)
        data = json.dumps(payload, separators=(",", ":"))
        tmp.write_text(data)
        os.replace(tmp, path)
        return path.stat().st_size

    def _note_disk_locked(self, key: tuple[str, str], size: int) -> None:
        old = self._disk.pop(key, None)
        if old is not None:
            self._disk_bytes -= old
        else:
            self._session_counts[key[0]] = self._session_counts.get(key[0], 0) + 1
        self._disk[key] = size
        self._disk.move_to_end(key)
        self._disk_bytes += size

    def _evict_locked(self) -> None:
        for session_key, count in list(self._session_counts.items()):
            while count > self._max_responses_per_session:
                victim = next((key for key in self._disk if key[0] == session_key), None)
                if victim is None:
                    break
                self._drop_disk_locked(victim)
                count = self._session_counts.get(session_key, 0)
        limit = max_cache_bytes()
        while self._disk_bytes > limit and self._disk:
            victim = next(iter(self._disk))
            self._drop_disk_locked(victim)

    def _drop_disk_locked(self, key: tuple[str, str]) -> None:
        size = self._disk.pop(key, 0)
        self._disk_bytes = max(0, self._disk_bytes - size)
        self._memory.pop(key, None)
        self._threads.pop(key, None)
        remaining = self._session_counts.get(key[0], 0) - 1
        if remaining <= 0:
            self._session_counts.pop(key[0], None)
        else:
            self._session_counts[key[0]] = remaining
        try:
            self._entry_path(*key).unlink()
        except OSError:
            pass

    @staticmethod
    def _response_id_from_filename(name: str) -> str:
        if name.endswith(".json"):
            return name[: -len(".json")]
        return name
