# Changelog

All notable changes to this project will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/),
and this project does not yet follow semantic versioning (pre-1.0).

## Unreleased

### Fixed

- OpenCode Go is discovered with the other providers (`ocgo-*` from live
  `GET /models`). The same model id on Zen pay-as-you-go and Go subscription
  is two catalog routes. Saved `ocgo-*` rows are no longer required and, when
  present, hide the discovered slug. Go chat requests send
  `x-opencode-session`. A Go id that ends in `-free` is not treated as Zen free.

- ChatGPT passthrough (Astra 6.3 / 6.2) is now maximally transparent so new
  upstream inference features and endpoints pass through without shim
  interference:
  - Preserved WebSocket prewarm frames (`generate: false`) instead of stripping
    `generate` on WS (HTTP still strips it, since HTTP `/codex/responses` 400s
    on it) and stopped injecting `stream: true` when the client omitted it.
  - Stopped unconditionally overwriting `parallel_tool_calls` and
    `reasoning.context`; Lite defaults are only filled when the client sent
    `X-OpenAI-Internal-Codex-Responses-Lite` and omitted those fields.
  - Preserved newer/extra `OpenAI-Beta` header tokens on HTTP passthrough
    (only rewriting `responses_websockets=` to `responses=`) and stopped
    injecting `OpenAI-Beta` onto non-`/responses` endpoints.
  - Added a transparent catch-all proxy on `/v1/{tail:.+}` (HTTP + WebSocket)
    to `chatgpt.com/backend-api/codex/{tail}` so new endpoints such as
    `alpha/history/v2`, `alpha/notes/v2/*`, and `realtime/*` never 404.
  - Skipped input-pipeline rewriting on native WS deltas over reused upstream
    lanes and preserved native OpenAI `fc_*` / `call_*` function call IDs.
  - Fixed `catalog_context` so it never crushes extended `max_context_window`
    (872k × 0.9 = 784.8k instead of 244.8k), never inflates upstream
    `truncation_policy` limits (10k → 64k), keeps `auto_compact_token_limit`
    computed from the modified context window, and honors `apply_to_tiers: []`.
  - Avoided synchronous blocking `/models` HTTP fetches on hot-path
    `is_chatgpt_passthrough_slug` / `chatgpt_upstream_model` routing lookups by
    checking local cache first.
  - Raised WebSocket `max_msg_size` from aiohttp's 4 MiB default to 64 MiB on
    client and upstream WS sockets so large Astra contexts and multimodal frames
    never hit `1009 Message Too Big`.
  - Recognized `response.cancelled` as a terminal event on WS and SSE relays,
    wired env retry policy into `chatgpt_edge`, and enriched `[chatgpt-proxy]`
    logs with query keys, sizes, content-types, elapsed ms, and error previews.
  - Added coalesced OAuth token refresh on HTTP/WS 401 across all ChatGPT
    passthrough surfaces (WS connect, HTTP `/v1/responses`, `/v1/alpha/search`,
    `/v1/images/*`, and `/v1/{tail:.+}`) so concurrent threads self-heal with a
    single refresh when a JWT expires mid-session; deduplicated ChatGPT auth
    loading, SSE relay loops, WS HTTP-fallback blocks, and header builders.
  - Hardened concurrent multi-thread, subagent (`agent_message`), and Dot
    traffic: stopped unscoped HTTP/title requests from broadcast-invalidating
    unrelated active WS chains; reconnected fresh WebSockets when an idle
    reused lane hits `Cannot write to closing transport` instead of degrading
    to HTTP SSE (preserving `response.interrupt`); accepted underscore
    `session_id`/`thread_id` headers and `prompt_cache_key` cache fallback;
    raised per-session cache caps (1024 → 4096 disk, 256 → 1024 RAM) and
    preferred fresher in-memory partials in `latest()`; ignored benign late
    `response.interrupt`/`response.cancel` frames on closed lanes without
    emitting synthetic 400 errors.

  - Upgraded stale `version` headers alongside `User-Agent`/`originator` when
    a cached Codex `app-server-daemon` or bundled CLI lags `/usr/bin/codex`,
    preventing `model_not_in_accessible_catalog` on `gpt-6.3-astra`.
  - Enforced strict CI quality gates in `.github/workflows/ci.yml`: added a
    parallel `dry` job running `jscpd@4` with `.jscpd.json` (`<= 1.0%`
    duplication, `minLines: 8`, `minTokens: 60`), kept `--cov-fail-under=95`
    (`-m "not integration"`), and removed top remaining clones across
    `server.py` and `discover.py` (0.68% duplication, 95.03% coverage).

- OpenCode Go usage-limit responses (`GoUsageLimitError`, `Retry-After`)
  were capped at 1 hour and retried forever, so Codex sat on "thinking"
  across a multi-day reset. The shim now writes a `[codex-shim]` reasoning
  summary and, when the advertised wait is longer than
  `CODEX_SHIM_QUOTA_ABORT_AFTER` (default 5 hours), stops the request
  without `response.completed`. Shorter resets still sleep and retry.

- The OpenCode "Codex Shim" provider failed on OpenCode 2.4.5 with
  `AI.Error.Authentication: Missing auth credential: apiKey`, because the
  Responses package now requires an `apiKey` the plugin never set. The plugin
  sends its `apiKey` option or the dummy `shim-local` (the shim ignores it).

- The OpenCode "Codex Shim" provider capped every model's output at 8192.
  The output limit is now the model's own `max_output_tokens` from the picker
  row, else from the Desktop catalog entry, else the shared
  `DEFAULT_OUTPUT_LIMIT` (32768), never more than the context. The constant
  lives in `integrations/opencode-plugin-kit/`. The local llama plugin does
  not use it as an output cap; its output limit is the served context.

### Changed

- Live llama routes do not get a default output limit. The shim leaves
  `max_output_tokens` unset unless the settings row sets one. The OpenCode
  local plugin sets the output limit to the served context.

- Catalog publish does not send an inference request before listing a model.
  OpenCode Go, Zen, OpenRouter, NVIDIA, and Nous listings are `GET /models`,
  models.dev, or `opencode models`. A one-token Go chat probe is opt-in:
  `discover.probe_inference: true` or `CODEX_SHIM_CATALOG_PROBE=1`.
  `opencode-go refresh` writes every listed id as chat unless `--probe` is
  passed. Local server checks stay `GET /health`, `/v1/models`, and `/props`.

- Local llama.cpp routes are live. The shim probes `local_servers.endpoints`
  (default `http://127.0.0.1:28000/v1` and `:28100/v1`) and lists a route only
  while its `/health` passes, with the model id from `/v1/models`, the served
  context from `/props` `default_generation_settings.n_ctx` (falling back to
  `meta.n_ctx`, not `n_ctx_train`) and reasoning efforts from `/props`
  `chat_template_caps`. Explicit local rows are hidden while their server is
  down instead of staying listed with stale metadata. Probes use a 0.5s timeout
  and a 10s cache, run in parallel, and are re-applied on every model-list
  read, so `/v1/models` follows a server start or stop within seconds; `serve`
  republishes the Desktop catalog when the live set changes (every 30s by
  default). Routes discovered with efforts forward the selected
  `reasoning.effort` as Chat Completions `reasoning_effort`.

- `integrations/opencode-local-llama/`: an OpenCode V2 plugin with the same
  live behavior for OpenCode's own `local` provider (listed only while a
  llama-server is up; context and reasoning variants from `/props`; endpoints
  from `local_servers` in `models.json`). Tested against the same recorded
  llama-server fixtures as the Python suite.

- `integrations/opencode-codex-shim/`: the OpenCode V2 "Codex Shim" provider
  plugin now lives in this repo with tests (mocked `fetch` and catalog file,
  fake timers for the 60s refresh) and an `install.sh` that builds and
  installs it. `integrations/opencode-plugin-kit/` holds the types, helpers
  and refresh loop it shares with `opencode-local-llama`.

- The ChatGPT passthrough catalog is built from live sources only. The
  hardcoded `FALLBACK_CHATGPT_PASSTHROUGH_SLUGS` list (gpt-6-astra …
  gpt-5.2, codex-auto-review) is gone: model rows come from the ChatGPT
  backend `/models` listing, then the persisted `models_cache.json` /
  previously published Desktop catalog when the listing is briefly down.
  A boot where every source fails now serves only the passthrough route
  default (`codex-gpt-5-5`, with a warning) instead of stale hardcoded
  rows; the next `/models` refresh fills the rest in. Tests that drove
  non-default passthrough slugs now seed the models cache the way the
  live listing would.

- Free-tier smoke tests no longer hardcode model slugs.
  `scripts/smoke_opencode_free.sh` auto-picks a free model live from
  models.dev (`opencode` provider, `cost.input == 0`, not deprecated,
  preferring fast/flash slugs) and errors with a manual-SMOKE_MODEL hint
  when models.dev is unreachable — the old defaults
  (`oc-free-ling-3-0-flash-fin-free`, `oc-free-muse-spark-1-3-contributor-free`)
  had both left the catalog. The net-surfaces `muse` surface (Muse Spark is
  gone) now runs the same auto-picked free model, or `SMOKE_MUSE_MODEL`.

### Added

- OpenCode Zen free-tier client fingerprint for `oc-free-*` routes. Since
  2026-10-14 the free tier 403s any request that is not the v2 OpenCode CLI:
  exact User-Agent, v2 headers, and `/inference/v1` instead of `/zen/v1`.
  The shim now presents that identity: the UA is rewritten to
  `opencode/latest/<version>/cli` where the version follows `opencode
  --version` on PATH (identity-cached like the codex probe, so upgrades
  re-probe; override with `CODEX_SHIM_OPENCODE_FREE_CLIENT_VERSION`;
  fallback floor `2.0.26`), v1 headers such as `x-opencode-request` are
  dropped, a deterministic `ses_` session id is derived from the Codex
  session/thread id, base URLs move `/zen` → `/inference`, and the verbatim
  OpenCode `read` / `shell` tool definitions are offered alongside Codex's
  tools so the gate's tool comparison passes. The version probe is warmed in
  a thread at serve startup so the serve loop never blocks on it.

- Net invariant lint (`lint/net_invariants.py`, `lint/rules/*.yml`) so
  retry/throttle cannot grow a `ping_fn`, `DownstreamPinger` stays
  sleep-then-ping, `time.sleep` / `urlopen` / `request_urllib` /
  `throttle_sleep_sync` cannot land in `async def` on the serve path, and
  `loop.run_until_complete` is forbidden there. CI runs
  the checker and Ruff (`ASYNC` + unused-code). Live smoke:
  `scripts/smoke_net_surfaces.sh` (chatgpt, opencode, nvidia, openrouter,
  muse, zai). HTTP/WS 429 backoff is per request / per connection.
  Smoke `codex exec` overrides `mcp_servers={}` so a pong turn does not
  spawn the operator's full MCP suite (`scripts/codex_exec_smoke.sh`).

- Removed the unused DuckDuckGo `_perform_web_search` helper (it called
  blocking `urlopen` and `run_until_complete` on a running loop, and nothing
  invoked it). Hosted `web_search` translation in `translate.py` is unchanged.
  Removed the shadowed `codex_shim/compaction.py` file that the
  `compaction/` package already replaced.

### Fixed

- Codex subagent history no longer leaks into the parent thread. A subagent
  shares its parent's session key, and when a subagent message interrupted
  the parent's in-flight response (`response.incomplete`, never cached), the
  parent's next request missed the turn cache and MISS-FALLBACK replayed the
  newest snapshot in the session, the subagent's, as the parent's history.
  Snapshots now record their Codex thread and the fallback only reuses
  snapshots from the requesting thread; untagged pre-existing cache files are
  never used for it.

- Interrupted chains now hit the turn cache instead of falling back. Responses
  that end without completing (interrupted, incomplete, failed after output)
  are cached in memory only, tagged with session and thread and bounded by
  the existing in-memory limit, so a continuation replays the parent's history
  plus the partial output (with synthesized outputs for unanswered tool
  calls). Completed responses are still the only ones flushed to disk or
  advancing the native upstream chain. All streaming paths share one
  turn-cache store helper.

- ChatGPT passthrough turns 400'd with ``The 'compaction_trigger' item must be
  the final input item`` after a compact-v2 turn. The conversation cache
  stored the compact request's ``compaction_trigger`` with the turn's output
  items after it, so any later stateless expansion replayed the history with a
  mid-list trigger — poisoning the upstream conversation so every subsequent
  native append on that connection 400'd (lcs-new-age parent thread, twice).
  Three layers now hold the upstream invariant: cached history replay drops
  ``compaction_trigger`` items (consumed request markers, not conversation
  state — also heals the already-poisoned on-disk snapshots), a live
  client-sent trailing trigger is relocated back to the final position if
  orphan synthesis appends after it, and the turn cache no longer stores
  triggers at all. Also broke a latent import cycle
  (``responses_input_pipeline`` ↔ ``compaction``) that made
  ``tests/test_responses_input_pipeline.py`` uncollectable in isolation.

- Multi-agent conversations stalled after sub-agent handoffs. Codex opens
  every new conversation WebSocket (the parent and each spawned sub-agent)
  with an empty `response.create` handshake; the ChatGPT Codex backend
  answers it with a 400 `missing_required_parameter` error frame and the
  client just follows with the real first turn. On a direct connection the
  client only ever sees that bare error frame, but the shim additionally
  synthesized a `response.failed` terminal (the "end the turn on upstream
  error frames Codex ignores" fix), which races the client's next create —
  Codex Desktop could mark the live parent turn failed right after a
  sub-agent finished, leaving the thread stopped mid-flow (lcs-new-age
  parent-agent, twice on 2026-11-18; 367 such probe rejections in the log).
  Handshake probes (no `input` items and no `previous_response_id`) now
  relay only the bare upstream error frame — full direct-wire parity —
  on both the native WS passthrough and the HTTP fallback; real turns keep
  the synthesized terminal so errored turns still end cleanly. Verified live:
  a spawn_agent/wait_agent round trip through the shim now shows probe
  `error` followed directly by the real turn's `response.created`, with no
  synthetic terminals, and the turn completes.

- Test-suite repair: the stateless-replay id-drop fixes and the WS
  error-frame handling change landed without updating their tests, leaving
  four suites red at HEAD. Expansion/compaction tests now expect re-minted
  `fc_` tool ids on replay (call_id stable), the WS expand-retry test stays
  open through the synthetic `response.failed` + HTTP fallback frames, the
  live cursor listing became an opt-in integration smoke
  (`CODEX_SHIM_LIVE_CURSOR=1`), and the unused `tool_call` in the WS
  expansion test is gone (ruff F841). Removed
  `test_live_goal_session_luna_responses_after_last_bind`, which asserted
  user traffic since the last shim bind rather than any code property; the
  Luna use-case is driven explicitly via
  `scripts/smoke_chatgpt_passthrough.sh`. Coverage restored past the CI 95%
  gate: added upstream-error passthrough tests (BYOK anthropic routes,
  ChatGPT tool proxies), a compaction-v2 401 test, `_dump_debug_request`
  truncation tests, and error-path tests across nous_auth,
  upstream_compat, opencode_go, quota_dashboard, and settings.

- Explicit `opencode.ai`-hosted rows (OpenCode Go `ocgo-*` from
  `opencode-go refresh`, hand-added Zen `zen-*`) carried no
  `reasoning_efforts`, so the Desktop catalog invented `low/medium/high`
  (picker: Light/Medium/High) for models whose real set is different.
  GLM-5.3 via OpenCode Go showed Light/Medium/High while OpenCode itself
  serves Default/Low/High/Max. Discovery now copies the model's models.dev
  `reasoning_options` effort list onto those rows at settings load (GLM-5.3
  → low/high/max, shown as Light/High/Max; GLM-5.2 → high/max). models.dev
  `default` is dropped wherever it appears: it means "provider default, send
  nothing" (OpenCode's own variant filter drops it for the same reason), and
  the ChatGPT webview has no label for it. An explicit `reasoning_efforts`
  on a row still wins; non-opencode hosts and models.dev misses keep the
  previous low/medium/high catalog fallback.

- ChatGPT `/models` asked as Codex CLI 0.153.0 after `/usr/bin/codex` failed to
  start (`libssl.so.4` missing; the Arch package was rebuilt for OpenSSL 4
  while this system still has OpenSSL 3). That client version omits
  `gpt-6.1-sol`. Detection now tries `/usr/lib/chatgpt/resources/codex` before
  the hardcoded fallback, and the fallback is 0.167.0.

- ChatGPT Codex WebSocket `rate_limits.updated` telemetry was classified as
  HTTP 429 because `ratelimit` is a substring of `ratelimits`, then the shim
  synthesized `status=429` and backed off for up to an hour. Throttle
  matching is now exact (`error.type` / `error.code` allowlist, word-boundary
  phrases, or a real HTTP 429). Logs include `cause=` so the next false
  positive is visible.

- Upstream HTTP 429 / quota errors are absorbed in the shim instead of being
  returned to Desktop (`retry_429` stays off). Rate-limit waits ramp from 60s
  to 1h with jitter (clamped again after jitter), then stay at 1h until
  success or the client disconnects. ChatGPT `usage_limit_reached` quota waits
  at the 1h cap (or a shorter `resets_in_seconds`) and also retry until
  success. Backoff is per HTTP request and per inbound WebSocket connection,
  not a process-wide origin gate, so a 429 on OpenCode does not stall ChatGPT
  or an unrelated session. Downstream keepalives are a single background
  pinger (SSE and WebSocket) that emits `{"type":"ping"}` every 4–6s while the
  client is idle, including during those upstream waits, so Desktop's 15s
  timers do not fire. Sync urllib 429 waits refuse to `time.sleep` on the
  aiohttp event loop.

- OpenCode Console `/v1/responses` 400s when a `function_call` in history has
  empty `arguments` (`[invalid_request_error] arguments must be valid JSON`).
  Muse Spark emitted a completed `exec_command` with `arguments: ""`. BYOK
  openai-responses passthrough now stringifies object arguments and replaces
  blank `arguments` with `{}` before the upstream request.

- Desktop session titles now go to ChatGPT `gpt-5.4-mini` when Codex auth is
  present, even if the selected picker model is BYOK (for example `local-llama`
  with llama.cpp down). If mini fails, the shim retries `gpt-5.6-luna` at
  `reasoning.effort=low`. ChatGPT Codex 400s on Desktop's `generate` flag and
  dated snapshot slugs such as `gpt-5.4-mini-2026-03-17`; the shim strips
  `generate` on ChatGPT passthrough and rewrites the response `model` back to
  the selected slug. BYOK openai-responses hosts also reject `generate`; that
  flag is stripped on that path too.

- ChatGPT passthrough now lists GPT-6 Astra. Codex `/models` hides it below
  `client_version` 0.153.0 (`minimal_client_version` on the row). The shim
  uses `codex --version` from PATH when that binary exists, otherwise the
  hardcoded 0.153.0 fallback. Fallback slugs include `gpt-6-astra`.

- OpenCode Console and other non-Codex `/v1/responses` hosts reject Codex
  `type: custom` grammar tools (`apply_patch` Lark). BYOK openai-responses
  passthrough advertises those as functions and maps `function_call`
  apply_patch events back to `custom_tool_call` for Desktop.

- The same hosts reject tool schemas that list keys in `properties` but omit
  them from `required` (reproduced as Missing 'limit' on `tool_search` /
  `list_threads`). If `required` is missing, every property is required. If
  `required` is already set, optional properties are dropped from the schema
  instead of being promoted into `required`. Promoting optional integers made
  models emit `max_output_tokens: 8000.0`, which Desktop rejects (`expected
  usize`). Function-call arguments also coerce whole-number JSON floats to ints
  before Desktop sees them.

- Discovery routes a model to `/v1/responses` when the host implements that
  endpoint and honors models.dev SDK npm (`honors_models_dev_sdk`) and the
  row is `@ai-sdk/openai`. OpenCode Zen and OpenRouter do. Hosted NVIDIA
  Integrate (`integrate.api.nvidia.com`) 404s `/v1/responses`; Nous Portal
  does not expose it. Those stay on chat even if npm is `@ai-sdk/openai`.
  `@ai-sdk/openai-compatible` stays on chat completions.

- BYOK `/v1/responses` HTTP streams now persist the conversation cache and
  treat `response.completed` / `failed` / `incomplete` as upstream done even
  when the host omits SSE `[DONE]` (OpenCode Console). Without that, Desktop
  `function_call_output` turns synthesized `unknown_tool` and re-sent the
  prefix every turn.

- BYOK native compact now accepts a reasoning-only chat completion as the
  summary (NVIDIA NIM Muse Glimmer returns `reasoning_content` with empty
  `content`). Thinking is ignored when `content` already has a summary.
  Empty-summary 502 still falls through to summarization.

- `codex-shim generate` writes only the runtime catalog. It no longer copies
  onto `~/.codex/custom_model_catalog.json` (pytest `generate` with live
  discovery had replaced a 200+ BYOK catalog with seven oc-free rows). Use
  `sync-desktop` to publish. Tests isolate `DESKTOP_CATALOG_PATH` so a leak
  cannot touch the live file.

- In-process catalog refresh (15s after `serve` binds, then every 3h) rewrites
  `~/.codex/custom_model_catalog.json` and persists a live ChatGPT
  `~/.codex/models_cache.json`. Boot `sync-desktop` often misses `/models`
  because of the OAuth token race. models.dev / `opencode models` keep the last
  successful payload when a refresh fetch fails, so a blip cannot wipe oc-free
  or NVIDIA rows.

- Catalog `input_modalities` now keep only Desktop's schema (`text`, `image`,
  `audio`). models.dev `video` values made `config.toml` fail to parse, so
  ChatGPT could not load the thread.

- Catalog JSON always includes `supported_reasoning_levels` and
  `default_reasoning_level`. CLI serde requires the levels key (`Vec`, no
  `#[serde(default)]`); `default_reasoning_level` is `Option` (missing is
  `None`), but Desktop's picker still needs a selected row. When upstream
  listed no variants, the catalog file stubs `low`/`medium`/`high` with default
  `medium`; otherwise the default is kept only if it is one of the listed
  efforts. Discovery/raw metadata still does not invent levels.

- Nous `stealth/ox-alpha` and OpenCode Zen `x-preview-f-free` now advertise the
  published 1,048,576-token window. Discovery was dropping context and falling
  through to the 128k catalog default, so Desktop auto-compacted at ~102k and
  the picker showed ~122k remaining.

- Local compaction no longer treats Codex `developer` preamble as user turns.
  That bug excluded the real task and tool trace from summarization (typical
  Nous/Ox native-compact 502 fallback), replacing hours of work with a
  400-character stub. Span selection now matches OpenCode/Pi/Hermes: real user
  turns only, recency-capped verbatim user quotes (default last 50 prompts),
  token-budgeted tail, and a deterministic structured fallback when LLM
  summaries are empty or unusable. The first user message is no longer immortal.

### Added

- Catalog discovery now maps useful models.dev metadata for OpenCode Zen,
  OpenRouter `:free`, NVIDIA Integrate, and Nous (`stealth/ox-alpha` via the
  OpenRouter row): context/output limits, reasoning effort variants, input
  modalities, and upstream name/description. ChatGPT passthrough already
  forwards the Codex backend `/models` row; the hardcoded fallback now includes
  `max`/`ultra`. Cursor stays CLI-driven.

- `compaction.max_recent_user_prompts` (default 50) caps which user prompts stay
  in the summarization head, verbatim quote block, usability snippet, and local
  fallback Goal. Older prompts remain only via prior compaction summaries.


- `nous` / `nous-*` matches Hermes Agent Nous Portal: inference at
  `https://inference-api.nousresearch.com/v1`, `NOUS_API_KEY` or the OAuth JWT
  in `~/.hermes/auth.json`. `serve` / `sync-desktop` / `discover` force-refresh
  the device-code grant on startup (same `/api/oauth/token` +
  `x-nous-refresh-token` shape as Hermes CLI) and persist the rotated refresh
  token immediately. Hermes Referer / X-Title as setdefaults. Catalog listing
  is inference `/v1/models` plus `stealth/ox-alpha`.

- `zen_public` / `oc-free-*` now matches hermes-cli OpenCode Free: models.dev
  listing, keyless `https://opencode.ai/zen/v1` chat (no `Authorization`; the
  internal `public` sentinel is not sent), and Hermes `HTTP-Referer` / `X-Title`
  as setdefaults. Desktop's User-Agent still wins. `big-pickle` may 429 under
  that UA.

- ChatGPT passthrough catalog prefers live
  `https://chatgpt.com/backend-api/codex/models?client_version=…` using the Codex
  OAuth token in `~/.codex/auth.json` (retries with exponential backoff via
  stdlib `urllib`). Falls back to `~/.codex/models_cache.json` or hardcoded
  slugs only when the backend listing is unavailable, with a warning log —
  breaks the circular dependency when Codex `openai_base_url` points at the shim.

- User logrotate for `~/.codex-shim/shim.log`: rotate at 30M, keep 10 compressed
  archives (`copytruncate`), via `codex-shim install-logrotate` and an hourly
  systemd user timer. `install-service` installs it automatically and restores
  `StandardOutput`/`StandardError` append to the service log path.

- `codex-shim serve` binds the HTTP server without catalog sync. The systemd
  user unit uses `ExecStartPre=sync-desktop` and `ExecStart=serve` so a restart
  is reachable before Desktop's request timeout. `codex-shim run` still syncs
  then serves for interactive use.

- `codex-shim prune-chatgpt-cache [--target 0.8]` evicts cold expansion-cache
  files down to a fraction of `CODEX_SHIM_CHATGPT_CACHE_MAX_BYTES`. Doctor WARN
  at ≥90% disk points at this command.

- Shared `codex_shim/net/` transport layer: `StreamGuard` terminal events and
  `[stream-end]` diagnostics, downstream SSE keepalives, aiohttp/urllib retry
  with `CODEX_SHIM_RETRY_ATTEMPTS` / `CODEX_SHIM_RETRY_BACKOFF_BASE` /
  `CODEX_SHIM_RETRY_BACKOFF_FACTOR` / `CODEX_SHIM_RETRY_WAIT_BUDGET`, and
  `CODEX_SHIM_SSE_KEEPALIVE_INTERVAL`.
  ChatGPT, BYOK, Cursor, Anthropic, and WS paths share the layer; each still
  owns its wire-format conversion. OAuth refresh stays one-shot.

### Fixed

- BYOK chat translation no longer drops `custom_tool_call` / `custom_tool_call_output`
  history (apply_patch rounds) or plaintext compaction summaries. Native
  ChatGPT-encrypted compaction blobs that this fork cannot decode now become an
  explicit “do not restart” notice instead of vanishing. Orphan tool outputs
  reuse an advertised tool name (`exec_command` when present) so Nous/Ox is not
  handed a synthetic `unknown_tool` that 400s.

- OpenCode Zen Console GLM/Z.AI `[1210]` / `[1214]` ("Invalid API parameter"
  / "messages parameter is illegal") no longer fail the Codex turn on the
  first 400. Chat-completions bodies for `zen` / `zen_public` / `oc-free-*`
  drop `reasoning_content`, `reasoning_effort`, `parallel_tool_calls`,
  tool_call `index`, null assistant content, and image parts; empty or
  missing user turns get a `Continue.` placeholder. Other providers learn
  the same sanitizer from a 1210/1214 and retry once, then retry once more
  for flaky Console 400s.

- BYOK OpenAI-chat streams that die without a conclusive `finish_reason`
  (`stop` / `tool_calls` / `[DONE]`) now reconnect on the same Codex turn
  with assistant prefill: the request's messages plus the truncated
  assistant text/reasoning/tool_calls, and no user nudge. New tokens are
  spliced onto the open Responses items (replayed prefixes are skipped).
  Cap is three continues; a 400/422 on the trailing assistant ends
  `response.incomplete` instead of faking `completed`. `stop` and complete
  `tool_calls` still terminate immediately, even when upstream omits
  `[DONE]`.

- ChatGPT live SSE, Cursor SSE, Anthropic raw SSE, and WS relays now emit a
  terminal event when upstream closes without one (`response.incomplete` or
  `message_stop`). WS CLOSE/ERROR frames no longer drop the lane in silence.

- HTTP 429 retries honor `Retry-After` (numeric, HTTP-date, and OpenRouter
  `error.metadata.retry_after_seconds`) capped at 60s per wait, plus a 30s extra
  budget via `CODEX_SHIM_RETRY_WAIT_BUDGET`. Shared-pool free models that ask for
  a 5s pause can recover instead of failing the stream on the third try. HTTP 429
  without a hint now waits 5s as well (OpenCode `FreeUsageLimitError`).
  Wait-budget extensions are also capped to eight extra attempts with a 250ms
  floor so a millisecond-scale Retry-After cannot hot-loop.

- BYOK OpenAI-chat streams prepare the downstream SSE and start keepalives
  before the upstream POST, so 429 / disconnect retries stay on the same Codex
  turn instead of going idle. Keepalives are `data: {"type":"ping"}` events
  (not SSE comments or WebSocket protocol pings) because Codex's idle timer
  waits on the next parsed event. WS relays forward those events. OpenRouter
  `error.metadata.raw` is unwrapped when the outer message is the generic
  "Provider returned error", so reconnects still see the rate-limit text.
  After the first content byte, a silent upstream EOF without `stop` /
  `tool_calls` / `[DONE]` reconnects with assistant prefill on the same
  turn (truncated assistant, no user nudge) instead of synthesizing
  `response.completed`.

- StreamGuard always emits `[stream-end]`, writes EOF, deactivates the
  ContextVar writer, and closes an attached upstream on every exit path,
  including pinger failure and cancellation. `abandon()` drops the writer
  immediately. A keepalive that sees a client disconnect cancels the owning
  handler so an unbounded `sock_read` cannot hang. SSE streaming call sites
  attach the upstream response to the guard instead of closing it in a
  per-path `finally`.

- Responses and Anthropic stream `fail()` set terminal flags only after the
  terminal bytes are written. ChatGPT native relay does not emit a second
  `response.failed` when upstream already sent one; it only appends `[DONE]`.
  WebSocket relay synthesizes `response.incomplete` after a post-content
  transport reset instead of raising a fallback signal.

- Unterminated SSE lines are rejected after 1 MiB so a malformed upstream
  cannot grow the line buffer without bound.

- BYOK Responses streams always end with a terminal event. Previously an
  upstream that closed its SSE without `data: [DONE]` (Nous Portal, and any
  proxy that cuts a long stream) made the shim close its own stream silently,
  and Codex Desktop killed the turn with "stream disconnected before
  completion: stream closed before response.completed". A missing sentinel now
  emits `response.completed` when every item was fully received and
  `response.incomplete` otherwise. An unexpected shim-side exception mid-stream
  emits `response.failed` instead of dropping the connection.

- BYOK OpenAI-chat and Anthropic Responses streams now send `{"type":"ping"}`
  keepalives while the upstream is silent, matching ChatGPT passthrough. Long
  silent generations (extended reasoning) no longer look like a dead
  connection to Desktop. Cursor SSE and other StreamGuard paths ping the same way.

- Every BYOK chat stream logs a `[stream-end]` line with elapsed time,
  upstream event count, whether `[DONE]` arrived, longest upstream silence,
  keepalive pings, the terminal event emitted, and the upstream finish reason.
  `terminal=NONE` in that line means a turn ended without a terminal event.

- Truncated JSON `apply_patch` envelopes at stream end are no longer emitted
  as complete `custom_tool_call` input. JSON-looking custom-tool arguments
  must parse; leftover non-JSON patch text is still accepted at stream end.

- Nous OAuth refresh treats persist as part of the critical section: both
  `auth.json` and the shared Nous store are retried after HTTP 200, and a
  failed write is retried from memory without re-posting the old
  single-use refresh token. Startup refresh is marked done only after a
  successful persist (or when there is no refresh token). HTTP failures
  retry on the next serve/sync/discover call. Corrupt `auth.json` is not
  rewritten. Hermes `active_provider` is left unchanged. The shared store
  follows `HERMES_SHARED_AUTH_DIR` and is locked as `nous_auth.lock` after
  Hermes' `auth.lock`.

- BYOK `apply_patch` is a Codex freeform custom tool. When the client advertises
  it as `type: custom` or `type: function`, the shim previously echoed a
  `function_call` with JSON `{"input": "..."}`. Codex then fatals with
  `apply_patch invoked with incompatible payload`. Name `apply_patch` (and other
  `custom`/`freeform` tools) now round-trip as `custom_tool_call`, JSON
  `{input}`/`{patch}` envelopes are unwrapped, and stream events use
  `custom_tool_call_input` instead of `function_call_arguments`.

- ChatGPT Lite rejects ``function_call.id`` values that start with ``call_``
  (``invalid_id_prefix``, expected ``fc``). Cursor-bridge and BYOK translation
  reused the Chat Completions call id for both fields. Item ``id`` is now
  ``fc_<suffix>``; ``call_id`` stays ``call_<suffix>`` so tool outputs still
  match. Passthrough sanitizes already-stored Desktop history the same way and
  drops leaked ``call_``/``fc_`` ids from ``function_call_output``.

- ChatGPT conversation cache is an LRU (RAM + disk) with an incremental size
  index: `get()` promotes entries, eviction no longer walks the tree on every
  write, and passthrough stores run on the event loop instead of
  `asyncio.to_thread(put)` (that worker-thread mutation raced with eviction).
  Cache store failures still do not abort an already-streamed turn.
  `codex-shim prune-chatgpt-cache` shrinks a full disk cache without raising
  the 512M default.

- ChatGPT passthrough retries edge blips (HTTP 408/425/429/5xx, HTML
  “Unable to load site” 403, connect timeout/`ECONNRESET`/`EPIPE`) on a fresh
  TCP connection. Exhausted HTML site-down becomes a short 502 instead of an
  HTML blob. JSON 403/401 are not retried. Compact 404 stays non-retryable.

- HTTP SSE to Desktop writes `{"type":"ping"}` every 15s while ChatGPT is silent, so
  Luna think no longer trips Desktop’s idle request timeout.

- Upstream ChatGPT/BYOK websockets enable aiohttp ping/pong (`heartbeat=30`).
  Lanes with `exception()` set are not reused; a failed `send_str` or
  CLOSE/ERROR during relay drops the lane. Missing model tokens are not treated
  as a dead socket. If heartbeat pong hits a closing transport
  (`ClientConnectionResetError`), the lane is dropped and ChatGPT WS falls back
  to HTTP+SSE instead of 500ing the Desktop request.

- `codex-shim stop` / `restart` talk to the systemd user unit when it is
  installed, so `install-service --now` actually replaces a running `serve`.
  `sync-desktop` as ExecStartPre has a 45s discovery budget (keeps the existing
  catalog on timeout) and `TimeoutStartSec=180`. `serve` binds a cached health
  snapshot without a live ChatGPT `/models` fetch (explicit settings models only,
  no provider discovery).

- ChatGPT passthrough forwards ``reasoning.effort`` unchanged (including
  ``max`` / ``ultra``). ChatGPT Codex accepts those values; clamping them to
  ``xhigh`` was the public ``api.openai.com`` constraint applied on the wrong
  host. Desktop/catalog own the effort string.

- Doctor treats a systemd-managed listener as INFO when the pid file is unused,
  instead of warning “stale pid file; run stop”.

- `codex-shim --port <not 8765> restart` no longer bounces the systemd user unit.
  ChatGPT e2e smoke starts `serve` on 8766 so it cannot rewrite Desktop’s catalog
  or restart the live session.

- ChatGPT/BYOK upstream forwarding no longer relays client `Content-Encoding`.
  Desktop may zstd-compress the body to the shim; after decompress + JSON rewrite
  the shim POSTs plain JSON, so a leftover `Content-Encoding: zstd` made ChatGPT
  return a bare `{"detail":"Bad Request"}` (especially on large full-history
  resumes where request compression is used).

- Compaction tertiary fallback resolver now awaits async `route_fn` (fixes
  `tertiary-skip` when `compaction.tertiary_fallback_slug` or
  `passthrough_error_fallback` target had valid credentials). Skip logging reports
  `not_configured`, `no_credentials`, or `route_error` instead of a generic
  message.

### Changed

- ChatGPT passthrough no longer strips `service_tier`, `max_output_tokens`, or
  `max_tokens`. Fast mode (`priority`) and output caps are forwarded. Legacy
  `/compact` still omits `store`/`stream`.

- ChatGPT passthrough compaction is a thin proxy: `compaction_trigger` on
  `/v1/responses` is forwarded to `/codex/responses` (Desktop remote compact v2)
  instead of the shim orchestrator. Legacy `/v1/responses/compact` maps 1:1 to
  `/codex/responses/compact` and returns upstream status with no summarization
  fallback. A compact 404 is logged as a known upstream gap rather than a
  verbose io-resp dump. Cursor and BYOK still use the compaction orchestrator.

- Compaction prep collapses consecutive duplicate `message(role=user)` items
  before sanitization (client compaction retry artifact).

- Transport-aware continuation expansion: HTTP, BYOK (HTTP+WS), Cursor passthrough,
  and compaction always expand `previous_response_id` from the conversation cache.
  Only ChatGPT Codex OAuth WebSocket passthrough forwards native `previous_response_id`
  on a reused upstream connection (expand on new connect or upstream prev_id error).
  Cache writes are unconditional on all routes. Removed deprecated
  `CODEX_SHIM_CHATGPT_EXPAND_CONTINUATIONS` behavior (use `CODEX_SHIM_CHATGPT_WS_FORCE_EXPAND`
  to force Codex WS expansion).

- ChatGPT Codex WS `previous_response_id` error retry closes and reconnects upstream
  before the expanded retry. Conversation cache persists only at turn completion
  (no mid-stream disk writes). Terminal `put` replaces existing on-disk entries.

- Compaction failures now return a chained error message to Codex (native,
  summarization, and tertiary attempts) instead of only the first upstream error.
  Each phase includes upstream route context, HTTP status, provider error code,
  and a truncated raw upstream response body when available. Logs add
  `summarization-fail`, `tertiary-fail`, and `tertiary-skip` phases.

- Default `compaction_output_token_reserve` is now 20000 tokens (was
  `summary_max_output_tokens` + 8192 instruction overhead).

### Added

- BYOK routes now persist Responses turn snapshots to the conversation cache so
  `previous_response_id` delta continuations expand correctly (fixes blank-message
  regressions on chat-completions providers).

- Global byte cap for the expansion cache (`CODEX_SHIM_CHATGPT_CACHE_MAX_BYTES`,
  default 512M). Oldest entries are evicted FIFO across all sessions when over
  limit; per-session count cap (1024) still applies.

- Unified compaction engine (`codex_shim/compaction/`): Codex-aligned input
  preparation, OpenCode-style summarization prompts, provider-agnostic fallback
  chain (native → summarization → tertiary BYOK), configurable compaction model,
  and prompt-cache-friendly stable instruction prefixes. Cursor and BYOK routes
  now use the same fallback path as ChatGPT when native compact fails.

- ChatGPT passthrough conversation cache persistence: expansion snapshots are stored
  per Codex `session-id` (or `thread-id`) as immutable JSON files under
  `~/.codex-shim/chatgpt-conversations/` (`CODEX_SHIM_CHATGPT_CONVERSATIONS_DIR`).
  Survives shim restarts; mtime FIFO eviction keeps 1024 responses per session.
  `codex-shim doctor` reports cache stats.

- Cursor-agent tool translation registry: explicit mappings for `deleteToolCall`,
  `globToolCall`, and `grepToolCall`; unknown tools render as JSON-fenced reasoning
  blocks (`CODEX_SHIM_CURSOR_TOOL_VERBOSE=1` keeps noisy fields). Live composer-2.5
  fixtures and capture scripts: `scripts/capture_cursor_tool_traces.sh`,
  `scripts/extract_cursor_tool_keys.py`, `docs/cursor-agent-tools.md`.

- Bridge live verification: end-to-end curl invoke from Composer 2.5 session (`create_goal`, `update_goal`) works; `codex-shim doctor` now includes conversation cache stats; injected suffix matches production usage in Cursor passthrough.

### Fixed

- Compaction input budgeting now derives from the compaction model's context window
  minus `compaction_output_token_reserve` (replacing the flat
  `context_window_token_budget` input cap). Truncation and pruning run only when
  estimated input exceeds that budget; if still over budget afterward the shim
  logs a warning and continues with fallback compaction.

- Shared responses input pipeline (`responses_input_pipeline.py`): ChatGPT
  conversation cache expansion now runs for all models (BYOK, compaction, WS),
  not only ChatGPT passthrough. Orphan tool outputs synthesize a placeholder
  `unknown_tool` call instead of being dropped, with WARN logging. Chat
  translation gets the same safety net for deferred orphan tool messages.

- ChatGPT compaction v2 now expands `previous_response_id` deltas from the
  conversation cache (same as normal turns). Detached tail tool outputs are
  repaired via synthetic tool calls when no matching call exists in the batch.

- WebSocket upstream passthrough for ChatGPT and BYOK `openai-responses` routes:
  Codex's `/v1/responses` WebSocket now proxies to upstream WSS (`wss://chatgpt.com/backend-api/codex/responses`
  or `{base_url}/responses`) instead of translating each frame through HTTP+SSE. BYOK chat-completions and
  Anthropic routes still use the internal HTTP bridge. Set `CODEX_SHIM_WS_PASSTHROUGH=0` to force the legacy
  HTTP upstream path; upstream connect failures automatically fall back to HTTP+SSE.
- Remote compaction v2 over WebSocket and ChatGPT HTTP passthrough: requests ending in
  `compaction_trigger` now hit the compact summarization path (one `compaction` output item) instead of
  being forwarded to upstream ChatGPT/BYOK responses, which returned reasoning/message pairs Codex rejects.
- `codex-shim stop` now terminates orphan listeners when the pid file is stale but
  `/health` still responds on the default port (uses `ss` when available).
- `codex-shim doctor` warns when the pid file and port listener disagree.
- ChatGPT passthrough now forwards Codex client headers (session/thread metadata,
  `x-codex-*`) to ChatGPT and relays safe upstream response headers back. WebSocket
  upgrade headers are no longer forwarded to the HTTP upstream. ChatGPT rejects
  native `previous_response_id`; the shim strips it and replays delta continuations
  by default (disable with `CODEX_SHIM_CHATGPT_EXPAND_CONTINUATIONS=0`).
- BYOK routes (`openai-responses`, OpenAI chat, Anthropic) use the same
  client-header-first forwarding and upstream response header relay.
- Remote compaction v2 for BYOK/OpenCode models: when Codex appends a terminal
  `compaction_trigger` to `POST /v1/responses`, the shim now runs a compact
  summarization request and streams exactly one `compaction` output item instead
  of forwarding reasoning/message pairs that Codex rejects.
- BYOK `/v1/responses/compact` now returns a canonical `compaction` output item
  (with shim-encoded `encrypted_content`) instead of a plain assistant message.
- BYOK translation now feeds hosted `web_search` round-trips back to the upstream
  model. When Codex's hosted web search returns absolutely empty results, the shim
  substitutes a clear unavailable message so the model can fall back to MCP search
  tools instead of ending the turn with no feedback.

### Changed

- Added `scripts/smoke_chatgpt_passthrough.sh` for live validation on an alternate
  port with trace logging (`CODEX_SHIM_UPSTREAM_HEADER_LOG`,
  `CODEX_SHIM_PASSTHROUGH_TRACE`). The script summary includes `[ws-passthrough]`
  vs `http-fallback` markers when WS upstream is active or falls back.
- ChatGPT passthrough conversation cache raised from 128 to 1024 responses.

- Desktop catalog picker order now matches alphabetical slug order: `write_catalog`
  assigns ascending `priority` values per tier (BYOK, ChatGPT passthrough, Cursor,
  router) because Codex sorts by `priority`, not JSON array order. Both
  `~/.codex-shim/.codex-shim/custom_model_catalog.json` and
  `~/.codex/custom_model_catalog.json` are updated.
- `opencode-go refresh` and `discover --refresh` regenerate the Desktop catalog
  after refreshing model listings.
- `~/.codex-shim/models.json` is intended for local/niche routes plus shim
  config (`discover`, `passthrough_error_fallback`, router); cloud providers are
  auto-discovered at catalog sync time instead of being duplicated manually.
- Merged BYOK model lists and shim API model endpoints (`GET /api/models`,
  `GET /v1/models`) return routes sorted alphabetically by slug.
- OpenCode Zen picker labels are normalized at catalog time: free routes use
  `OpenCode Zen (free) — …`, paid routes use `OpenCode Zen — …`, regardless of
  whether the model came from explicit `models.json` entries or auto-discovery
  (`oc-free-*` vs `zen-*` slug prefixes).
- Cursor subscription models from `cursor-agent --list-models` are prefixed with
  `Cursor - ` in the picker.
- Responses `input_image.detail` values are normalized before OpenAI-chat
  forwarding: Codex's `original` becomes `high`, and unknown values become
  `auto`.
- Shim routing again uses Codex's built-in `openai` provider with
  `openai_base_url` pointed at the local shim, so Desktop recent threads stay in
  the same provider namespace across reboots. `enable` / `model use` migrate
  legacy `codex_shim` thread rows to `openai`. ChatGPT passthrough models can
  use Codex's Responses WebSocket transport through the shim; BYOK models are
  bridged through the shim's existing HTTPS-backed `/v1/responses` translation
  path and relayed back over the WebSocket.
- Managed-config backup metadata stores displaced top-level values as TOML RHS
  fragments (not full `key = value` lines), with backward-compatible restore for
  older installs.
- BYOK chat routes learn and persist upstream quirks in
  `~/.codex-shim/upstream-compat.json`. Models that reject `parallel_tool_calls`
  (e.g. OpenCode Zen North Mini Code) trigger one transparent retry with the
  field stripped; later requests and catalog metadata omit it proactively.
  Zen Console `[1210]` / `[1214]` learn `console_chat_compat` the same way.
- Namespace tools forwarded to strict OpenAI-compatible upstreams use
  underscore-separated chat tool ids (e.g. `codex_app_load_workspace_dependencies`
  instead of `codex_app.load_workspace_dependencies`). A per-request resolve map
  restores `namespace` + short `name` in Responses output.
- Model catalog responses (`GET /api/models`, `GET /v1/models`, and
  `write_catalog` JSON) are sorted alphabetically by slug for deterministic
  ordering across harnesses.
- Cursor passthrough (`cursor-agent` stream-json) filters duplicate assistant
  flushes per Cursor CLI rules (`timestamp_ms` / `model_call_id`), surfaces
  tool activity as non-executable reasoning blocks with blockquote markdown,
  supports multi-segment assistant messages per turn, merges thinking deltas,
  and handles both incremental and cumulative assistant text fragments.
- `editToolCall` / `writeToolCall` tool markdown includes path and content preview.
- `codex_shim.cursor_stream_visualizer` replays captured NDJSON with colored
  terminal output; `scripts/cursor-passthrough-smoke-tmux.sh` splits agent vs
  visualizer in tmux for manual smoke runs.
- Fixture-backed smoke tests in `tests/test_cursor_passthrough_smoke.py` cover
  sleep/shell/read and write/edit/patch captures (`tests/fixtures/cursor_stream/`).
- `sync-desktop` and the systemd/`run` path refresh `~/.codex/custom_model_catalog.json`
  only; they no longer write `~/.codex/config.toml`. Use `codex-shim enable` (or `app` /
  `model use`) to install the managed OpenAI-provider shim routing while the
  background service keeps the catalog current.
- Package management and docs now use uv (`uv.lock`, `uv sync`, `uv tool install
  -e .`, `uv run pytest`) instead of pip; CI uses `astral-sh/setup-uv`.
- Namespace tool translation uses dot notation (`namespace.tool`) instead of
  double underscores for BYOK chat/anthropic routes; `type: "namespace"` tools
  in requests are expanded for upstream models.
- `responses_compact` anthropic path now calls `_post_anthropic` instead of
  incorrectly posting to chat completions.

### Added

- `codex-shim doctor`: read-only diagnostics for Python/Codex CLI availability,
  settings, generated runtime files, daemon health, ChatGPT/Cursor passthrough,
  loopback proxy variables, and this fork's managed `openai_base_url` routing.
- `openai-responses` provider (`ShimModel.is_openai_responses`): passthrough to
  upstream `/v1/responses` without chat-completions translation (raw SSE/JSON).
- `parse_mcp_tool_reference()` accepts MCP chat names in both `mcp__srv__tool`
  and `mcp__srv.tool` forms; streaming and non-streaming response paths preserve
  `namespace` + `name` on `function_call` items for generic namespaces and MCP.
- `codex_shim/tool_translate.py`: rewrite upstream MCP `function_call` items into
  passthrough shape (`namespace: "mcp__<server>"`, short tool name) so Codex
  CLI/Desktop executes MCP locally and `codex exec --json` shows `mcp_tool_call`
  parity with ChatGPT passthrough.
- Auto Router (`codex_shim/router.py`): an optional `Auto (smart routing)` picker
  entry (slug `codex-auto`) that routes each task to the cheapest configured
  model that can handle it. A cheap classifier model scores every candidate
  `0.0–1.0` from a capability card, the shim picks the cheapest candidate whose
  score clears `threshold` (default `0.7`), caches the decision per task, and
  falls back safely on any error. Configured via an optional `router` block in
  `~/.codex-shim/models.json`; gated in `/health`, `/v1/models`, `/api/models`,
  the generated catalog, and `codex-shim list`. Env knobs:
  `CODEX_SHIM_DISABLE_ROUTER`, `CODEX_SHIM_ROUTER_TIMEOUT`,
  `CODEX_SHIM_ROUTER_MAX_TOKENS`, `CODEX_SHIM_ROUTER_LOG`. Documented in
  `docs/AUTO_ROUTER.md` with a runnable offline proof at
  `examples/auto_router_demo.py` and 48 offline tests
  (`tests/test_router.py`, `tests/test_router_integration.py`) covering
  scoring/selection, streaming, compaction, the chat endpoint, the agent
  tool-loop cache, OpenAI/Anthropic classifiers, the exact classifier HTTP,
  fallbacks, availability gating, and concurrency.
- Cursor/Composer subscription passthrough for slug `composer-2-5`. When
  `cursor-agent login` is active, the shim spawns `cursor-agent --print` with
  CLI OAuth (no Dashboard API key). The slug is auth-gated in `/health`,
  `/v1/models`, and the generated catalog like ChatGPT passthrough.
- `POST /v1/responses/compact` support. ChatGPT passthrough forwards to the
  native ChatGPT compact endpoint; BYOK OpenAI/chat and Anthropic routes run a
  non-streaming compact summarization request and return a Responses-shaped
  compacted window for the next Codex turn.
- BYOK fallback schemas for native Responses-only tools: `computer_use`,
  `web_search`, `apply_patch`, and `local_shell` now translate into ordinary
  function tools for chat-completions / Anthropic providers instead of being
  dropped. Codex MCP function tools continue to pass through unchanged.
- Streaming `response.completed` events now include upstream `usage` when chat
  or Anthropic streams provide it, so Codex can track token counts and trigger
  auto-compaction.
- BYOK visual feedback passthrough for computer-use loops: Responses
  `input_image`, `computer_call_output` screenshots, and visual
  `function_call_output` payloads now reach OpenAI chat providers as
  `image_url` parts and Anthropic providers as image blocks.
- GitHub Actions CI (`.github/workflows/ci.yml`) running pytest and
  `compileall` on Python 3.11 and 3.12.
- `[project.optional-dependencies] dev` in `pyproject.toml` so
  `uv sync --extra dev` pulls `pytest` and `pytest-asyncio` in one step.
- `CONTRIBUTING.md` documenting the dev loop, what kinds of PRs are useful,
  and what to include in bug reports.
- `.github/ISSUE_TEMPLATE/` with structured bug and feature request templates.
- `CHANGELOG.md` (this file).
- Web-based model picker at `GET /picker` (with `GET /api/models` and
  `POST /api/switch`) so the active shim model can be swapped from a browser
  without the CLI. Switching rewrites the top-level `model = "..."` in
  `~/.codex/config.toml`. Optional auto-restart of Codex Desktop is
  cross-platform (`taskkill` + `Codex.exe` on Windows, `osascript` + `open -a
  Codex` on macOS). All picker routes are behind the existing `Host`-header
  allowlist, so a visited web page still cannot drive them via DNS rebinding.
- Responses WebSocket bridge for ChatGPT passthrough models. The shim accepts
  Codex `response.create` WebSocket frames on `/v1/responses`, forwards them to
  ChatGPT's native Responses endpoint, and relays upstream SSE events back as
  WebSocket JSON frames with model metadata rewritten to the selected shim slug.
  Non-ChatGPT models use the same WebSocket entrypoint but are internally
  bridged through the existing local HTTP `/v1/responses` route.
- zstd request/response compression support via `backports.zstd` on Python
  versions before 3.14. The managed config no longer disables Codex request
  compression, and ChatGPT passthrough requests advertise `zstd, gzip, deflate`.
- Best-effort dump of the last forwarded chat-completions request body to
  `.codex-shim/last_request.json` to make strict-provider tokenization /
  schema errors easier to triage. Upstream error bodies are now logged with
  the model slug before being forwarded back.

### Changed

- Reframed the project around a generic all-model Codex shim instead of any
  single upstream app or model store.
- Made `~/.codex-shim/models.json` the canonical default settings file.
- Renamed the generated Codex provider to `codex_shim` / "Codex Shim".
- Settings now prefer a generic top-level `models` array with snake_case keys,
  while still accepting `customModels` and camelCase aliases for existing
  exports.

### Fixed

- BYOK response translation now preserves native Responses tool item types where
  Codex expects them: `apply_patch` returns `custom_tool_call`, and
  `web_search*` returns `web_search_call`. MCP and `tool_search_call` handling
  remains client-executed; no server-side web-search fallback was added.

- Protected the state-changing picker `/api/switch` endpoint with a
  per-process picker token so third-party pages cannot trigger model switches
  or Desktop restarts through the loopback server.
- `codex-shim status` now treats a healthy `/health` endpoint as running even
  when the shim is managed by foreground/systemd `run` mode instead of a local
  `.codex-shim/shim.pid` file.
- `codex-shim enable` / `disable` now manage `tool_search_always_defer_mcp_tools`
  in a shim-owned `[features]` block (with restore of any prior user value).
  Ephemeral `codex-shim codex` / `app` runs apply the same override via CLI flags.
- MCP system hint for BYOK models now steers `tool_search_call` queries toward
  short tokens (`exa`, `web_search_exa`) instead of `mcp__`-prefixed strings that
  often return empty BM25 results.
- BYOK catalog entries now set `supports_search_tool: true` (matching ChatGPT
  passthrough models) so Codex builds the client-side `tool_search` BM25 index
  instead of returning empty `tool_search_output.tools` for shim-routed models.
- Shim injects `tool_search_call` for upstream BYOK models when Codex sends the
  native `tool_search` tool (deferred MCP mode), not only bare `mcp__*` stubs.
- Removed MCP `tools/list` pre-injection; discovery is via Codex-native
  `tool_search` only.

- Anthropic route requests now send only `x-api-key` (plus `anthropic-version`)
  for authentication and no longer also attach `Authorization: Bearer <apiKey>`.
  Some Anthropic-compatible gateways reject requests that carry both headers.
  Providers that genuinely require a bearer token can still supply one via
  `extraHeaders`.
- `codex-shim patch-app` now also patches the Codex Desktop sidebar's recent
  thread loader so native `openai` chats remain visible while Desktop is routed
  through any custom-provider shim config. Tested on Codex Desktop 26.519.41501 /
  `codex-cli 0.133.0-alpha.1` on macOS arm64.
- `patch-app` now updates `ElectronAsarIntegrity` in `Info.plist` after
  repacking `app.asar`, and `restore-app` restores or recomputes that metadata
  before re-signing the app bundle.

## 2026-05-25 — Auth-gated ChatGPT passthrough + docs hardening

### Added

- `settings.chatgpt_passthrough_available()` checks `~/.codex/auth.json` for a
  usable `tokens.access_token`. The synthetic `gpt-5.5` slug is now only
  advertised in `/health`, `/v1/models`, `codex-shim list`, and the generated
  `custom_model_catalog.json` while that token is present.
- `_load_models()` in the CLI wraps model settings loading with actionable
  errors for missing files and invalid JSON.
- `_entrypoint()` in the CLI catches `BrokenPipeError` at the boundary so
  piping `codex-shim list` into `head`/`grep` exits cleanly instead of dumping
  a traceback.
- Regression tests covering auth-gating, CLI error UX, settings aliases, and
  catalog generation.

### Changed

- `/health` payload now includes `chatgpt_passthrough: bool` and reports the
  real model count instead of always-plus-one.
- `cli._resolve_model_slug("gpt-5.5", ...)` raises `SystemExit` telling the
  user to run `codex login` when auth.json is missing, instead of returning a
  slug that would 401 on first request.
- `default_model_slug` picks the first configured BYOK model when passthrough
  is not usable, instead of unconditionally returning `gpt-5.5`.
- README install section recommends `pip install -e .` as the primary path.
- README benchmarking section: replaced an unsupported "7x fewer input tokens
  / 5–10x faster" claim with honest anecdata and a note that no reproducible
  benchmark script ships with the repo yet.

### Fixed

- Codex Desktop picker / `/v1/models` no longer offers `gpt-5.5` when there's
  no Codex login, removing the misleading "select it to get a 401" footgun.

## 2026-05-25 — Initial public hardening

### Added

- Public-grade README rewrite covering install, ChatGPT passthrough, tool
  calls, computer use, prompt catching/proxy patterns, benchmarking, security,
  limitations, troubleshooting, and contributing.
- `pyproject.toml` build-system, `readme`, `license`, `authors`, `keywords`,
  classifiers, and project URLs.
