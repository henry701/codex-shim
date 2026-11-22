# opencode-local-llama

OpenCode V2 plugin that adds a **Local (llama.cpp)** provider (`local/…`) only
while a local `llama-server` is up. It follows the same rules as codex-shim's
`local_servers` discovery:

- endpoints: plugin `endpoints` option, else `~/.codex-shim/models.json`
  `local_servers.endpoints` (`false` disables), else `127.0.0.1:28000/v1` and
  `127.0.0.1:28100/v1`;
- listed while `GET /health` is 200 (404 counts as up when `/v1/models` answers);
- model from `/v1/models`, context from `/props`
  `default_generation_settings.n_ctx` (fallback `meta.n_ctx`, `n_ctx_train`),
  reasoning variants from `/props` `chat_template_caps.reasoning_effort_levels`
  (sent as `reasoning_effort`), `reasoning_content` as the reasoning field;
- re-probed every 15s (`refreshMs`); a change calls `ctx.provider.reload()`.

Options (`opencode.json` → `plugins[]`):

```json
{ "package": "file:///home/henry/.config/opencode/local/local-llama",
  "options": { "endpoints": ["http://127.0.0.1:28100/v1"], "probeTimeoutMs": 500, "refreshMs": 15000 } }
```

Develop and install (typecheck, tests against the shared
`tests/fixtures/llama_server` payloads, build, copy):

```bash
./install.sh   # → ~/.config/opencode/local/local-llama/{index.js,package.json}
```

No runtime dependencies; `@types/bun` is dev-only for `tsc`.
