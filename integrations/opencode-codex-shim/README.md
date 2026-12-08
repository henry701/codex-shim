# opencode-codex-shim

OpenCode V2 plugin that adds a **Codex Shim** provider (`codex-shim/…`) listing
every model the local codex-shim serves, over its OpenAI Responses endpoint
(`@opencode/ai/providers/openai-compatible-responses`).

- discovery: `GET /api/models` on the shim origin (picker rows `slug` +
  `display_name`), sorted by slug. Models are enriched from
  `$CODEX_HOME/custom_model_catalog.json` (default `~/.codex`): `context_window`
  (default 32768) and `input_modalities` containing `image` (adds image
  input);
- output limit: the model's own `max_output_tokens` from the picker row, else
  from the Desktop catalog entry, else the shared `DEFAULT_OUTPUT_LIMIT`
  (32768, `../opencode-plugin-kit/`), never more than the context. Neither the
  shim's `/api/models` rows nor the Desktop catalog carry `max_output_tokens`
  today, so every model advertises 32768 (or its context when smaller).
- no provider is registered while discovery fails or returns no models; a failed
  refresh keeps the last published list;
- re-discovered every 60s; a changed model list calls `ctx.provider.reload()`;
- credentials: the shim ignores them, but OpenCode's Responses package requires
  an `apiKey`, so the plugin sends the `apiKey` option or the dummy `shim-local`.

Options (`opencode.json` → `plugins[]`):

```json
{ "package": "file:///home/henry/.config/opencode/local/codex-shim",
  "options": { "baseURL": "http://127.0.0.1:8765/v1" } }
```

`baseURL` defaults to `http://127.0.0.1:8765/v1` (trailing slashes are stripped);
`apiKey` is optional.

Develop and install (typecheck, tests with mocked `fetch` and catalog file, build,
copy; OpenCode hot-reloads the plugin):

```bash
./install.sh   # → ~/.config/opencode/local/codex-shim/{index.js,package.json}
```

Helpers, the refresh loop and `DEFAULT_OUTPUT_LIMIT` live in `../opencode-plugin-kit/`, shared with
`../opencode-local-llama/`. No runtime dependencies; `@types/bun` is dev-only
for `tsc`.
