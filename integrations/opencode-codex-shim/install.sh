#!/usr/bin/env bash
# Build the plugin and install it where ~/.config/opencode/opencode.json loads it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="${OPENCODE_CODEX_SHIM_DIR:-$HOME/.config/opencode/local/codex-shim}"
cd "$here"
bun install --frozen-lockfile >/dev/null
bun run typecheck
bun test
bun run build >/dev/null
install -d -m 700 "$target"
install -m 600 dist/index.js "$target/index.js"
printf '%s\n' '{"name":"local-codex-shim-opencode","private":true,"type":"module","exports":"./index.js"}' >"$target/package.json"
chmod 600 "$target/package.json"
echo "installed $target"
