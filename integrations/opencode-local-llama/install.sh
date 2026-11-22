#!/usr/bin/env bash
# Build the plugin and install it where ~/.config/opencode/opencode.json loads it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="${OPENCODE_LOCAL_LLAMA_DIR:-$HOME/.config/opencode/local/local-llama}"
cd "$here"
bun install --frozen-lockfile >/dev/null
bun run typecheck
bun test
bun run build >/dev/null
install -d -m 700 "$target"
install -m 600 dist/index.js "$target/index.js"
printf '%s\n' '{"name":"local-llama-opencode","private":true,"type":"module","exports":"./index.js"}' >"$target/package.json"
chmod 600 "$target/package.json"
echo "installed $target"
