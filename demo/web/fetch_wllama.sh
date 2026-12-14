#!/usr/bin/env bash
# Vendors wllama 4.0.0 (MIT, llama.cpp in WebAssembly) next to index.html.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
curl -sL https://registry.npmjs.org/@wllama/wllama/-/wllama-4.0.0.tgz | tar -xz -C "$tmp"
mkdir -p wllama
cp "$tmp/package/esm/index.js" wllama/index.js
cp "$tmp/package/esm/wasm/wllama.wasm" wllama/wllama.wasm
cp "$tmp/package/LICENCE" wllama/LICENCE
rm -rf "$tmp"
echo "wllama vendored into demo/web/wllama/"
