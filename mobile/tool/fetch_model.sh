#!/usr/bin/env bash
# Copies the F16 GGUF into the app's assets.
# Usage: tool/fetch_model.sh [path/to/sft_cpt_u75-f16.gguf]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:-$here/../experiments/wasl-v1-stop/models/gguf/sft_cpt_u75-f16.gguf}"
[ -f "$src" ] || { echo "F16 GGUF not found: $src. Pass the path to the released F16 file."; exit 1; }
case "$src" in
  *-f16.gguf) ;;
  *) echo "Expected a file ending in -f16.gguf: $src"; exit 1 ;;
esac
mkdir -p "$here/assets/models"
cp "$src" "$here/assets/models/wasl-0.5b-f16.gguf"
echo "Copied $(du -h "$src" | cut -f1) model into assets/models/"
