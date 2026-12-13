#!/usr/bin/env bash
# Copies the q4_k_m GGUF that scripts/11_quantize.py built into the app's assets.
# Usage: tool/fetch_model.sh [path/to/sft_cpt_u75-q4_k_m.gguf]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:-$here/../experiments/wasl-v1-stop/models/gguf/sft_cpt_u75-q4_k_m.gguf}"
[ -f "$src" ] || { echo "GGUF not found: $src (run scripts/11_quantize.py -e wasl-v1-stop first, or pass the path)"; exit 1; }
mkdir -p "$here/assets/models"
cp "$src" "$here/assets/models/wasl-0.5b-q4_k_m.gguf"
echo "Copied $(du -h "$src" | cut -f1) model into assets/models/"
