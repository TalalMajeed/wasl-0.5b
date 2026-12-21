---
title: Wasl-0.5B
emoji: 💬
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - SadCan/Wasl-0.5B
short_description: Bilingual Urdu-English 0.5B assistant in the browser
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
---

Live demo of [Wasl-0.5B](https://huggingface.co/SadCan/Wasl-0.5B), a CS-417 (NUST SEECS) semester project by
Muhammad Talal Majeed and Saad Khan. The 994 MB FP16 GGUF runs entirely in the browser through
[wllama](https://github.com/ngxson/wllama) (llama.cpp compiled to WebAssembly, MIT licence, vendored in `wllama/`).
Pick a mode (Chat, English → Urdu, Urdu → English, Summarise) and type only the text; the page adds the
instruction the model was trained with.

The first visit downloads the model. Subsequent visits can use the cached copy.
The [FP16 weights](https://huggingface.co/SadCan/Wasl-0.5B/blob/main/wasl-0.5b-f16.gguf) are part of the [Wasl-0.5B release](https://huggingface.co/SadCan/Wasl-0.5B).
