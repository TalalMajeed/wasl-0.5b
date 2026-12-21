---
title: Wasl-0.5B
emoji: 💬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.17.3
app_file: app.py
pinned: false
license: apache-2.0
models:
  - TalalCoder/Wasl-0.5B
short_description: Bilingual Urdu-English 0.5B assistant
---

Live demo of [Wasl-0.5B](https://huggingface.co/TalalCoder/Wasl-0.5B), a CS-417 (NUST SEECS) semester project
by Muhammad Talal Majeed and Saad Khan. Pick a mode (Chat, English → Urdu, Urdu → English, Summarise) and type
only the text; the app adds the instruction the model was trained with.

Gradio uses the Transformers checkpoint. The browser and Flutter demos use the
[FP16 GGUF in the Wasl release](https://huggingface.co/SadCan/Wasl-0.5B/blob/main/wasl-0.5b-f16.gguf).
