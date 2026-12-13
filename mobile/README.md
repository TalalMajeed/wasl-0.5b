# Wasl mobile

A Flutter app that runs Wasl-0.5B (the repaired CPT → SFT model, q4_k_m GGUF, about 400 MB) fully offline
on the phone through [llamadart](https://pub.dev/packages/llamadart), a Dart binding of llama.cpp.
Urdu is set right to left in the phone's standard Unicode Urdu font; the app uses the same system prompt, ChatML template
and greedy decoding as the evaluation (`src/wasl/eval/generate.py`), and shows tokens/s under each answer.

## Build and run

```bash
# 1. Build the GGUF files (once): python scripts/11_quantize.py -e wasl-v1-stop --run sft_cpt_u75
# 2. Copy the q4_k_m file into the app's assets (it is git-ignored):
tool/fetch_model.sh /path/to/sft_cpt_u75-q4_k_m.gguf
# 3. Run on a booted iOS simulator or a connected phone:
flutter run
```

iOS needs iOS 16.4 or later. On the iOS simulator llama.cpp runs on the CPU only (no Metal), so measure
speed on a real phone. The first iOS build compiles llama.cpp and takes a few minutes.

| File | What it does |
|---|---|
| `lib/wasl_engine.dart` | Loads the bundled GGUF and streams replies (llamadart) |
| `lib/main.dart` | Chat UI: right-to-left Urdu bubbles, task modes, suggestions, offline badge, tokens/s |
| `tool/fetch_model.sh` | Copies the quantised model into `assets/models/` |
