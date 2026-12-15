# Wasl mobile

A Flutter app that runs Wasl-0.5B (the repaired CPT → SFT model, F16 GGUF, 994 MB) fully offline
on the phone through [llamadart](https://pub.dev/packages/llamadart), a Dart binding of llama.cpp.
Urdu is set right to left in the phone's standard Unicode Urdu font; the app uses the same system prompt, ChatML template
and greedy decoding as the evaluation (`src/wasl/eval/generate.py`), and shows tokens/s under each answer.

## Build and run

```bash
# Copy the released F16 file into the app's assets:
bash tool/fetch_model.sh /path/to/wasl-0.5b-f16.gguf
# Run on a booted iOS simulator or a connected phone:
flutter run
```

The [F16 weights](https://huggingface.co/SadCan/Wasl-0.5B-GGUF/blob/main/wasl-0.5b-f16.gguf)
are bundled with the build. Android needs room for a second copy on first launch.
Budget additional memory for the runtime and context cache.
Local Chrome passed the four presentation prompts with the same weights.
The FP16 Flutter build awaits validation on a physical phone.

iOS needs iOS 16.4 or later. On the iOS simulator llama.cpp runs on the CPU only (no Metal), so measure
speed on a real phone. The first iOS build compiles llama.cpp and takes a few minutes.

| File | What it does |
|---|---|
| `lib/wasl_engine.dart` | Loads the bundled GGUF and streams replies (llamadart) |
| `lib/main.dart` | Chat UI: right-to-left Urdu bubbles, task modes, suggestions, offline badge, tokens/s |
| `tool/fetch_model.sh` | Copies the F16 model into `assets/models/` |
