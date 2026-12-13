import 'dart:io';

import 'package:flutter/services.dart';
import 'package:llamadart/llamadart.dart';
import 'package:path_provider/path_provider.dart';

/// The bundled model. scripts/11_quantize.py writes it, and
/// tool/fetch_model.sh copies it here before a build.
const modelAsset = 'assets/models/wasl-0.5b-q4_k_m.gguf';

/// The same system prompt Wasl saw in SFT (src/wasl/data/sft.py).
const systemPrompt = 'You are Wasl, a helpful assistant.';

/// One finished or streaming turn of the conversation.
class ChatTurn {
  ChatTurn({
    required this.fromUser,
    this.text = '',
    this.prompt,
    this.mode,
    this.tokensPerSecond,
  });

  final bool fromUser;
  final DateTime at = DateTime.now();

  /// What the model is sent when it differs from [text]: the mode's fixed
  /// instruction followed by the user's text.
  final String? prompt;

  /// Label of the mode the message was sent in, shown on the bubble.
  final String? mode;
  String text;
  double? tokensPerSecond;
}

/// Runs Wasl-0.5B fully on the device with llama.cpp (through llamadart).
/// Nothing leaves the phone: the model file ships inside the app.
class WaslEngine {
  LlamaEngine? _engine;

  bool get isReady => _engine != null;

  /// Finds the GGUF inside the app bundle. iOS keeps Flutter assets as plain
  /// files, so llama.cpp can memory-map the bundled copy directly. Android
  /// packs assets in the APK, so there the file is copied out once.
  Future<String> _modelPath() async {
    if (Platform.isIOS) {
      final appDir = File(Platform.resolvedExecutable).parent.path;
      final bundled =
          '$appDir/Frameworks/App.framework/flutter_assets/$modelAsset';
      if (File(bundled).existsSync()) return bundled;
    }
    final support = await getApplicationSupportDirectory();
    final target = File('${support.path}/${modelAsset.split('/').last}');
    if (!target.existsSync()) {
      final data = await rootBundle.load(modelAsset);
      await target.writeAsBytes(
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        flush: true,
      );
    }
    return target.path;
  }

  Future<void> load() async {
    final path = await _modelPath();
    final engine = LlamaEngine(LlamaBackend());
    await engine.setModel(
      LlamaModel(ModelSource.path(path)),
      params: const LlamaCppModelParams(contextSize: 2048),
    );
    _engine = engine;
  }

  /// Streams Wasl's answer to the last user turn in [history].
  /// Wasl was fine-tuned on single-turn pairs, and earlier turns in the
  /// prompt measurably confuse it (a second question about Pakistan's capital
  /// got "Peshawar"), so each question is answered on its own, as in the
  /// evaluation. Decoding matches the evaluation: greedy, repetition penalty 1.1,
  /// at most 256 new tokens, stop at <|im_end|>.
  Stream<String> reply(
    List<ChatTurn> history, {
    void Function(double tps)? onSpeed,
  }) async* {
    final engine = _engine;
    if (engine == null) throw StateError('model not loaded');
    final messages = <LlamaChatMessage>[
      const LlamaChatMessage.fromText(
        role: LlamaChatRole.system,
        text: systemPrompt,
      ),
      LlamaChatMessage.fromText(
        role: LlamaChatRole.user,
        text: () {
          final t = history.lastWhere((t) => t.fromUser);
          return t.prompt ?? t.text;
        }(),
      ),
    ];
    // Decode speed: tokens after the first, over the time since the first
    // (so prompt processing is not counted), from the engine's token count.
    final watch = Stopwatch();
    var tokens = 0;
    var chunks = 0;
    await for (final chunk in engine.create(
      messages,
      enableThinking: false,
      params: const GenerationParams(
        maxTokens: 256,
        temp: 0,
        penalty: 1.1,
        stopSequences: ['<|im_end|>', '<|endoftext|>'],
      ),
    )) {
      if (chunk.text.isNotEmpty) {
        if (!watch.isRunning) watch.start();
        chunks++;
        yield chunk.text;
      }
      final usage = chunk.usage;
      if (usage != null && usage.completionTokens > tokens) {
        tokens = usage.completionTokens;
      }
    }
    watch.stop();
    if (chunks > tokens) {
      tokens = chunks; // each streamed piece is at least one token
    }
    if (onSpeed != null && tokens > 4 && watch.elapsedMicroseconds > 0) {
      onSpeed((tokens - 1) * 1e6 / watch.elapsedMicroseconds);
    }
  }

  void stop() => _engine?.cancelGeneration();

  Future<void> dispose() async {
    await _engine?.dispose();
    _engine = null;
  }
}

/// True when most letters are Arabic script, the same rule the evaluation
/// uses to call a response Urdu (src/wasl/eval/metrics.py).
bool isUrdu(String text) {
  var arabic = 0, latin = 0;
  for (final r in text.runes) {
    if ((r >= 0x0600 && r <= 0x06FF) ||
        (r >= 0x0750 && r <= 0x077F) ||
        (r >= 0xFB50 && r <= 0xFEFF)) {
      arabic++;
    } else if ((r >= 0x41 && r <= 0x5A) || (r >= 0x61 && r <= 0x7A)) {
      latin++;
    }
  }
  return arabic > 0 && arabic >= latin;
}
