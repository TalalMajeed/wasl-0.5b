import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'wasl_engine.dart';

void main() {
  SystemChrome.setSystemUIOverlayStyle(SystemUiOverlayStyle.dark);
  runApp(const WaslApp());
}

// Flat palette: sky blue accent, light grey surfaces, no gradients or shadows.
const _sky = Color(0xFF3A9FE0);
const _skyTint = Color(0xFFE6F2FB);
const _ink = Color(0xFF1C1C1E);
const _muted = Color(0xFF8A8A8E);
const _bubbleGrey = Color(0xFFF0F0F2);
const _divider = Color(0xFFE9E9EC);

// Urdu in a standard Unicode Naskh face rather than iOS's default Nastaliq:
// Geeza Pro ships with iOS, Noto Naskh Arabic with Android.
const _urduFace = 'Geeza Pro';
const _urduFallback = ['Noto Naskh Arabic', 'Noto Sans Arabic'];

class WaslApp extends StatelessWidget {
  const WaslApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Wasl',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: _sky,
          surface: Colors.white,
        ),
        scaffoldBackgroundColor: Colors.white,
        useMaterial3: true,
      ),
      home: const ChatPage(),
    );
  }
}

/// A task mode. When one is selected the user types only the text, and the
/// app sends the model the fixed instruction the model was fine-tuned and
/// evaluated with, followed by that text.
class Mode {
  const Mode(this.label, this.icon, this.instruction, this.hint);
  final String label;
  final IconData icon;
  final String instruction; // empty for free chat
  final String hint;

  String prompt(String text) =>
      instruction.isEmpty ? text : '$instruction$text';
}

const chatMode = Mode(
  'Chat',
  Icons.chat_bubble_outline_rounded,
  '',
  'Type your message',
);
const toUrdu = Mode(
  'English → Urdu',
  Icons.translate_rounded,
  'Translate into Urdu: ',
  'English text to translate',
);
const toEnglish = Mode(
  'Urdu → English',
  Icons.g_translate_rounded,
  'درج ذیل جملے کا انگریزی میں ترجمہ کریں: ',
  'اردو متن یہاں لکھیں',
);
const summarise = Mode(
  'Summarise',
  Icons.short_text_rounded,
  'Summarize in one sentence: ',
  'Paste text to summarise',
);
const modes = [chatMode, toUrdu, toEnglish, summarise];

/// A suggested prompt on the welcome screen, checked against the q4_k_m
/// model: translation and short English tasks are its strongest skills.
class Sample {
  const Sample(this.mode, this.text, {this.label});
  final Mode mode;
  final String text;
  final String? label;
}

const samples = [
  Sample(toEnglish, 'لاہور اپنے کھانوں کے لیے مشہور ہے۔'),
  Sample(toUrdu, 'The weather is very pleasant today.'),
  Sample(
    summarise,
    'The Indus River flows through Pakistan and supports farming across Punjab and Sindh, providing water for millions of people.',
  ),
  Sample(
    chatMode,
    'What is machine learning? Answer in one sentence.',
    label: 'Explain',
  ),
  Sample(chatMode, 'What is the capital of Pakistan?', label: 'Quick fact'),
  Sample(toEnglish, 'آج بارش ہو رہی ہے۔'),
];

class ChatPage extends StatefulWidget {
  const ChatPage({super.key});

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatPageState extends State<ChatPage> {
  final _engine = WaslEngine();
  final _turns = <ChatTurn>[];
  final _input = TextEditingController();
  final _scroll = ScrollController();
  final _focus = FocusNode();
  String? _loadError;
  bool _busy = false;
  Mode _mode = chatMode;

  @override
  void initState() {
    super.initState();
    _engine
        .load()
        .then((_) {
          if (mounted) setState(() {});
        })
        .catchError((Object e) {
          if (mounted) setState(() => _loadError = '$e');
        });
    _input.addListener(() => setState(() {}));
  }

  @override
  void dispose() {
    _engine.dispose();
    _input.dispose();
    _scroll.dispose();
    _focus.dispose();
    super.dispose();
  }

  Future<void> _send([Sample? sample]) async {
    if (sample != null) setState(() => _mode = sample.mode);
    final mode = sample?.mode ?? _mode;
    final text = (sample?.text ?? _input.text).trim();
    if (text.isEmpty || _busy || !_engine.isReady) return;
    _input.clear();
    // iOS can restore the field's text after a keyboard submit; clear again next frame.
    WidgetsBinding.instance.addPostFrameCallback((_) => _input.clear());
    final answer = ChatTurn(fromUser: false);
    setState(() {
      _busy = true;
      _turns.add(
        ChatTurn(
          fromUser: true,
          text: text,
          prompt: mode.instruction.isEmpty ? null : mode.prompt(text),
          mode: mode.instruction.isEmpty ? null : mode.label,
        ),
      );
    });
    final history = List<ChatTurn>.of(_turns);
    setState(() => _turns.add(answer));
    _toBottom();
    try {
      await for (final piece in _engine.reply(
        history,
        onSpeed: (tps) => answer.tokensPerSecond = tps,
      )) {
        setState(() => answer.text += piece);
        _toBottom();
      }
    } catch (e) {
      setState(
        () => answer.text = answer.text.isEmpty ? 'Error: $e' : answer.text,
      );
    } finally {
      setState(() {
        answer.text = answer.text.trim();
        _busy = false;
      });
      _toBottom();
    }
  }

  void _newChat() {
    if (_busy) _engine.stop();
    setState(_turns.clear);
  }

  void _toBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Column(
        children: [
          _Header(
            ready: _engine.isReady,
            onNewChat: _turns.isEmpty ? null : _newChat,
          ),
          Expanded(child: _body()),
          _composer(context),
        ],
      ),
    );
  }

  Widget _body() {
    if (_loadError != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Text(
            'Could not load the model:\n$_loadError',
            textAlign: TextAlign.center,
          ),
        ),
      );
    }
    if (!_engine.isReady) return const _Loading();
    if (_turns.isEmpty) return _Welcome(onPick: _send);
    return ListView.builder(
      controller: _scroll,
      padding: const EdgeInsets.fromLTRB(16, 16, 16, 8),
      itemCount: _turns.length,
      itemBuilder: (_, i) =>
          _Message(turn: _turns[i], streaming: _busy && i == _turns.length - 1),
    );
  }

  Widget _composer(BuildContext context) {
    final urdu = isUrdu(_input.text);
    final canSend = _engine.isReady && (_busy || _input.text.trim().isNotEmpty);
    return Container(
      padding: EdgeInsets.fromLTRB(
        12,
        8,
        12,
        8 + MediaQuery.paddingOf(context).bottom,
      ),
      color: Colors.white,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          SizedBox(
            height: 36,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              itemCount: modes.length,
              separatorBuilder: (_, _) => const SizedBox(width: 8),
              itemBuilder: (_, i) => _ModeChip(
                mode: modes[i],
                selected: modes[i] == _mode,
                onTap: () => setState(() => _mode = modes[i]),
              ),
            ),
          ),
          const SizedBox(height: 8),
          Container(
            padding: const EdgeInsets.fromLTRB(18, 2, 6, 2),
            decoration: BoxDecoration(
              color: _skyTint,
              borderRadius: BorderRadius.circular(16),
            ),
            child: Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _input,
                    focusNode: _focus,
                    enabled: _engine.isReady,
                    minLines: 1,
                    maxLines: 5,
                    textInputAction: TextInputAction.send,
                    onSubmitted: (_) => _send(),
                    textDirection: urdu ? TextDirection.rtl : TextDirection.ltr,
                    style: urdu
                        ? const TextStyle(
                            fontFamily: _urduFace,
                            fontFamilyFallback: _urduFallback,
                            fontSize: 17,
                            height: 1.5,
                            color: _ink,
                          )
                        : const TextStyle(fontSize: 16, color: _ink),
                    decoration: InputDecoration(
                      hintText: _mode.hint,
                      hintStyle: TextStyle(
                        color: _muted,
                        fontFamily: isUrdu(_mode.hint) ? _urduFace : null,
                        fontFamilyFallback: _urduFallback,
                      ),
                      border: InputBorder.none,
                      isDense: true,
                      contentPadding: EdgeInsets.symmetric(vertical: 15),
                    ),
                  ),
                ),
                IconButton(
                  onPressed: canSend ? (_busy ? _engine.stop : _send) : null,
                  icon: Icon(
                    _busy ? Icons.stop_circle_outlined : Icons.send_rounded,
                  ),
                  color: _sky,
                  disabledColor: _muted.withValues(alpha: 0.5),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _ModeChip extends StatelessWidget {
  const _ModeChip({
    required this.mode,
    required this.selected,
    required this.onTap,
  });
  final Mode mode;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: selected ? _sky : _bubbleGrey,
      borderRadius: BorderRadius.circular(18),
      child: InkWell(
        borderRadius: BorderRadius.circular(18),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(mode.icon, size: 16, color: selected ? Colors.white : _ink),
              const SizedBox(width: 6),
              Text(
                mode.label,
                style: TextStyle(
                  fontSize: 13.5,
                  fontWeight: FontWeight.w500,
                  color: selected ? Colors.white : _ink,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _Header extends StatelessWidget {
  const _Header({required this.ready, this.onNewChat});
  final bool ready;
  final VoidCallback? onNewChat;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: EdgeInsets.fromLTRB(
        16,
        MediaQuery.paddingOf(context).top + 6,
        12,
        12,
      ),
      decoration: const BoxDecoration(
        color: Colors.white,
        border: Border(bottom: BorderSide(color: _divider)),
      ),
      child: Row(
        children: [
          const _Avatar(size: 44),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Wasl',
                  style: TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.w600,
                    color: _ink,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  ready ? 'On-device · offline' : 'Loading model…',
                  style: TextStyle(fontSize: 13, color: ready ? _sky : _muted),
                ),
              ],
            ),
          ),
          if (onNewChat != null)
            _SquareButton(icon: Icons.add_comment_outlined, onTap: onNewChat!),
        ],
      ),
    );
  }
}

class _SquareButton extends StatelessWidget {
  const _SquareButton({required this.icon, required this.onTap});
  final IconData icon;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: _skyTint,
      borderRadius: BorderRadius.circular(12),
      child: InkWell(
        borderRadius: BorderRadius.circular(12),
        onTap: onTap,
        child: SizedBox(
          width: 44,
          height: 44,
          child: Icon(icon, color: _ink, size: 22),
        ),
      ),
    );
  }
}

/// Wasl's avatar: a flat sky-blue circle with a W.
class _Avatar extends StatelessWidget {
  const _Avatar({required this.size});
  final double size;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: size,
      height: size,
      decoration: const BoxDecoration(color: _sky, shape: BoxShape.circle),
      alignment: Alignment.center,
      child: Text(
        'W',
        style: TextStyle(
          color: Colors.white,
          fontWeight: FontWeight.w700,
          fontSize: size * 0.45,
          height: 1,
        ),
      ),
    );
  }
}

class _Loading extends StatelessWidget {
  const _Loading();

  @override
  Widget build(BuildContext context) {
    return const Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          SizedBox(
            width: 28,
            height: 28,
            child: CircularProgressIndicator(color: _sky, strokeWidth: 2.5),
          ),
          SizedBox(height: 16),
          Text(
            'Loading Wasl',
            style: TextStyle(color: _ink, fontWeight: FontWeight.w600),
          ),
          SizedBox(height: 4),
          Text(
            '398 MB model, no internet needed',
            style: TextStyle(color: _muted, fontSize: 13),
          ),
        ],
      ),
    );
  }
}

class _Welcome extends StatelessWidget {
  const _Welcome({required this.onPick});
  final ValueChanged<Sample> onPick;

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.fromLTRB(16, 28, 16, 16),
      children: [
        const Center(child: _Avatar(size: 64)),
        const SizedBox(height: 14),
        const Text(
          'Wasl',
          textAlign: TextAlign.center,
          style: TextStyle(
            fontSize: 26,
            fontWeight: FontWeight.w700,
            color: _ink,
          ),
        ),
        const SizedBox(height: 6),
        const Text(
          'Urdu and English assistant, running entirely on this phone.',
          textAlign: TextAlign.center,
          style: TextStyle(color: _muted, fontSize: 15, height: 1.4),
        ),
        const SizedBox(height: 28),
        const Padding(
          padding: EdgeInsets.only(left: 4, bottom: 8),
          child: Text(
            'Try asking',
            style: TextStyle(
              fontSize: 20,
              fontWeight: FontWeight.w700,
              color: _ink,
            ),
          ),
        ),
        for (final s in samples) _SampleRow(sample: s, onTap: () => onPick(s)),
      ],
    );
  }
}

class _SampleRow extends StatelessWidget {
  const _SampleRow({required this.sample, required this.onTap});
  final Sample sample;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      borderRadius: BorderRadius.circular(12),
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
        child: Row(
          children: [
            Container(
              width: 46,
              height: 46,
              decoration: const BoxDecoration(
                color: _skyTint,
                shape: BoxShape.circle,
              ),
              child: Icon(sample.mode.icon, color: _sky, size: 22),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    sample.label ?? sample.mode.label,
                    style: const TextStyle(
                      fontSize: 16,
                      fontWeight: FontWeight.w500,
                      color: _ink,
                    ),
                  ),
                  const SizedBox(height: 2),
                  _BidiText(
                    text: sample.text,
                    size: 14,
                    color: _muted,
                    maxLines: 1,
                  ),
                ],
              ),
            ),
            const Icon(Icons.chevron_right_rounded, color: _muted),
          ],
        ),
      ),
    );
  }
}

/// Text set right to left (system Unicode Urdu font) when it is Urdu.
class _BidiText extends StatelessWidget {
  const _BidiText({
    required this.text,
    this.size = 16,
    this.color = _ink,
    this.maxLines,
  });
  final String text;
  final double size;
  final Color color;
  final int? maxLines;

  @override
  Widget build(BuildContext context) {
    final urdu = isUrdu(text);
    return Text(
      text,
      maxLines: maxLines,
      overflow: maxLines == null ? null : TextOverflow.ellipsis,
      textDirection: urdu ? TextDirection.rtl : TextDirection.ltr,
      textAlign: urdu ? TextAlign.right : TextAlign.left,
      style: urdu
          ? TextStyle(
              fontFamily: _urduFace,
              fontFamilyFallback: _urduFallback,
              fontSize: size + 1,
              height: 1.5,
              color: color,
            )
          : TextStyle(fontSize: size, height: 1.4, color: color),
    );
  }
}

String _clock(DateTime t) {
  final h = t.hour % 12 == 0 ? 12 : t.hour % 12;
  final m = t.minute.toString().padLeft(2, '0');
  return '$h:$m${t.hour < 12 ? 'AM' : 'PM'}';
}

class _Message extends StatelessWidget {
  const _Message({required this.turn, required this.streaming});
  final ChatTurn turn;
  final bool streaming;

  @override
  Widget build(BuildContext context) {
    final user = turn.fromUser;
    final fg = user ? Colors.white : _ink;
    final meta = user ? Colors.white.withValues(alpha: 0.8) : _muted;
    final tps = turn.tokensPerSecond;
    final stamp = [
      if (!user && !streaming && tps != null) '${tps.toStringAsFixed(0)} tok/s',
      _clock(turn.at),
    ].join(' · ');
    return Align(
      alignment: user ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        constraints: BoxConstraints(
          maxWidth: MediaQuery.sizeOf(context).width * 0.75,
        ),
        margin: const EdgeInsets.only(bottom: 10),
        padding: const EdgeInsets.fromLTRB(14, 10, 14, 8),
        decoration: BoxDecoration(
          color: user ? _sky : _bubbleGrey,
          borderRadius: BorderRadius.circular(16),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.end,
          mainAxisSize: MainAxisSize.min,
          children: [
            if (turn.mode != null)
              Padding(
                padding: const EdgeInsets.only(bottom: 4),
                child: Text(
                  turn.mode!,
                  style: TextStyle(
                    fontSize: 11.5,
                    fontWeight: FontWeight.w600,
                    color: meta,
                  ),
                ),
              ),
            if (turn.text.isEmpty && streaming)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 4),
                child: SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: _muted,
                  ),
                ),
              )
            else
              _BidiText(text: turn.text, color: fg),
            const SizedBox(height: 4),
            Text(stamp, style: TextStyle(fontSize: 11, color: meta)),
          ],
        ),
      ),
    );
  }
}
