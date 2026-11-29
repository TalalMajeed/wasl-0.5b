#!/usr/bin/env python3
"""
analyze.py - Part C analysis of the trained tokenizer.

    python -m wasl.tokenizer.analyze --tokenizer src/wasl/tokenizer/urdu_bpe_50k.json \
        --train data/clean/train.txt --test data/clean/test.txt --out report/analysis

Writes analysis.json plus PNG plots for tokenizer analysis.
tiktoken (gpt2, o200k_base) and tokenizers (xlm-roberta-base) are used for
comparison only, as the assignment allows.
"""
import argparse, json, os, sys, unicodedata
from collections import Counter

import numpy as np
import regex

from wasl.paths import ROOT  # noqa: E402
ROOT = str(ROOT)
from wasl.tokenizer.bpe import BPETokenizer, SPECIAL  # noqa: E402

# ------------------------------------------------------------ seven hand-picked inputs
INPUTS = {
    "news": "وزیراعظم نے کہا ہے کہ حکومت معاشی استحکام کے لیے تمام ضروری اقدامات کر رہی ہے اور آئندہ مالی سال کے بجٹ میں عوام کو ریلیف فراہم کیا جائے گا۔ وفاقی وزیر خزانہ نے بتایا کہ مہنگائی کی شرح میں کمی آئی ہے اور برآمدات میں اضافہ ہوا ہے۔",
    "poetry": "ستاروں سے آگے جہاں اور بھی ہیں\nابھی عشق کے امتحاں اور بھی ہیں\nتہی زندگی سے نہیں یہ فضائیں\nیہاں سینکڑوں کارواں اور بھی ہیں\nقناعت نہ کر عالمِ رنگ و بو پر\nچمن اور بھی آشیاں اور بھی ہیں",
    "urdu_english_mix": "میں نے کل اپنا laptop update کیا اور Windows کی نئی version install کی، لیکن WiFi driver کام نہیں کر رہا۔ اب customer support کو email کرنا پڑے گا۔",
    "roman_urdu": "Mujhe kal subah jaldi uthna hai kyunke office mein meeting hai. Agar tum free ho to sham ko chai peene chalte hain, bohat din ho gaye mile hue.",
    "numbers_dates": "پاکستان 14 اگست 1947ء کو آزاد ہوا۔ 2023ء کی مردم شماری کے مطابق آبادی 24 کروڑ 14 لاکھ سے زیادہ ہے۔ ڈالر کی قیمت 278.50 روپے اور شرح سود 22% رہی۔ اجلاس 3:30 بجے، 05/10/2026 کو ہوگا۔",
    "diacritics": "اَلْحَمْدُ لِلّٰہِ رَبِّ الْعٰلَمِیْنَ۔ اُردُو زَبان مِیں حَرَکات کا اِستِعمال عام طَور پر شاعِری اور مَذہَبی مَتن میں ہوتا ہے۔",
    "personal_names": "محمد طلال مجید، سعد خان، فاطمہ جناح، علامہ محمد اقبال، فیض احمد فیض، عبدالستار ایدھی، ملالہ یوسفزئی، ارفع کریم، عمران خان اور بے نظیر بھٹو۔",
}

BAD_INPUTS = {
    "unnormalised_arabic_codepoints": "كيا آپ كو يہ كتاب پسند ہے؟ (Arabic ك U+0643 and ي U+064A typed in place of Urdu ک and ی)",
    "urdu_digits": "۲۰۲۴ء میں ۱۲ لاکھ ۳۴ ہزار ۵۶۷ افراد نے ووٹ ڈالے۔",
    "roman_urdu": INPUTS["roman_urdu"],
    "diacritics": INPUTS["diacritics"],
    "zwnj_words": "می‌خواہم اور ہم‌وطن جیسے الفاظ میں zero-width non-joiner آتا ہے۔",
}

WORD_RE = regex.compile(r"\S+")
LETTER_WORD = regex.compile(r"^ ?[\p{L}\p{M}]+$")


def n_words(text):
    return len(WORD_RE.findall(text))


def load_comparators():
    comps = {}
    try:
        import tiktoken
        g2 = tiktoken.get_encoding("gpt2"); o2 = tiktoken.get_encoding("o200k_base")
        comps["GPT-2 (tiktoken gpt2)"] = lambda s: len(g2.encode(s, disallowed_special=()))
        comps["GPT-4o (tiktoken o200k_base)"] = lambda s: len(o2.encode(s, disallowed_special=()))
    except Exception as e:
        print("tiktoken unavailable:", e)
    try:
        from tokenizers import Tokenizer
        p = os.path.join(ROOT, "data", "external", "xlm-roberta-base.tokenizer.json")
        if os.path.exists(p):
            xlmr = Tokenizer.from_file(p)
            comps["XLM-R (SentencePiece, 250k)"] = lambda s: len(xlmr.encode(s, add_special_tokens=False).ids)
    except Exception as e:
        print("tokenizers unavailable:", e)
    return comps


def token_kind(tok, i):
    b = tok.vocab[i]
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid-utf8", b.decode("utf-8", "backslashreplace")
    core = s[1:] if s.startswith(" ") else s
    if len(core) == 1 and len(core.encode("utf-8")) == 2:
        return "two-byte letter" + (" (+space)" if s.startswith(" ") else ""), s
    return "text", s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdu_bpe_50k.json"))
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "clean", "train.txt"))
    ap.add_argument("--test", default=os.path.join(ROOT, "data", "clean", "test.txt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "analysis"))
    ap.add_argument("--train-sample-mb", type=float, default=200, help="MB of train.txt used for the whole-word check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = BPETokenizer.load(args.tokenizer)
    res = {"vocab_size": tok.vocab_size, "num_merges": len(tok.merges)}

    # ---------------- Q1: what did the merges learn -----------------------------
    idx = list(range(1, 51)) + list(range(5000, len(tok.merges) + 1, 5000))
    rows = []
    for k in idx:
        a, b = tok.merges[k - 1]
        kind, s = token_kind(tok, 256 + k)
        rows.append({"merge": k, "id": 256 + k, "left": tok.token_str(a), "right": tok.token_str(b),
                     "token": s, "kind": kind, "bytes": len(tok.vocab[256 + k])})
    res["merge_table"] = rows
    early = rows[:50]
    res["early_two_byte_letters"] = [r["merge"] for r in early if r["kind"].startswith("two-byte letter")]
    res["early_invalid_utf8"] = [r["merge"] for r in early if r["kind"] == "invalid-utf8"]

    # whole-word check: first merged token equal to a complete pre-token of the corpus
    print("counting words in a train sample for the whole-word check", flush=True)
    with open(args.train, encoding="utf-8") as f:
        sample = f.read(int(args.train_sample_mb * 1e6))
    wc = tok.word_counts(sample)
    first_word = None
    for k in range(1, len(tok.merges) + 1):
        s = tok.token_str(256 + k)
        if s.startswith(" ") and LETTER_WORD.match(s) and len(s.strip()) >= 2 and wc.get(s, 0) >= 100:
            first_word = {"merge": k, "token": s, "count_in_sample": wc[s]}
            break
    res["first_whole_word"] = first_word
    # how many merged tokens are complete words
    whole = sum(1 for k in range(1, len(tok.merges) + 1) if wc.get(tok.token_str(256 + k), 0) > 0)
    res["merged_tokens_that_are_whole_words"] = whole
    kinds = Counter(token_kind(tok, 256 + k)[0].split(" (")[0] for k in range(1, len(tok.merges) + 1))
    res["token_kinds_all"] = dict(kinds)

    longest = sorted(range(257, tok.vocab_size), key=lambda i: (-len(tok.vocab[i]), i))[:20]
    res["longest_tokens"] = [{"id": i, "bytes": len(tok.vocab[i]), "chars": len(tok.token_str(i)), "token": tok.token_str(i)} for i in longest]

    # plot: mean token length (bytes and chars) per 1000 merges
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Times New Roman"
    blens = np.array([len(tok.vocab[257 + i]) for i in range(len(tok.merges))])
    clens = np.array([len(tok.token_str(257 + i)) for i in range(len(tok.merges))])
    step = 1000
    xs = np.arange(0, len(blens), step)
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.plot(xs + step / 2, [blens[i:i + step].mean() for i in xs], color="#1f4e79", label="bytes per token")
    ax.plot(xs + step / 2, [clens[i:i + step].mean() for i in xs], color="#c0504d", label="characters per token")
    ax.set_xlabel("merge index"); ax.set_ylabel("mean length"); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "token_length_vs_merge.png"), dpi=200); plt.close(fig)

    # ---------------- Q2: comparison with other tokenizers ----------------------
    comps = load_comparators()
    ours = lambda s: len(tok.encode(s))
    all_tok = {"Ours (Urdu BPE 50k)": ours, **comps}
    test_text = open(args.test, encoding="utf-8").read()
    test_docs = [d for d in test_text.split(SPECIAL) if d.strip()]
    test_join = "\n".join(test_docs)
    tw = n_words(test_join); tb = len(test_join.encode("utf-8"))
    comparison = {"test.txt": {"words": tw, "bytes": tb}}
    for name, fn in all_tok.items():
        n = sum(fn(d) for d in test_docs)
        comparison["test.txt"][name] = {"tokens": n, "tokens_per_word": n / tw, "bytes_per_token": tb / n}
        print(f"test.txt {name}: {n} tokens, {n/tw:.3f} tok/word", flush=True)
    for key, text in INPUTS.items():
        w = n_words(text); comparison[key] = {"words": w, "bytes": len(text.encode("utf-8")), "text": text}
        for name, fn in all_tok.items():
            n = fn(text); comparison[key][name] = {"tokens": n, "tokens_per_word": n / w}
    res["comparison"] = comparison
    res["tokenizer_names"] = list(all_tok)

    # bar plot of tokens per word
    labels = ["test.txt"] + list(INPUTS)
    names = list(all_tok)
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    width = 0.8 / len(names)
    colors = ["#1f4e79", "#c0504d", "#9bbb59", "#8064a2"]
    for j, name in enumerate(names):
        vals = [comparison[l][name]["tokens_per_word"] for l in labels]
        ax.bar(np.arange(len(labels)) + j * width, vals, width, label=name.split(" (")[0], color=colors[j % len(colors)])
    ax.set_xticks(np.arange(len(labels)) + width * (len(names) - 1) / 2)
    ax.set_xticklabels([l.replace("_", " ") for l in labels], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("tokens per word"); ax.grid(axis="y", alpha=.3); ax.legend(frameon=False, fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "tokens_per_word.png"), dpi=200); plt.close(fig)

    # example segmentation of a short news sentence, ours vs gpt2
    seg_text = "پاکستان کی قومی زبان اردو ہے۔"
    res["segmentation_example"] = {"text": seg_text, "ours": [tok.token_str(i) for i in tok.encode(seg_text)]}
    try:
        import tiktoken
        g2 = tiktoken.get_encoding("gpt2")
        res["segmentation_example"]["gpt2"] = [g2.decode_single_token_bytes(i).decode("utf-8", "backslashreplace") for i in g2.encode(seg_text)]
        o2 = tiktoken.get_encoding("o200k_base")
        res["segmentation_example"]["o200k"] = [o2.decode_single_token_bytes(i).decode("utf-8", "backslashreplace") for i in o2.encode(seg_text)]
    except Exception:
        pass

    # ---------------- Q3: inputs handled badly ----------------------------------
    bad = {}
    for key, text in BAD_INPUTS.items():
        ids = tok.encode(text)
        bad[key] = {"text": text, "words": n_words(text), "tokens": len(ids), "tokens_per_word": len(ids) / n_words(text),
                    "pieces": [tok.token_str(i) for i in ids][:60]}
    res["bad_inputs"] = bad
    # same inputs after normalisation (shows the fix for the code-point cases)
    from wasl.data.normalize import normalize
    res["bad_inputs_normalized"] = {k: {"tokens": len(tok.encode(normalize(v["text"]))), "words": n_words(normalize(v["text"]))} for k, v in bad.items()}

    # lossless check on test documents
    ok = all(tok.decode(tok.encode(d)) == d for d in test_docs[:300])
    res["lossless_on_test_docs"] = ok
    with open(os.path.join(args.out, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("first whole word:", first_word)
    print("longest:", [t["token"] for t in res["longest_tokens"][:5]])
    print("lossless on test docs:", ok)


if __name__ == "__main__":
    main()
