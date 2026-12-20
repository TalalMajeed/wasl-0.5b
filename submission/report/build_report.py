"""Build the Wasl-0.5B technical report as .docx, reusing the CS-333 OS report as
the template: its cover page, styles, page border, footer and the exact
paragraph, list, figure, caption, table and reference formatting are copied
from that file's own elements.

Usage: build_report.py <os-report.docx> <experiments dir> <figures dir> <out.docx>"""
import copy
import json
import re
import sys
from pathlib import Path

import docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import qn
from docx.shared import Emu
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image

TEMPLATE, EXP, FIGS, OUT = (Path(a) for a in sys.argv[1:5])
STOP = EXP / "wasl-v1-stop"
d = docx.Document(TEMPLATE)
body = d.element.body
els = list(body.iterchildren())
EX = {k: copy.deepcopy(els[i]) for k, i in dict(
    h=18, p=19, b0=20, b1=26, img=37, cap=38, gap=33, tbl=32, ref=123, code=55).items()}
COVER_END = 16  # elements before this index are the cover page (and its page break)
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
ANNEX_LINKS = (
    ("GitHub repository", "https://github.com/TalalMajeed/wasl-0.5b"),
    ("Wasl-0.5B Transformers weights", "https://huggingface.co/SadCan/Wasl-0.5B"),
    ("Continual pre-training checkpoint", "https://huggingface.co/SadCan/Wasl-0.5B-CPT"),
    ("FP16 GGUF weights", "https://huggingface.co/SadCan/Wasl-0.5B-GGUF/blob/main/wasl-0.5b-f16.gguf"),
    ("Research adapters, including loop-trained LoRA", "https://huggingface.co/SadCan/Wasl-0.5B-Research"),
    ("Hosted browser demo", "https://huggingface.co/spaces/TalalCoder/Wasl-0.5B-demo"),
    ("Google Drive submission folder", "https://drive.google.com/drive/folders/1hg6urp5AARJOyN65WA-jbz7tp0pbLHSZ"),
)

# ---------------------------------------------------------------- data
ppl = {m: json.loads((STOP / "outputs/ppl" / f"{m}.json").read_text())
       for m in ["base", "instruct", "cpt_u50", "cpt_u75", "cpt_u90", "cpt_u100", "sft_cpt_u75", "sft_base"]}
rank = json.loads((EXP / "wasl-v1-six-models/ranking.json").read_text())
R = rank["models"]
clean = json.loads((STOP.parent / "wasl-v1/data/clean/clean_stats.json").read_text())
sft_stats = json.loads((STOP.parent / "wasl-v1/data/sft/sft_stats.json").read_text())
quant = json.loads(Path(__file__).with_name("quant-results.json").read_text())
mac_f16 = json.loads((EXP / "mac-translation-baseline/baseline-f16.json").read_text())
qv = {v["type"]: v for v in quant["variants"]}
APP_FIGS = [(f, c) for f, c in [
    ("term-quant.png", "Terminal: llama-bench generation speed of the four GGUF builds on the Apple M4"),
    ("app-screens.png", "Wasl app running offline in the iOS simulator: welcome screen with suggested prompts (left); Urdu to English mode, where the user types only the sentence (right)"),
    ("term-flutter.png", "Terminal: bundling the model, testing and building the Flutter app for the iOS simulator"),
] if (FIGS / f).exists()]


def chrf(model):
    rows = [json.loads(l) for l in open(EXP / "wasl-v1-six-models/outputs/judge/auto_metrics.jsonl")]
    vals = [r["chrf"] for r in rows if r["model"] == model and r.get("chrf") is not None]
    return sum(vals) / len(vals)


# ---------------------------------------------------------------- helpers
def _strip_runs(p):
    for child in list(p):
        if child.tag in (qn("w:r"), qn("w:hyperlink"), qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
            p.remove(child)


def _run(p_el, text, bold=False, rtl=False, mono=False):
    r = p_el.makeelement(qn("w:r"), {})
    rpr = r.makeelement(qn("w:rPr"), {})
    if mono:
        f = rpr.makeelement(qn("w:rFonts"), {qn("w:ascii"): "Courier New", qn("w:hAnsi"): "Courier New", qn("w:cs"): "Courier New"})
        rpr.append(f)
    if bold:
        rpr.append(rpr.makeelement(qn("w:b"), {}))
        rpr.append(rpr.makeelement(qn("w:bCs"), {}))
    if rtl:
        rpr.append(rpr.makeelement(qn("w:rtl"), {}))
    r.append(rpr)
    parts = text.split("\t")
    for i, part in enumerate(parts):
        if i:
            r.append(r.makeelement(qn("w:tab"), {}))
        t = r.makeelement(qn("w:t"), {})
        t.text = part
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(t)
    p_el.append(r)


def is_urdu(s):
    return any("؀" <= c <= "ۿ" for c in s)


def _fill(p_el, text):
    """Fill a paragraph from text with **bold** spans."""
    _strip_runs(p_el)
    urdu = is_urdu(text) and not re.search(r"[A-Za-z]{3}", text)
    if urdu:
        ppr = p_el.find(qn("w:pPr"))
        if ppr is None:
            ppr = p_el.makeelement(qn("w:pPr"), {})
            p_el.insert(0, ppr)
        ppr.insert(0, ppr.makeelement(qn("w:bidi"), {}))
    for i, seg in enumerate(re.split(r"\*\*", text)):
        if seg:
            _run(p_el, seg, bold=bool(i % 2), rtl=is_urdu(seg) and urdu)


def add(el):
    body.append(el)  # sectPr is re-appended last at save time
    return el


def H(text):
    _fill(e := copy.deepcopy(EX["h"]), f"**{text}**")
    return add(e)


def P(text):
    _fill(e := copy.deepcopy(EX["p"]), text)
    return add(e)


def B(text, level=0):
    _fill(e := copy.deepcopy(EX["b1" if level else "b0"]), text)
    return add(e)


def add_link(paragraph, label, url):
    relationship = d.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = paragraph.makeelement(qn("w:hyperlink"), {qn("r:id"): relationship})
    _run(hyperlink, label)
    properties = hyperlink[0][0]
    properties.append(properties.makeelement(qn("w:u"), {qn("w:val"): "single"}))
    paragraph.append(hyperlink)


def GAP():
    add(copy.deepcopy(EX["gap"]))


FIG_N = [0]


def FIG(png, caption, width_in=7.0):
    e = copy.deepcopy(EX["img"])
    rid, _ = d.part.get_or_add_image(str(FIGS / png))
    blip = e.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
    blip.set(qn("r:embed"), rid)
    w, h = Image.open(FIGS / png).size
    cx = int(Emu(int(width_in * 914400)))
    cy = int(cx * h / w)
    for ext in e.iter():
        if ext.tag.endswith("}extent") or ext.tag.endswith("}ext"):
            if ext.get("cx"):
                ext.set("cx", str(cx))
                ext.set("cy", str(cy))
    FIG_N[0] += 1
    for dp in e.iter("{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"):
        dp.set("id", str(100 + FIG_N[0]))
        dp.set("name", f"Figure {FIG_N[0]}")
    add(e)
    c = copy.deepcopy(EX["cap"])
    _fill(c, f"**Figure {FIG_N[0]}: **{caption}")
    add(c)
    return FIG_N[0]


def TABLE(rows, widths=None):
    """rows[0] is the header. Built from the template table's own row and cell XML."""
    t = copy.deepcopy(EX["tbl"])
    trs = t.findall(qn("w:tr"))
    head_tr, body_tr = trs[0], trs[1]
    for tr in trs:
        t.remove(tr)
    n = len(rows[0])
    widths = widths or [10080 // n] * n
    grid = t.find(qn("w:tblGrid"))
    for gc in list(grid):
        grid.remove(gc)
    for w in widths:
        grid.append(grid.makeelement(qn("w:gridCol"), {qn("w:w"): str(w)}))
    for ri, row in enumerate(rows):
        tr = copy.deepcopy(head_tr if ri == 0 else body_tr)
        tcs = tr.findall(qn("w:tc"))
        proto = tcs[-1]
        for tc in tcs:
            tr.remove(tc)
        for ci, val in enumerate(row):
            tc = copy.deepcopy(proto)
            tc.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), str(widths[ci]))
            ps = tc.findall(qn("w:p"))
            for extra in ps[1:]:
                tc.remove(extra)
            text = f"**{val}**" if ri == 0 else str(val)
            _fill(ps[0], text)
            if ri < len(rows) - 1:  # keep the table on one page
                ppr = ps[0].find(qn("w:pPr"))
                if ppr is None:
                    ppr = ps[0].makeelement(qn("w:pPr"), {})
                    ps[0].insert(0, ppr)
                if ppr.find(qn("w:keepNext")) is None:
                    ppr.insert(0, ppr.makeelement(qn("w:keepNext"), {}))
            tr.append(tc)
        t.append(tr)
    add(t)
    GAP()


def REF(text):
    _fill(e := copy.deepcopy(EX["ref"]), text)
    add(e)


def set_text(el, new):
    p = Paragraph(el, d)
    runs = p.runs
    runs[0].text = new
    for r in runs[1:]:
        r.text = ""


# ---------------------------------------------------------------- cover page
sect = body.find(qn("w:sectPr"))
for el in els[COVER_END:]:
    if el is not sect:
        body.remove(el)
set_text(els[8], "Wasl-0.5B: A Bilingual Urdu-English Compact Language Model")
members = Table(els[12], d)
rows = [("Name", "Qalam"), ("Muhammad Talal Majeed", "481401"), ("Saad Khan", "457796")]
for i, (a, b) in enumerate(rows):
    members.rows[i].cells[0].paragraphs[0].runs[0].text = a
    members.rows[i].cells[1].paragraphs[0].runs[0].text = b
members._tbl.remove(members.rows[3]._tr)
info = Table(els[14], d)
for i, (a, b) in enumerate([("Course", "CS-417 Large Language Models"), ("Instructor", "Dr Naima Iltaf"),
                            ("Project", "Wasl-0.5B (Semester Project)"), ("Date", "15 December 2026"),
                            ("Semester", "Fall 2026")]):
    for cell, val in zip(info.rows[i].cells, (a, b)):
        set_text(cell.paragraphs[0]._p, val)
body.remove(sect)
add(copy.deepcopy(els[16]))
set_text(body[-1], "Wasl-0.5B: Adapting Qwen2.5-0.5B to Urdu and English")
add(copy.deepcopy(els[17]))
set_text(body[-1], "CS-417 Large Language Models, Semester Project, NUST SEECS")

# ---------------------------------------------------------------- content
u, e_ = "urdu", "english"
f16 = qv["f16"]
H("1. Executive Summary:")
P("**Wasl-0.5B** (وصل, \"connection\") is a bilingual Urdu-English assistant built from **Qwen2.5-0.5B** by "
  "**continual pre-training (CPT)** on the Assignment 1 Urdu corpus with an English replay buffer, then **supervised "
  "fine-tuning (SFT)** on Urdu and English instructions in ChatML. Training used LoRA (r = 64) on a free Colab T4. "
  "The browser and Flutter demo builds use the 994 MB FP16 GGUF.")
B(f"Urdu test perplexity fell from {ppl['base'][u]['ppl']:.2f} to {ppl['cpt_u75'][u]['ppl']:.2f} after CPT at 75% Urdu, "
  f"with English unchanged ({ppl['base'][e_]['ppl']:.2f} → {ppl['cpt_u75'][e_]['ppl']:.2f}).")
B("More Urdu in CPT improves Urdu but costs English; 75% Urdu is the best trade-off (Question 1).")
B(f"Both fine-tuned models answer in the right language 60 of 60 times and translate far better than "
  f"Qwen2.5-0.5B-Instruct (chrF {chrf('sft_cpt_u75'):.1f} versus {chrf('instruct'):.1f}). CPT then SFT ties direct SFT "
  "on the judge but has lower Urdu perplexity and fewer hallucinations (Question 2).")
B(f"The FP16 build measured {f16['tokens_per_s']:.0f} tokens/s in llama-bench on an Apple M4. "
  "Local Chrome passed all four presentation prompts with FP16.")
links = B("**Links: **")
add_link(links, "Weights and adapters", "https://huggingface.co/SadCan")
_run(links, " · ")
add_link(links, "Hosted demo", "https://huggingface.co/spaces/TalalCoder/Wasl-0.5B-demo")
_run(links, " · ")
add_link(links, "Google Drive submission", "https://drive.google.com/drive/folders/1hg6urp5AARJOyN65WA-jbz7tp0pbLHSZ")

H("2. Problem and Approach:")
P("Compact open models handle English well but Urdu poorly. The goal is a 0.5B model that speaks Urdu fluently without "
  "forgetting English, follows instructions in both languages and replies in the language it is asked in. Every stage "
  "is a numbered script that reads one experiment configuration and logs its run, so each number here traces to the run "
  "that produced it (Figure 1).")
FIG("diag-pipeline.png", "Wasl-0.5B pipeline from the base model to the phone", 6.0)

H("3. Data:")
st = clean["steps"]
ss = sft_stats["steps"]
P("The Urdu text is the Assignment 1 corpus (Wikipedia, CC-100, two news sites), re-cleaned with HTML and mojibake "
  "repair, Unicode normalisation, a language filter and deduplication; held-out splits were processed first so no "
  "evaluation text is trained on. English replay comes from FineWeb. Each CPT run sees exactly **10.24M tokens**; only "
  "the Urdu share changes (50, 75, 90 or 100%). The Qwen tokenizer needs **3.1 tokens per Urdu word** against 1.3 for "
  f"English. The SFT set has **{sft_stats['train']:,}** conversations ({ss['kept_lang_ur']:,} Urdu, {ss['kept_lang_en']:,} "
  "English) from urdu-instruct, Aya and alpaca-cleaned, with a neutral system prompt so that answering in the user's "
  "language is learned, not instructed.")
TABLE([["Split", "Documents", "Words", "Size (MB)"],
       ["Urdu train", f"{st['urdu_train_docs_out']:,}", f"{st['urdu_train_words_out']:,}", f"{st['urdu_train_bytes_out'] / 1e6:.1f}"],
       ["Urdu validation / test", f"{st['urdu_val_docs_out']:,} / {st['urdu_test_docs_out']:,}",
        f"{st['urdu_val_words_out']:,} / {st['urdu_test_words_out']:,}", f"{st['urdu_val_bytes_out'] / 1e6:.1f} / {st['urdu_test_bytes_out'] / 1e6:.1f}"],
       ["English train", f"{st['english_train_docs_out']:,}", f"{st['english_train_words_out']:,}", f"{st['english_train_bytes_out'] / 1e6:.1f}"]],
      [3200, 2400, 2680, 1800])

H("4. Training Setup:")
TABLE([["Setting", "CPT", "SFT"],
       ["Initial model", "Qwen2.5-0.5B", "cpt_u75, or the base model (control)"],
       ["LoRA rank / alpha / dropout", "64 / 128 / 0.05", "64 / 128 / 0.05"],
       ["Learning rate, schedule", "2e-4, cosine, 3% warm-up", "1e-4, cosine, 3% warm-up"],
       ["Batch, steps (1 epoch)", "32 blocks of 1,024 tokens, 313 per mix", "32 conversations, 2,236"],
       ["Loss", "every token", "assistant tokens only (ChatML)"]],
      [3000, 3540, 3540])
P("Figure 2 shows the CPT validation loss: Urdu loss falls fastest with more Urdu, while English loss rises clearly only "
  "in the 100% run, which has no replay buffer. In SFT, starting from the CPT checkpoint gave a lower validation loss "
  "from the first step (2.02 versus 2.37). Both SFT models at first often failed to emit the end token <|im_end|>; "
  "recalibrating only that token's embedding row (144 updates on 384 examples) fixed this, and all results use the "
  "repaired checkpoints.")
FIG("chart-cpt-loss.png", "CPT validation loss on Urdu (left) and English (right) for the four mixes", 6.5)

H("5. Evaluation and Results:")
P("Perplexity is computed over 262,144 held-out test tokens per language. For the LLM judge, 60 project-written prompts "
  "(QA, summarisation and translation, 10 per task per language) were answered with greedy decoding, and Claude Sonnet "
  "5.5 scored each answer blind to the model name (overall 1 to 10, right language, hallucination); chrF measures "
  "translation against references.")
rows = [["Model", "Urdu PPL", "vs base", "English PPL", "vs base"]]
names = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct", "cpt_u50": "CPT 50% Urdu",
         "cpt_u75": "CPT 75% Urdu", "cpt_u90": "CPT 90% Urdu", "cpt_u100": "CPT 100% Urdu",
         "sft_cpt_u75": "Wasl: CPT then SFT", "sft_base": "Direct SFT"}
for m, lab in names.items():
    bu, be = ppl["base"][u]["ppl"], ppl["base"][e_]["ppl"]
    rows.append([lab, f"{ppl[m][u]['ppl']:.2f}", f"{(ppl[m][u]['ppl'] / bu - 1) * 100:+.1f}%",
                 f"{ppl[m][e_]['ppl']:.2f}", f"{(ppl[m][e_]['ppl'] / be - 1) * 100:+.1f}%"])
TABLE(rows, [3080, 1750, 1750, 1750, 1750])
P("**Question 1: does more Urdu improve Urdu at the expense of English? Yes.** From 50% to 100% Urdu, Urdu perplexity "
  f"drops {(1 - ppl['cpt_u100'][u]['ppl'] / ppl['cpt_u50'][u]['ppl']) * 100:.1f}% but English rises "
  f"{(ppl['cpt_u100'][e_]['ppl'] / ppl['cpt_u50'][e_]['ppl'] - 1) * 100:.1f}% (Figure 3). The gain flattens after 75% "
  "while the English cost grows once replay falls below 10%, so **75% Urdu** was chosen.")
FIG("chart-q1-ppl.png", "Test perplexity against the Urdu share of CPT; the dotted line is the base model", 5.2)
jr = [["Model", "Overall /10", "Urdu", "English", "Right language", "Hallucinated", "chrF"]]
for m, lab in [("base", "Base"), ("instruct", "Instruct"), ("sft_base", "Direct SFT"), ("sft_cpt_u75", "Wasl (CPT then SFT)")]:
    a = R[m]
    jr.append([lab, f"{a['all/all']['overall']:.2f}", f"{a['all/ur']['overall']:.2f}", f"{a['all/en']['overall']:.2f}",
               f"{a['all/all']['language_correct']}/60", f"{a['all/all']['hallucination']}/60", f"{chrf(m):.1f}"])
TABLE(jr, [2580, 1250, 1250, 1300, 1300, 1250, 1150])
P("Fine-tuning lifts the overall score from 1.88 (base) and 2.45 (Instruct) to about 3.4, mostly through Urdu: Instruct "
  f"answered only {R['instruct']['all/ur']['language_correct']} of 30 Urdu prompts in the right language. **Question 2: "
  "does CPT then SFT beat direct SFT? Not on the judge.** The paired difference is -0.05 (95% bootstrap interval -0.60 "
  "to +0.42; 14 wins, 39 ties, 7 losses), but CPT then SFT keeps lower Urdu perplexity "
  f"({ppl['sft_cpt_u75'][u]['ppl']:.2f} versus {ppl['sft_base'][u]['ppl']:.2f}) and hallucinates less "
  f"({R['sft_cpt_u75']['all/all']['hallucination']} versus {R['sft_base']['all/all']['hallucination']}).")

H("6. Failure-Case Analysis:")
P("The judge gave 47 of 60 answers of the final model 4 or below and marked 29 as hallucinated. Typical cases:")
TABLE([["Prompt", "Wasl answer", "Judge"],
       ["Translate into Urdu: The weather is very pleasant today.", "آج موسم بہت خوشگوار ہے۔", "10/10, matches the reference"],
       ["درج ذیل جملے کا انگریزی میں ترجمہ کریں: یہ کتاب میز پر رکھی ہوئی ہے۔", "This book is being read by the moon.", "1/10, the book is on the table"],
       ["پاکستان کا قومی شاعر کون ہے؟", "پاکستان کا قومی شاعر احمد علی جناح ہیں۔", "1/10, invents a person instead of Allama Iqbal"]],
      [3500, 3800, 2780])
B("**Hallucination **is the main failure: a 0.5B model stores little world knowledge, and 10M CPT tokens teach fluency, not facts.")
B("**Code-switching: **none for either Wasl model, against three mixed-script answers from Instruct and five from base.")
B("**Forgetting **is limited: English perplexity rose 4.8% after SFT and English QA improved (4.3 versus 3.2), but "
  "English summaries trail Instruct (3.7 versus 5.8).")

H("7. On-Device Deployment:")
P("The merged model was exported as FP16 GGUF with llama.cpp. Lower precision builds were tested for comparison. "
  "Perplexities share the same llama.cpp windowing. Speeds are from llama-bench on the Apple M4.")
TABLE([["Level", "Size (MB)", "Urdu PPL", "English PPL", "Tokens/s"]] +
      [[v["type"].upper(), f"{v['size_mb']:.0f}", f"{v['urdu_ppl']:.2f}", f"{v['english_ppl']:.2f}", f"{v['tokens_per_s']:.0f}"]
       for v in quant["variants"]], [2000, 2000, 2000, 2080, 2000])
browser = mac_f16["summary"]["browser"]
P(f"The Flutter app in **mobile/** bundles the {f16['size_mb']:.0f} MB FP16 model for offline use through "
  f"llamadart. In local Chrome with Wllama, FP16 stopped naturally on all 20 translation cases. Mean sentence "
  f"chrF was {browser['English → Urdu']['mean_sentence_chrf']:.2f} for English to Urdu and "
  f"{browser['Urdu → English']['mean_sentence_chrf']:.2f} for Urdu to English. The hosted browser demo is "
  "awaiting the FP16 deployment, and the phone build awaits a physical-device test.")
FIG(APP_FIGS[1][0] if len(APP_FIGS) > 1 else "app-screens.png",
    "Earlier Q4 build in the iOS simulator: suggested prompts (left) and Urdu to English mode (right)", 4.4)

H("8. Limitations:")
P("60 judge prompts give wide intervals (about ±0.5) and one seed was trained per model; the CPT budget was small and "
  "Urdu loss was still falling. The model can make factual errors and handles single turns only. The earlier Q4 build "
  "ran in the iOS simulator. FP16 speed and memory use on a physical phone remain unmeasured.")

H("9. Contribution Table:")
TABLE([["Member", "Implementation", "Experiments", "Analysis", "Documentation"],
       ["Muhammad Talal Majeed (481401)", "Pipeline scripts, evaluation and report code, Flutter phone app",
        "Quantisation and on-device measurements", "Quantisation trade-off, app demo", "README, hand-over, this report"],
       ["Saad Khan (457796)", "Stop-token repair, LoRA pilots (scripts 13 to 18)",
        "Colab training, judge evaluation, six-model benchmark, Mac scorecard", "Question 1 and 2 results, failure cases",
        "Experiment reports, handover, Hub releases"]],
      [2300, 2100, 2100, 1800, 1780])

H("10. AI Use and Conclusion:")
P("Codex and Claude Code assisted with coding tasks. Wasl-0.5B shows that a 0.5B model can become "
  "a usable bilingual assistant on a free GPU. CPT with 25% English "
  "replay more than halves Urdu perplexity with little change in English, and both SFT variants used the expected "
  "language on all 60 test prompts. The FP16 demo passed the four curated examples in local Chrome. Translation "
  "fidelity and factual accuracy remain open problems.")

loop = P("**Loop-trained research prototype. **The rank-16 loop-trained LoRA repeated layers 10–13 during prefill and decoding. On 60 bilingual prompts it scored 3.68/10 versus 3.45/10 for the original adapter. The paired 95% interval for the difference was −0.17 to +0.62. The adapters differed in trainable layer coverage and inference depth, so the comparison cannot isolate the effect of looping. The demo uses the stop-calibrated checkpoint at native depth. ")
add_link(loop, "Six-model benchmark", "https://github.com/TalalMajeed/wasl-0.5b/blob/main/experiments/wasl-v1-six-models/ranking.md")

H("11. References:")
for i, ref in enumerate([
        "Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.",
        "E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.",
        "G. Penedo et al. The FineWeb Datasets. NeurIPS Datasets and Benchmarks, 2024.",
        "S. Singh et al. Aya Dataset: An Open-Access Collection for Multilingual Instruction Tuning. ACL 2024.",
        "M. Popović. chrF: character n-gram F-score for automatic MT evaluation. WMT 2015.",
        "G. Gerganov et al. llama.cpp. https://github.com/ggml-org/llama.cpp"], 1):
    REF(f"[{i}]\t{ref}")

annex = H("ANNEX A")
Paragraph(annex, d).paragraph_format.page_break_before = True
P("Project resources")
for label, url in ANNEX_LINKS:
    add_link(B(""), label, url)

body.append(sect)

# footer: same layout, new course and title
for sec in d.sections:
    for para in sec.footer.paragraphs:
        for run in para.runs:
            new = {"CS333": "CS417", "Gp-A3": "Semester Project", "M15: Pingpong and Pipe Sieve": "Wasl-0.5B"}.get(run.text)
            if new:
                run.text = new
d.core_properties.title = "Wasl-0.5B: Adapting Qwen2.5-0.5B to Urdu and English"
d.core_properties.author = "Muhammad Talal Majeed"
d.save(OUT)
print("saved", OUT, "figures:", FIG_N[0])
