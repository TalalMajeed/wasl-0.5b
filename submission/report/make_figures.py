"""Black-and-white figures for the Wasl-0.5B report, in the style of the OS report:
plain boxes and arrows, Arial, no titles inside the images."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

EXP = Path(sys.argv[1])  # .../Wasl-0.5B/experiments
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220})
STOP = EXP / "wasl-v1-stop"


def box(ax, x, y, w, h, text, size=14):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=1.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, lw=1.8, color="black"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)


# Figure: training pipeline
fig, ax = canvas(11, 3.4)
bw, bh, y = 17, 11, 14
xs = [2, 24, 46, 68, 90]
labels = ["Qwen2.5-0.5B\nbase", "Continual\npre-training\n(LoRA)", "Supervised\nfine-tuning\n(ChatML)",
          "Wasl-0.5B\n(merged)", "FP16 GGUF\nfor deployment"]
for x, t in zip(xs, labels):
    box(ax, x, y, bw, bh, t, 13)
for a, b in zip(xs, xs[1:]):
    arrow(ax, a + bw, y + bh / 2, b, y + bh / 2)
ax.text(xs[1] + bw / 2, 5.5, "A1 Urdu corpus\n+ FineWeb replay", ha="center", fontsize=12)
ax.text(xs[2] + bw / 2, 5.5, "urdu-instruct, Aya,\nalpaca-cleaned", ha="center", fontsize=12)
ax.text(xs[4] + bw / 2, 5.5, "llama.cpp,\noffline", ha="center", fontsize=12)
for x in (xs[1], xs[2], xs[4]):
    arrow(ax, x + bw / 2, 11.2, x + bw / 2, y)
save(fig, "diag-pipeline.png")

# Figure: CPT validation loss (Urdu and English) for the four mixes
styles = {"cpt_u50": ("-", "o"), "cpt_u75": ("--", "s"), "cpt_u90": ("-.", "^"), "cpt_u100": (":", "D")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for run, (ls, mk) in styles.items():
    h = json.loads((STOP / "outputs/train" / run / "log_history.json").read_text())["log_history"]
    for ax, key in zip(axes, ("eval_urdu_loss", "eval_english_loss")):
        pts = [(r["step"], r[key]) for r in h if key in r]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker=mk, ms=4, color="black", lw=1.4,
                label=f"{run.split('_u')[1]}% Urdu")
axes[0].set_ylabel("Urdu validation loss")
axes[1].set_ylabel("English validation loss")
for ax in axes:
    ax.set_xlabel("Optimizer step")
axes[0].legend(frameon=False)
fig.tight_layout()
save(fig, "chart-cpt-loss.png")

# Figure: SFT loss for both SFT runs
fig, ax = plt.subplots(figsize=(11, 3.6))
for run, ls, lab in (("sft_cpt_u75", "-", "CPT then SFT"), ("sft_base", "--", "Direct SFT")):
    h = json.loads((STOP / "outputs/train" / run / "log_history.json").read_text())["log_history"]
    tr = [(r["step"], r["loss"]) for r in h if "loss" in r and r.get("step", 0) > 0]
    ev = [(r["step"], r["eval_loss"]) for r in h if "eval_loss" in r]
    ax.plot([p[0] for p in tr], [p[1] for p in tr], ls, color="0.6", lw=1, label=f"{lab}, train")
    ax.plot([p[0] for p in ev], [p[1] for p in ev], ls, marker="o", ms=4, color="black", lw=1.6, label=f"{lab}, validation")
ax.set_xlabel("Optimizer step")
ax.set_ylabel("Loss (assistant tokens)")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
save(fig, "chart-sft-loss.png")

# Figure: question 1, test perplexity against Urdu share
share = [50, 75, 90, 100]
ppl = {r: json.loads((STOP / "outputs/ppl" / f"cpt_u{r}.json").read_text()) for r in share}
base = json.loads((STOP / "outputs/ppl/base.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, lang, lab in zip(axes, ("urdu", "english"), ("Urdu test perplexity", "English test perplexity")):
    ys = [ppl[s][lang]["ppl"] for s in share]
    ax.plot(share, ys, "-o", color="black", lw=1.6)
    for s, v in zip(share, ys):
        ax.annotate(f"{v:.2f}", (s, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=11)
    ax.axhline(base[lang]["ppl"], color="black", ls=":", lw=1.2)
    ax.text(99.5, base[lang]["ppl"], f"base {base[lang]['ppl']:.2f}", va="bottom", ha="right", fontsize=11)
    ax.set_xticks(share)
    ax.set_xlabel("Urdu share of CPT tokens (%)")
    ax.set_ylabel(lab)
axes[0].set_ylim(0, 15)
axes[1].set_ylim(19, 23)
fig.tight_layout()
save(fig, "chart-q1-ppl.png")

# Figure: judge score by task and prompt language
rank = json.loads((EXP / "wasl-v1-six-models/ranking.json").read_text())["models"]
models = [("base", "Base"), ("instruct", "Instruct"), ("sft_base", "Direct SFT"), ("sft_cpt_u75", "CPT then SFT")]
cells = [("qa/ur", "QA\nUrdu"), ("qa/en", "QA\nEnglish"), ("summarization/ur", "Summary\nUrdu"),
         ("summarization/en", "Summary\nEnglish"), ("translation/ur", "Translate\nUr→En"),
         ("translation/en", "Translate\nEn→Ur")]
fills = ["white", "0.85", "0.6", "0.25"]
fig, ax = plt.subplots(figsize=(11, 4))
w = 0.2
for i, (m, lab) in enumerate(models):
    vals = [rank[m][c]["overall"] for c, _ in cells]
    ax.bar([j + (i - 1.5) * w for j in range(len(cells))], vals, w, color=fills[i], edgecolor="black", lw=1, label=lab)
ax.set_xticks(range(len(cells)))
ax.set_xticklabels([c[1] for c in cells])
ax.set_ylabel("Judge score (1-10)")
ax.legend(frameon=False, ncol=4, loc="upper left")
ax.set_ylim(0, 8)
fig.tight_layout()
save(fig, "chart-judge.png")

# Figure: Flutter app architecture
fig, ax = canvas(11, 3)
y, bh = 9, 12
items = [(1, 20, "Flutter UI\n(Urdu RTL)"), (26, 20, "llamadart\n(Dart FFI)"), (51, 22, "llama.cpp\n(CPU or Metal)"),
         (79, 30, "wasl-0.5b-f16.gguf\nin the app bundle")]
for x, w, t in items:
    box(ax, x, y, w, bh, t, 13)
for (x1, w1, _), (x2, _, _) in zip(items, items[1:]):
    arrow(ax, x1 + w1, y + bh / 2, x2, y + bh / 2)
ax.text(55, 2.5, "Everything runs on the phone: no network calls after installation", ha="center", fontsize=12)
save(fig, "diag-app.png")

# Figure: quantisation trade-off (only once results.json exists)
q = Path(__file__).with_name("quant-results.json")
if q.exists():
    v = json.loads(q.read_text())["variants"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [x["type"].upper() for x in v]
    axes[0].bar(names, [x["size_mb"] for x in v], 0.55, color="0.8", edgecolor="black")
    for i, x in enumerate(v):
        axes[0].text(i, x["size_mb"] + 15, f"{x['size_mb']:.0f}", ha="center", fontsize=11)
    axes[0].set_ylabel("File size (MB)")
    axes[1].plot(names, [x["urdu_ppl"] for x in v], "-o", color="black", label="Urdu")
    axes[1].plot(names, [x["english_ppl"] for x in v], "--s", color="black", label="English")
    axes[1].set_ylabel("Perplexity (llama.cpp)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "chart-quant.png")
print("figures in", OUT)
