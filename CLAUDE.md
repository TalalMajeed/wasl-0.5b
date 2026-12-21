# CLAUDE.md · Wasl-0.5B

Read this whole file before touching the repository. It is the hand-over for
whoever runs the experiments (Saad Khan, or Saad's coding agent) and the
standing rules for anyone who changes the code.

## 0. Who does what (read first)

| Who | Owns |
|---|---|
| **Saad Khan** (GitHub `saadkhan10123`) | **Runs every experiment**: `wasl-v1` (section 6) and the extra experiments worth adding. Commits each experiment folder (config, run log, outputs, report.html). **Uploads the final weights to Google Drive** and shares the folder with Talal: the merged `sft_cpt_u75` model folder (Wasl-0.5B) and `cpt_u75`, as a zip each. **Runs the quantisation** (`scripts/11_quantize.py`, section 9) and uploads the GGUF files (f16, q8_0, q4_k_m, q4_0) to the same Drive folder. Uploads the weights to the Hugging Face Hub once Talal says go (section 8). |
| **Muhammad Talal Majeed** (GitHub `TalalMajeed`) | Everything after the GGUF files are on Drive: the phone app (Flutter or similar) and its compilation, the on-device demo, and the final presentation. |
| Both | The 4-6 page technical report (section 10) and the slides. |

When Saad finishes, the hand-back to Talal is: a Drive link containing
`Wasl-0.5B/` (merged HF model), `Wasl-0.5B-CPT/`, `gguf/*.gguf`, and the pushed
`experiments/wasl-v1/` with its `report.html`. Saad: tell Talal the link and
the commit hash.

## Current project status

The full Mac and Colab experiment record is now in the repository. Start with the
[full training run](experiments/wasl-v1/report.html),
[stop-token calibration](experiments/wasl-v1-stop/report.html),
[six-model benchmark](experiments/wasl-v1-six-models/ranking.md), and
[source-checked summarization experiments](experiments/wasl-source-check/README.md).
The final [technical report](submission/CS417_Wasl-0.5B_Report.pdf),
[Flutter app](mobile/README.md), and [demos](demo/README.md) are available.
Saad maintains the [model releases and research adapters](https://huggingface.co/SadCan/models).
The browser and Flutter source builds use FP16. See the [Mac scorecards](experiments/mac-translation-baseline/report.md)
and [demo walkthrough](demo/README.md#presentation-walkthrough).
The run instructions below are retained for reproduction.

## 1. What this project is

CS-417 Large Language Models, NUST SEECS, semester group project.
Team: **Muhammad Talal Majeed** (CMS 481401) and **Saad Khan** (CMS 457796).
The specification is `submission/Semester Project.pdf`; read it.

Goal: turn the compact base model **Qwen/Qwen2.5-0.5B** into **Wasl-0.5B**
(وصل, "connection": it connects Urdu and English), a bilingual Urdu-English
instruction-following assistant, in two stages:

1. **Continual pre-training (CPT)** on the Urdu corpus we collected in
   Assignment 01, mixed with a 20-30 % English replay buffer (FineWeb) so the
   model does not forget English.
2. **Supervised fine-tuning (SFT)** in ChatML on Urdu and English instructions,
   so it follows instructions and answers in the language it is asked in.

Then evaluate against the untouched base model and the official
Qwen2.5-0.5B-Instruct, answer two research questions with controlled
experiments, publish the weights, write a 4-6 page report and give a live demo.

**Extra goal from Talal (not in the spec, but required):** the final
presentation and report must amaze the class. The planned showpiece is Wasl
packaged as a 994 MB F16 GGUF running **offline on a phone** in a live demo,
backed by a measured quantisation ablation (section 9). Saad produces the
GGUF files; Talal builds the app.

## 2. The specification, mapped to this repository

| Spec item | Where it lives | Status |
|---|---|---|
| Clean, dedup, normalise the A1 Urdu corpus (HTML, noisy chars, malformed Unicode) | `src/wasl/data/clean.py` via `scripts/01_transform_dataset.py` | done, verified in `smoke` |
| 20-30 % English replay buffer (FineWeb or Wikipedia) | `src/wasl/data/download.py` (FineWeb sample-10BT), `src/wasl/data/mix.py` | done; `cpt_u75` = 25 % English |
| Bilingual SFT set (open Urdu instructions + English instructions) | `src/wasl/data/sft.py` via `scripts/03_build_sft_dataset.py` | done |
| CPT of Qwen2.5-0.5B, next-token prediction, LoRA or full FT, train/val loss curves | `src/wasl/train/cpt.py` via `scripts/04_train_cpt.py` | done, verified in `smoke` |
| SFT with a standard chat template (ChatML), language consistency | `src/wasl/train/sft.py`, `src/wasl/chat.py` via `scripts/05_train_sft.py` | done, verified in `smoke` |
| PPL on held-out Urdu before and after CPT | `src/wasl/eval/perplexity.py` via `scripts/06_evaluate_perplexity.py` | done, verified in `smoke` |
| LLM-as-a-judge on 50+ bilingual prompts (QA, summarisation, translation) vs base and Instruct | `src/wasl/eval/prompts_v1.jsonl` (60 prompts), `generate.py`, `judge.py` via scripts 07, 08 | done; judge needs an API key (see 7) |
| Q1: more Urdu → better Urdu, worse English? | `experiments/wasl-v1`: `cpt_u50/75/90/100`, report section "Question 1" | complete |
| Q2: CPT→SFT vs direct SFT? | `experiments/wasl-v1`: `sft_cpt_u75` vs `sft_base`, report section "Question 2" | complete |
| Deliverable 1: clean reproducible code (transformers, peft, trl) | this repository | done |
| Deliverable 2: weights on the Hugging Face Hub | `scripts/10_publish_to_hub.py` | [published](https://huggingface.co/SadCan/Wasl-0.5B) |
| Deliverable 3: 4-6 page technical report | `submission/` (see section 10) | [published in the repository](submission/CS417_Wasl-0.5B_Report.pdf) |
| Deliverable 4: live demo (Gradio or Streamlit) | `scripts/12_launch_demo.py` | done (Gradio) |
| Stretch: on-device phone demo | `scripts/11_quantize.py` (Saad) + a phone app (Talal), section 9 | [quantization results](submission/report/quant-results.json) and [app](mobile/README.md) available |

## 3. Repository layout and the rules that keep it clean

```
scripts/          numbered, THIN entry points (argument parsing + one call into src/)
src/wasl/         all implementation
  config.py       Pydantic schema of experiments/<name>/config.yaml (every knob lives here)
  paths.py        every path; scripts never build paths by hand
  runlog.py       step(): appends one line per script run to run_log.jsonl
  chat.py         Wasl's ChatML template and stop tokens
  data/           download.py, clean.py, normalize.py (the A1 normaliser), mix.py, sft.py
  corpus/         Assignment 01 corpus collection and cleaning (news scraper, Wikipedia
                  and CC-100 extractors, A1 cleaner), DATA_CARD.md, drive_link.txt
  tokenizer/      Assignment 01 Urdu byte-level BPE: bpe.py, train/encode/analyze,
                  urdu_bpe_50k.json, A1_README.md (how A1 was built and reproduced)
  train/          common.py (precision, LoRA, merge), cpt.py, sft.py
  eval/           common.py, perplexity.py, generate.py, metrics.py, judge.py, prompts_v1.jsonl
  report/         build.py (the HTML report), svg.py (deterministic charts)
  publish/hub.py  Hub upload + model card
  deploy/gguf.py  GGUF quantisation + per-level perplexity and speed
  demo/app.py     Gradio chat
experiments/<name>/
  config.yaml     the experiment's settings (tracked)
  run_log.jsonl   which scripts ran, in order (tracked, written only by scripts)
  report.html     deterministic report of everything in the folder (tracked)
  data/           stats JSON tracked; *.jsonl and *.npy ignored (rebuildable)
  outputs/        loss logs, perplexities, generations, judge verdicts (tracked)
  models/, checkpoints/   merged models and trainer checkpoints (ignored)
notebooks/colab_wasl.ipynb   runs wasl-v1 on a Colab GPU
submission/       spec PDF and, later, the report and slides
data/raw/         shared raw downloads (ignored)
```

Rules:
- A script is a thin wrapper: parse args, open `step(...)`, call one function
  in `src/wasl`, record outputs. Logic goes in `src/`.
- Every script takes `-e/--experiment <folder>`. An experiment is any sequence
  of scripts run against one folder; you can run a subset (e.g. only 02, 03, 05)
  as long as each script's inputs exist.
- **Never edit `run_log.jsonl` by hand.** It is the evidence of what ran.
- A new experiment = a new folder with a new `config.yaml` (copy one and change
  `name`, which must match the folder name). Do not change the config of an
  experiment that already has results; make a new one.
- The report must stay deterministic: build it only from files in the
  experiment folder, no clock reads, no randomness without a fixed seed, sorted
  keys. Rebuild with `scripts/09_build_report.py` after every change.
- Keep numbering: new stages get the next free number (13, 14, ...).
- Assignment 01 code lives in `src/wasl/corpus/`, `src/wasl/tokenizer/` and
  `src/wasl/data/normalize.py`. Do not change its behaviour: the A1 corpus on
  Drive was built with it, and the A1 tokenizer file must stay byte-identical.
- No data, models, checkpoints, GGUF files or API keys in git.

## 4. Setup

Python 3.12 with `uv` (pinned versions in `requirements.lock.txt`):

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[demo]"          # or: uv pip install -r requirements.lock.txt && uv pip install -e . --no-deps
source .venv/bin/activate
```

Versions the smoke run used: torch 2.15.0, transformers 4.57.6, trl 1.19.0,
peft 0.22.0, datasets 5.0.1, accelerate 1.16.0, pydantic-ai-slim 2.77.0,
gradio 6.17.3. If you upgrade transformers to 5.x, re-run `smoke` first
(peft prints a FutureWarning about transformers < 5.6; it is harmless).

Precision is chosen automatically (`src/wasl/train/common.py`): bf16 on
Ampere or newer GPUs (L4, A100), fp16 autocast on a T4, fp32 on Apple MPS
and CPU.

## 5. The pipeline, script by script

Run from the repository root. Times are from the `smoke` run on Talal's
MacBook Air M4 (16 GB, MPS).

| # | Command | Reads | Writes | smoke time |
|---|---|---|---|---|
| 00 | `python scripts/00_download_dataset.py -e E [--only urdu english sft]` | Drive, Hub | `data/raw/` (shared, skipped if present) | 410 s (1.1 GB from Drive) |
| 01 | `python scripts/01_transform_dataset.py -e E` | `data/raw/` | `E/data/clean/*.jsonl`, `clean_stats.json` | 7 s |
| 02 | `python scripts/02_build_cpt_mixes.py -e E` | clean | `E/data/cpt/<run>.npy`, `E/data/heldout/*.npy`, `mix_stats.json` | 8 s |
| 03 | `python scripts/03_build_sft_dataset.py -e E` | `data/raw/sft/` | `E/data/sft/{train,val}.jsonl`, `sft_stats.json` | 6 s |
| 04 | `python scripts/04_train_cpt.py -e E [--run cpt_u75 ...]` | cpt + heldout | `E/models/<run>/`, `E/outputs/train/<run>/log_history.json` | 2.3 min per run (30 steps) |
| 05 | `python scripts/05_train_sft.py -e E [--run sft_cpt_u75 ...]` | sft + init model | `E/models/<run>/`, loss log | 4 min per run (30 steps) |
| 06 | `python scripts/06_evaluate_perplexity.py -e E [--models ...]` | heldout test | `E/outputs/ppl/<model>.json` | 5 min for 6 models |
| 07 | `python scripts/07_generate_responses.py -e E [--models ...]` | prompts_v1 | `E/outputs/generations/<model>.jsonl` | 73 s for 4 models |
| 08 | `python scripts/08_judge_responses.py -e E [--auto-only]` | generations | `E/outputs/judge/{auto_metrics,verdicts}.jsonl` | judge: API time |
| 09 | `python scripts/09_build_report.py -e E` | the whole folder | `E/report.html` | < 1 s |
| 10 | `python scripts/10_publish_to_hub.py -e E --run R --repo SadCan/Wasl-0.5B [--public]` | `E/models/R` | Hub repo + README model card | |
| 11 | `python scripts/11_quantize.py -e E [--run R]` | `E/models/R` | `E/models/gguf/*.gguf`, `E/outputs/quant/results.json` | tested on Apple M4 |
| 12 | `python scripts/12_launch_demo.py -e E [--models R instruct] [--share]` | models | Gradio on :7860 | verified |

What each stage does, in detail:

- **00 download.** Urdu: the cleaned A1 `train/val/test.txt` from the shared
  Drive folder (link in `src/wasl/corpus/drive_link.txt`; `gdown` lists the
  folder and fetches the three text files). Fallback `urdu.kind: hf_wikipedia`
  uses `wikimedia/wikipedia` `20231101.ur`. English: the first
  `train_docs + heldout_docs` documents of `HuggingFaceFW/fineweb`
  `sample-10BT`, streamed. SFT: `large-traversaal/urdu-instruct` (52.7k Urdu
  pairs: QA, translation, generation, reasoning, ethics, classification,
  sentiment; CC BY-SA 4.0), the Urdu and English parts of
  `CohereLabs/aya_dataset` (654 Urdu, 3,944 English, human-written,
  Apache 2.0), `yahma/alpaca-cleaned` (English, CC BY 4.0).
- **01 clean.** Urdu: mojibake repair (UTF-8 read as Latin-1), HTML comments,
  tags and entities removed, replacement/private-use/non-characters and lone
  surrogates removed, the A1 `normalize()` (NFC, presentation forms, Arabic→Urdu
  letters, tatweel, invisible characters, digits, whitespace), lines with
  < 50 % Arabic-script letters dropped, documents < 25 words dropped, exact and
  near-exact duplicates (md5 of lowercased text without punctuation or spaces)
  removed. Held-out splits are processed first so they win deduplication: no
  evaluation text is trained on. A1 `val.txt` → `urdu_val`, A1 `test.txt` →
  `urdu_test`, an md5 sample (`train_keep_percent`) of A1 `train.txt` →
  `urdu_train` (the A1 file is ordered by source, so a prefix would be all
  Wikipedia). English gets the same minus the Urdu steps; the last
  `heldout_docs` FineWeb documents are split into `english_val`/`english_test`.
- **02 mixes.** Qwen2.5 tokenizer; documents shuffled once with the seed,
  joined with EOS, cut into `seq_len` blocks. Every CPT run gets exactly
  `cpt_train_tokens`; the Urdu blocks of a smaller share are a prefix of those
  of a larger share (same for English), so runs differ only in the mix. Held-out
  perplexity sets: `heldout_tokens` per language and split.
- **03 SFT set.** User turn = instruction (+ input); assistant = output. Urdu
  normalised. Empty, duplicate and over-length (`sft_max_tokens` after
  templating) pairs dropped, and any pair whose instruction matches an
  evaluation prompt. Stored as TRL prompt/completion conversations with the
  system prompt "You are Wasl, a helpful assistant." (deliberately neutral:
  language consistency must be learned, not instructed).
- **04 CPT.** LoRA r=64, alpha=128 on all attention and MLP projections
  (`cpt.method: full` switches to full fine-tuning). Loss on every token.
  Validation loss on held-out Urdu AND English blocks every `eval_steps`, plus a
  step-0 point, so the curves show Urdu gain and English forgetting. Checkpoints
  every `save_steps`; re-running resumes. At the end the adapter is merged and a
  plain bf16 model saved to `models/<run>/`.
- **05 SFT.** TRL `SFTTrainer`, ChatML, `completion_only_loss` (loss on the
  assistant turn only), EOS `<|im_end|>`. `init: base` = direct SFT of Qwen
  (the Q2 control); `init: cpt_u75` = CPT then SFT. Merged model saved with the
  chat template and a generation config that stops on `<|im_end|>`.
- **06 perplexity.** exp(mean next-token NLL) over every held-out **test**
  block, per language, plus bits per byte. All models share the Qwen tokenizer,
  so token PPL is comparable. "Before CPT" = `base`; "after CPT" = each `cpt_*`.
- **07 generation.** Greedy decoding, repetition penalty 1.1,
  `max_new_tokens` 256. Base and Instruct use Qwen's own chat template; our
  runs use Wasl's ChatML.
- **08 judging.** Always computes judge-free metrics: response language by
  script share (Urdu if ≥ 50 % of letters are Arabic script), code-switching
  flag, chrF for translations. Then a Pydantic AI agent (`eval.judge.model`)
  returns a validated `Verdict` per response: correctness, fluency,
  instruction following (1-5), language_correct, hallucination (bool),
  overall (1-10), rationale. Blind to the model name; temperature 0; cached by
  (prompt, model, response hash) in `verdicts.jsonl`, so re-runs only judge
  new responses.
- **09 report.** Sections: overview, run log, data, loss curves, perplexity,
  Q1 (with charts and an auto-written answer), judge table and per-task chart,
  Q2 (paired difference, 95 % bootstrap interval with a fixed seed,
  wins/ties/losses), failure cases of the final model (wrong language,
  code-switching, hallucination, low score), sample responses, on-device builds,
  configuration.

## 6. Running the real experiment (`wasl-v1`) — Saad's main job

`experiments/wasl-v1/config.yaml` is ready. It trains 4 CPT runs (50, 75, 90,
100 % Urdu, 10.24M tokens each, seq_len 1024) and 2 SFT runs
(`sft_cpt_u75`, `sft_base`), and evaluates 8 models.

Where to run it: **a Colab GPU**. Measured on the Mac it would take about 40
hours (≈ 500 tokens/s on MPS, and a MacBook Air throttles); a T4 takes about
4-5 hours in total, an L4/A100 1-2 hours.

Colab steps (`notebooks/colab_wasl.ipynb` does all of this):
1. Runtime → change runtime type → GPU. The first cell asserts CUDA. Check the
   printed GPU name: Colab sometimes hands out a CPU runtime even when GPU was
   asked for.
2. Put the repository on Google Drive at `MyDrive/wasl/llm-project` (clone it
   there, or set `REPO_URL` in the notebook). Working from Drive means
   checkpoints, the run log and the report survive a disconnect.
3. Colab secrets (key icon): `ANTHROPIC_API_KEY` (or the key for whichever
   judge you configure) and `HF_TOKEN` (write access, for script 10).
4. Run the cells top to bottom. Each CPT and SFT run has its own cell; if Colab
   disconnects, re-run that cell and training resumes from the last checkpoint.
5. When it finishes, commit `experiments/wasl-v1/` (config, run_log.jsonl,
   outputs/, data/*stats.json, report.html) and push. Models stay out of git.

If T4 memory runs out: lower `per_device_batch_size` and raise `grad_accum` by
the same factor (the effective batch stays the same), and say so in the report.

Order matters only through inputs: 00 → 01 → 02 → 03, then 04 before any SFT
with `init: cpt_*`, then 06-09. 06 and 07 need every model they list.

### Experiments worth adding after wasl-v1 (each its own folder)

These strengthen the report; do them if time and GPU allow, most important first:
1. **Multiple seeds** for `sft_cpt_u75` and `sft_base` (seed 42, 43, 44) so the
   Q2 difference has a variance estimate.
2. **LoRA vs full fine-tuning** for CPT at 75 % Urdu (`cpt.method: full`;
   needs an L4/A100, or batch 2 × grad_accum 16 on a T4).
3. **Longer CPT** (e.g. 40M tokens at 75 %) to see whether Urdu PPL keeps
   falling.
4. **SFT language balance**: SFT with English capped lower or higher, to see the
   effect on language consistency.

## 7. The LLM judge

`eval.judge.model` is any Pydantic AI model string, e.g.
`anthropic:claude-sonnet-5-5` (env `ANTHROPIC_API_KEY`), `openai:<model>`
(`OPENAI_API_KEY`), `google-gla:<model>` (`GEMINI_API_KEY`),
`openrouter:<model>` (`OPENROUTER_API_KEY`). `wasl-v1` judges 4 models × 60 prompts = 240 calls
(a few dollars at most). Use one judge model for the whole experiment and name
it in the report. Without a key, `--auto-only` still gives language and chrF
numbers. The rubric is `RUBRIC` in `src/wasl/eval/judge.py`; if you change it,
judge in a new experiment folder so cached verdicts are not mixed.

The 60 prompts (`src/wasl/eval/prompts_v1.jsonl`) were written for this
project: 10 each of QA-en, QA-ur, summarisation-en, summarisation-ur,
translation en→ur, translation ur→en, with references for QA and translation.
Do not edit them after results exist; make `prompts_v2.jsonl` and a new
experiment instead.

## 8. Hugging Face Hub (deliverable 2)

The weights and research artifacts are public under **`SadCan`**.
To reproduce the release from the corresponding checkpoints:

```bash
export HF_TOKEN=...   # write token for your target account
python scripts/10_publish_to_hub.py -e wasl-v1-stop --run sft_cpt_u75 --repo SadCan/Wasl-0.5B
python scripts/10_publish_to_hub.py -e wasl-v1 --run cpt_u75 --repo SadCan/Wasl-0.5B-CPT
```

New repositories are private by default. The upload script generates the model
card from the experiment’s perplexities. Saad owns the release artifacts and
Talal owns demo integration.

## 9. The showpiece: Wasl on a phone

Plan (agreed with Talal as the "amaze the class" element):
1. `scripts/11_quantize.py -e wasl-v1-stop --run sft_cpt_u75` converts the merged
   model to GGUF (f16) with llama.cpp's `convert_hf_to_gguf.py`, then
   quantises to q8_0, q4_k_m and q4_0, and measures Urdu/English perplexity
   (`llama-perplexity`) and generation speed (`llama-bench`) for each. Needs
   llama.cpp (`brew install llama.cpp` on macOS gives the binaries; the convert
   script comes from a clone of github.com/ggml-org/llama.cpp at `~/llama.cpp`
   or `LLAMA_CPP_DIR`; the script prints the clone command if it is missing).
   The final report uses the [recorded Apple M4 quantization run](submission/report/quant-results.json).
   Use the [FP16 GGUF from the Wasl release](https://huggingface.co/SadCan/Wasl-0.5B/blob/main/wasl-0.5b-f16.gguf) for deployment.
   The smaller builds are available in the [original GGUF repository](https://huggingface.co/SadCan/Wasl-0.5B-GGUF) for research comparison.
2. **Talal builds the phone app** (Flutter or similar, with llama.cpp bindings)
   that bundles the F16 GGUF (994 MB) and chats fully offline, Urdu
   right-to-left in Nastaliq, and compiles it. Not Saad's job; do not build it.
3. In the report and slides: a quantisation table (size, PPL, tokens/s per
   level) and a live demo with the phone in aeroplane mode.

## 10. The technical report (deliverable 3) and submission

- 4-6 pages: dataset statistics, hyperparameters, loss curves, quantitative and
  qualitative results, failure-case analysis (hallucination, code-switching,
  forgetting). Every number comes from `experiments/wasl-v1/report.html` and
  the files behind it; nothing typed by hand that the report does not show.
- Format (Talal's house template; ask Talal for `sample.docx` and copy its
  XML formatting exactly): Times New Roman 12 pt, US Letter, margins 1" top and
  bottom and 0.75" left and right, thin page border, no colours, title bold
  16 pt centred, subtitle 14 pt centred, numbered bold section headings with a
  colon ("1. Executive Summary:"), justified body, tables full width with 0.5 pt
  black borders and a one-sentence intro, figures full width with a 1 px black
  border and a bold "Figure N." caption above, footer with the title left and
  "Page N" right, dates like "November 29, 2026". Build it as .docx (docx npm
  library) and render it to images to check before submitting.
- Put the final report, slides and any submission archive in `submission/`.

## 11. Findings so far (smoke run, tiny budget: plumbing proof, not results)

- The Qwen2.5 tokenizer needs **3.1 tokens per Urdu word** but 1.26 per English
  word; our A1 Urdu BPE needed 1.19. Worth a paragraph in the report: it is why
  Urdu context is "expensive" for Qwen and a motivation for future vocabulary
  extension.
- 30 CPT steps already lowered Urdu test PPL from 15.37 (base) to 13.57-13.67
  with English unchanged (26.19 → 26.06-26.08). Qwen2.5-0.5B-Instruct is worse
  than base on both (16.90 Urdu, 28.54 English): instruction tuning costs raw
  language-model fit.
- The smoke SFT models (30 steps) often answer Urdu prompts in English: right
  language 65-67 % vs 95 % for Instruct. The full SFT should fix this; if it
  does not, that is a failure case to analyse.

## 12. Gotchas

- `transformers` 4.57 prints "incorrect regex pattern ... fix_mistral_regex"
  when loading a saved Qwen tokenizer. It is a false alarm for Qwen; ignore it.
- `pin_memory` warning on MPS: harmless.
- The A1 Drive folder also holds `train.bin`/`val.bin` (A1 tokenizer ids);
  they are not used here (different tokenizer).
- Gradio 6 changed its API (`type="messages"` is gone, `css` moved to
  `launch()`); `src/wasl/demo/app.py` is written for 6.x.
- `data/raw/` is shared by all experiments and keyed by size (e.g.
  `fineweb_en_42000.jsonl`), so experiments with different English sizes do not
  overwrite each other.
- Talal's Mac (MacBook Air M4, 16 GB) lags when heavy jobs overlap: one heavy
  job (training, evaluation, a big download) at a time.

## 13. Git

- Remote: `git@github.com:TalalMajeed/wasl-0.5b.git`. Saad
  (`saadkhan10123`) is a collaborator, added by Talal.
- Branch for work: `exp/<name>` or `feat/<slug>`; merge to `main` by PR.
- Never commit data, models, checkpoints, GGUF files, `.env` or keys. The
  `.gitignore` already covers them; check `git status` before committing.
