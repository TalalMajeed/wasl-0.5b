# Wasl-0.5B (وصل) · a bilingual Urdu-English compact language model

CS-417 Large Language Models semester project, NUST SEECS.
Muhammad Talal Majeed (481401) · Saad Khan (457796).

Qwen2.5-0.5B is adapted to Urdu in two stages: continual pre-training (CPT) on the
Assignment 01 Urdu corpus with an English replay buffer, then supervised fine-tuning
(SFT) in ChatML on Urdu and English instructions. The result is compared with the
untouched base model and with Qwen2.5-0.5B-Instruct on held-out perplexity and on an
LLM-as-a-judge evaluation of 60 bilingual prompts, then quantised for on-device use.

## Results and demos

| Experiment | What to look for |
|---|---|
| [Full CPT and SFT run](experiments/wasl-v1/report.html) | Held-out Urdu perplexity fell from 13.36 for Qwen2.5-0.5B Base to 5.79 after CPT with 75% Urdu. English perplexity was 20.05 for the base and 19.95 after CPT. |
| [Stop-token calibration](experiments/wasl-v1-stop/report.html) | Both Wasl SFT variants stopped naturally on all 60 bilingual prompts. The mean judge-score difference for CPT followed by SFT versus direct SFT was −0.05 points (95% paired bootstrap interval −0.60 to +0.42). |
| [Source-checked summarization](experiments/wasl-source-check/README.md) | The checker returned labeled source excerpts for 58 of 60 passages. The loop-trained LoRA delivered two complete sentences on 25 of 60 passages, versus 11 for the unchanged checkpoint. See the linked factuality estimates and manual audits. |
| [Six-model benchmark](experiments/wasl-v1-six-models/ranking.md) | The loop-trained LoRA ranked first on the 60-prompt set at 3.68/10 versus 3.45/10 for the original LoRA. The 95% paired bootstrap interval for the difference was −0.17 to +0.62. |
| [Mac translation scorecards](experiments/mac-translation-baseline/report.md) | FP16 in local Chrome passed all four presentation prompts and stopped naturally on all 20 translation cases. The earlier Q4 comparison includes a bilingual error audit. |

The browser and Flutter source builds use the 994 MB FP16 GGUF. Local Chrome
validation is complete. The hosted browser rollout and physical-phone validation
are pending.

- [Technical report](submission/CS417_Wasl-0.5B_Report.pdf) and [course specification](submission/Semester%20Project.pdf)
- [Submission files and ZIP on Google Drive](https://drive.google.com/drive/folders/1hg6urp5AARJOyN65WA-jbz7tp0pbLHSZ)
- [Browser demo](https://talalcoder-wasl-0-5b-demo.static.hf.space/index.html), [local Gradio demo](demo/README.md), and [Flutter app](mobile/README.md)
- [Four-prompt demo walkthrough](demo/README.md#presentation-walkthrough)
- Saad’s Hugging Face repositories for [Wasl-0.5B](https://huggingface.co/SadCan/Wasl-0.5B), [CPT](https://huggingface.co/SadCan/Wasl-0.5B-CPT), [GGUF](https://huggingface.co/SadCan/Wasl-0.5B-GGUF), and [research adapters](https://huggingface.co/SadCan/Wasl-0.5B-Research)

Saad Khan ran the training and evaluation experiments. Muhammad Talal Majeed built
the on-device app and browser demo.
See [the project handover](CLAUDE.md) for responsibilities and reproduction steps.

## Layout

| Path | What it is |
|---|---|
| `scripts/NN_*.py` | Numbered entry points. The main training pipeline uses `-e <experiment>`. Evaluation pilots have their own arguments. |
| `src/wasl/` | The implementation each script calls (data, train, eval, report, publish, deploy, demo). |
| `experiments/<name>/config.yaml` | Every setting of one experiment (validated by `src/wasl/config.py`). |
| `experiments/<name>/run_log.jsonl` | Which scripts ran, in which order, with arguments, device, commit and outputs. |
| `experiments/<name>/report.html` | Deterministic report of every result in the folder (rebuilt by script 09). |
| `experiments/<name>/{data,outputs,models}/` | What the scripts produced. Large files are git-ignored. |
| `notebooks/colab_wasl.ipynb` | Runs the full experiment on a Colab GPU. |
| `submission/` | Project specification, technical report, and report sources. |
| `src/wasl/corpus/`, `src/wasl/tokenizer/` | Assignment 01: corpus collection and cleaning, and our Urdu BPE tokenizer (see `src/wasl/tokenizer/A1_README.md`). |
| `CLAUDE.md` | Hand-over and standing rules for people and coding agents. |

## Pipeline

| # | Script | Does |
|---|---|---|
| 00 | `00_download_dataset.py` | Assignment 01 corpus from Drive, FineWeb English, urdu-instruct, Aya, alpaca-cleaned → `data/raw/` |
| 01 | `01_transform_dataset.py` | HTML and mojibake removal, Urdu normalisation, language filter, dedup, held-out split |
| 02 | `02_build_cpt_mixes.py` | Qwen tokenisation, equal-budget CPT mixes at each Urdu share, held-out blocks |
| 03 | `03_build_sft_dataset.py` | Bilingual ChatML SFT set (eval prompts excluded) |
| 04 | `04_train_cpt.py` | LoRA (or full) CPT per mix, Urdu and English validation loss logged |
| 05 | `05_train_sft.py` | SFT from a CPT run or from the base model, assistant-only loss |
| 06 | `06_evaluate_perplexity.py` | Urdu and English test perplexity for every model |
| 07 | `07_generate_responses.py` | Greedy answers to the 60 evaluation prompts |
| 08 | `08_judge_responses.py` | Pydantic AI judge (blind, cached) plus script-language and chrF |
| 09 | `09_build_report.py` | `experiments/<name>/report.html` |
| 10 | `10_publish_to_hub.py` | Merged model and model card to the Hugging Face Hub |
| 11 | `11_quantize.py` | GGUF f16 / q8_0 / q4_k_m with perplexity and speed per level |
| 12 | `12_launch_demo.py` | Gradio bilingual chat |
| 13 | `13_calibrate_sft_stop.py` | Fit the ChatML stop-token row for saved SFT runs |
| 14–15 | `14_source_checked_summaries.py`, `15_compare_source_checked.py` | Run and score the bilingual source-check benchmark |
| 16–17 | `16_compare_prefill_loop.py`, `17_train_loop_lora.py` | Compare layer looping and train a loop-aware LoRA adapter |
| 18 | `18_rank_saved_adapters.py` | Compare the saved adapters with the four reference models |

## Run

```bash
uv venv --python 3.12 .venv && uv pip install -e ".[demo]"   # exact versions: requirements.lock.txt
source .venv/bin/activate
E=smoke   # or wasl-v1 on a GPU
for s in 00_download_dataset 01_transform_dataset 02_build_cpt_mixes 03_build_sft_dataset \
         04_train_cpt 05_train_sft 06_evaluate_perplexity 07_generate_responses; do
  python scripts/$s.py -e $E || break
done
python scripts/08_judge_responses.py -e $E     # needs the judge provider's API key, or --auto-only
python scripts/09_build_report.py -e $E
```

The judge is any Pydantic AI model string in `eval.judge.model` (for example
`anthropic:claude-sonnet-5-5` with `ANTHROPIC_API_KEY`).

## Research questions

1. Does a larger Urdu share in CPT improve Urdu fluency at the cost of English?
   Four CPT runs at 50, 75, 90 and 100 % Urdu, same token budget, compared on Urdu and English test perplexity.
2. Does CPT followed by SFT beat SFT of the base model alone? `sft_cpt_u75` against `sft_base`,
   paired judge scores with a bootstrap interval.
