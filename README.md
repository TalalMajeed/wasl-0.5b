# Wasl-0.5B (وصل) · a bilingual Urdu-English compact language model

CS-417 Large Language Models semester project, NUST SEECS.
Muhammad Talal Majeed (481401) · Saad Khan (457796).

Qwen2.5-0.5B is adapted to Urdu in two stages: continual pre-training (CPT) on the
Assignment 01 Urdu corpus with an English replay buffer, then supervised fine-tuning
(SFT) in ChatML on Urdu and English instructions. The result is compared with the
untouched base model and with Qwen2.5-0.5B-Instruct on held-out perplexity and on an
LLM-as-a-judge evaluation of 60 bilingual prompts, then quantised for on-device use.

**Start here:** `CLAUDE.md` is the full hand-over (spec mapping, every stage, how to
run the real experiment on Colab, what is left). The spec is `submission/Semester Project.pdf`.

| Status | |
|---|---|
| Code for every stage | done; `experiments/smoke` ran end to end on an Apple M4 |
| `experiments/wasl-v1` (the real results) | configured, to run on a Colab GPU (`notebooks/colab_wasl.ipynb`) |
| Weights on the Hub, technical report, phone app | after wasl-v1 |

**Who does what.** Saad Khan runs every experiment, uploads the final weights to Google
Drive for Talal, and runs the quantisation (`scripts/11_quantize.py`). Talal then builds
and compiles the phone app and the on-device demo. Details in `CLAUDE.md` section 0.

## Layout

| Path | What it is |
|---|---|
| `scripts/NN_*.py` | Thin, numbered entry points. Run them in order. Each takes `-e <experiment>`. |
| `src/wasl/` | The implementation each script calls (data, train, eval, report, publish, deploy, demo). |
| `experiments/<name>/config.yaml` | Every setting of one experiment (validated by `src/wasl/config.py`). |
| `experiments/<name>/run_log.jsonl` | Which scripts ran, in which order, with arguments, device, commit and outputs. |
| `experiments/<name>/report.html` | Deterministic report of every result in the folder (rebuilt by script 09). |
| `experiments/<name>/{data,outputs,models}/` | What the scripts produced. Large files are git-ignored. |
| `notebooks/colab_wasl.ipynb` | Runs the full experiment on a Colab GPU. |
| `submission/` | The project specification, and later the report and slides. |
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
