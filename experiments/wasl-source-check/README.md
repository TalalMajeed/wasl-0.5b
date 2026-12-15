# Wasl source verification benchmark v1

This is the held-out benchmark for the [source-checked Wasl assistant plan](https://chatgpt.com/space/page_4a5d0700eb2c8191b1390e11bb247a4f). It contains 60 original fictional passages, with 30 in Urdu and 30 in English. Each passage has four sentences and asks for a faithful two-sentence summary.

Each language has five passages for each of six fact types.

| Fact type | What the passage tests |
| --- | --- |
| Quantity | Values, units, allocation, totals, and amounts per item |
| Timeline | Old and new dates, deadlines, and event order |
| Roles | Who requested, paid for, supplied, or carried out an action |
| Limits | Negation, eligibility, exceptions, and scope |
| Status | Proposed, approved, confirmed, reported, or conditional claims |
| Contrast | Differences between groups, time periods, and related events |

## Files

- [prompts_v1.jsonl](prompts_v1.jsonl) contains the model inputs. Send only the `prompt` field to Wasl and use the same prompts in all three evaluation arms.
- [key_facts_v1.jsonl](key_facts_v1.jsonl) contains the review data. Join it to the inputs by `id`. Each row has three fact labels in the passage language. The evidence indexes start at 1 and point into `source_sentences`. A `derivation` field explains a value calculated from the passage.

For example, in `wasl-src-v1-ur-quantity-01`, sentences 1 and 2 establish that there are four new grain stores and that each holds 250 sacks. A summary that says the four stores hold 250 sacks in total changes the scope of the number.

## Scoring

Credit a key fact when the summary preserves its meaning, including material numbers, participants, and qualifications. Accept faithful paraphrases and equivalent number spellings. Score an omitted key fact against coverage. Also record material claims that contradict the source or have no support, including claims outside the three labeled facts.

Track two-sentence compliance and natural stopping separately. Count labeled source excerpts and abstentions as fallbacks across the full set. Keep this version fixed for the final comparison. Use separate development passages to choose the checks and thresholds.

## Frozen files

- `prompts_v1.jsonl` SHA-256 `7ed15298a66348a1bd4e1de8621f6cdc701c9e5c6cde9ae5ef396622cbb86e26`
- `key_facts_v1.jsonl` SHA-256 `4988f42b24cb0b53ab151a60c88e6b157e834f191091bc6a4b720f36ba9c5749`

## Run locally

Use the repaired local checkpoint at `experiments/wasl-v1-stop/models/sft_cpt_u75`. The assistant loads the model in offline mode.

```sh
python scripts/14_source_checked_summaries.py summarize --language ur passage.txt
python scripts/14_source_checked_summaries.py benchmark --output experiments/wasl-source-check/results/answers.jsonl
```

The single-draft and unchecked-rewrite setups share the first draft with the checked rewrite. The unchecked setup always revises once. The checked setup revises only when its first draft fails a check and gives a labeled, literal excerpt if both attempts fail. The checks flag observable mismatches and uncertain wording. They cannot guarantee that a summary preserves every fact.

The comparison can use a local copy of [mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) for an automatic factuality estimate. Download that public model separately, then point the scorer at its local folder.

```sh
python scripts/15_compare_source_checked.py \
  --answers experiments/wasl-source-check/results/answers.jsonl \
  --nli-model /path/to/local/nli
```

The scorer estimates factual support and key-fact coverage. Treat results alongside an independent bilingual review. The answer generator receives no benchmark fact labels.

## Prefill loop comparison

The internal layer loop has its own results folder. Both arms use the same repaired checkpoint, the frozen prompts above, and one generation per prompt. The experimental arm repeats Qwen2 layers 10 through 13 using zero-based indices. It applies two residual updates at damping 0.5, keeps the first substep's attention cache, and uses ordinary decoding.

```sh
python scripts/16_compare_prefill_loop.py --output experiments/wasl-source-check/prefill-loop/answers.jsonl
python scripts/15_compare_source_checked.py --prefill-loop \
  --answers experiments/wasl-source-check/prefill-loop/answers.jsonl \
  --nli-model /path/to/local/nli
```

Pass `--include-decode` to compare the unchanged checkpoint, prefill-only looping, and looping during both prefill and decoding. The decode loop applies the same two damped updates at the same layers, with one committed key/value entry per token.

```sh
python scripts/16_compare_prefill_loop.py --include-decode \
  --output experiments/wasl-source-check/decode-loop/answers.jsonl
python scripts/15_compare_source_checked.py --prefill-loop \
  --answers experiments/wasl-source-check/decode-loop/answers.jsonl \
  --nli-model /path/to/local/nli
```

## Loop-trained LoRA pilot

The pilot reuses the local 1,024-example bilingual quality mix, with 576 Urdu summaries. It checks for the complete held-out passages in the training prompts before running. It trains rank-16 adapters in the four looped layers for 64 updates, using two damped passes in each layer with the cache disabled. At inference the adapter uses the same loop during prefill and decode. The comparison also runs a frozen checkpoint with the loop enabled to show the change after adaptation.

```sh
python scripts/17_train_loop_lora.py --train data/local-runtime/quality-lora/train.jsonl \
  --output experiments/wasl-source-check/loop-lora
python scripts/16_compare_prefill_loop.py --loop-adapter experiments/wasl-source-check/loop-lora/adapter \
  --output experiments/wasl-source-check/loop-lora/answers.jsonl
python scripts/15_compare_source_checked.py --prefill-loop \
  --answers experiments/wasl-source-check/loop-lora/answers.jsonl \
  --nli-model /path/to/local/nli
```

## Compare the saved LoRA adapters

Generate the original adapter's 60 answers at native depth. The runner checks the prior run's settings and reuses its unchanged and loop-trained answers. All three sets are scored together.

```sh
python scripts/16_compare_prefill_loop.py --native-adapter data/local-runtime/quality-lora/adapter \
  --reuse-loop-answers experiments/wasl-source-check/loop-lora/answers.jsonl \
  --output experiments/wasl-source-check/lora-comparison/answers.jsonl
python scripts/15_compare_source_checked.py --prefill-loop \
  --answers experiments/wasl-source-check/lora-comparison/answers.jsonl \
  --nli-model /path/to/local/nli
```
