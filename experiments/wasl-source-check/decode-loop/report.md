# Wasl prefill and decode loop benchmark

The same repaired checkpoint answered 60 passages in each mode on the Mac. The loop applied each of four middle layers twice with damping 0.5 during the prompt pass. The prefill-only arm decoded at native depth. The third arm applied the same loop to each decode step. Both decode substeps attended to the same history, with only the first substep retained in the KV cache. The checkpoint checksum matched before and after the run. [Training-free looping preprint](https://arxiv.org/html/2605.23872v1)

## Delivery and timing

| Setup | Two complete sentences | Natural stops | High source overlap | Median tokens | Median prefill | Median total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 11/60 | 59/60 | 26/60 | 84 | 49.0 ms | 1.27 s |
| Prefill only | 10/60 | 60/60 | 29/60 | 103.5 | 55.8 ms | 1.52 s |
| Prefill + decode | 7/60 | 58/60 | 32/60 | 71 | 56.1 ms | 1.19 s |

Prefill timing covers the synchronized model backbone forward pass. Total timing includes tokenization and generation. Each mode used warm, single-request timings with the setup order rotated. High source overlap means a normalized token-sequence similarity of at least 0.80 to the source passage.

Prefill + decode generated shorter answers. The median per-response time per output token after subtracting measured prefill was 14.18 ms for the unchanged model, 14.25 ms for prefill only, and 15.85 ms for prefill + decode. This estimate includes overhead outside the decoder.

## Local factuality estimates

The [same local multilingual classifier](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) scored every mode. These are estimates of source support and key-fact coverage. A copied passage can retain facts and still fail the summary instruction.

| Language | Setup | Supported two-sentence summaries | Key facts estimated retained |
| --- | --- | ---: | ---: |
| Urdu | Unchanged | 0/30 | 73/90 |
| Urdu | Prefill only | 2/30 | 78/90 |
| Urdu | Prefill + decode | 0/30 | 78/90 |
| English | Unchanged | 6/30 | 51/90 |
| English | Prefill only | 4/30 | 48/90 |
| English | Prefill + decode | 3/30 | 50/90 |

See [paired outputs](answers.jsonl), [per-answer scores](per_answer_scores.jsonl), and [full metrics](comparison.json) for exact results.

## Manual spot check

The same 12 cases from the earlier review cover one passage per fact type in each language. Identical texts reused their earlier ratings. Changed decode outputs were spot-checked against the source.

| Setup | Outputs with a material error | Key facts retained |
| --- | ---: | ---: |
| Unchanged | 5/12 | 29/36 |
| Prefill only | 5/12 | 29/36 |
| Prefill + decode | 6/12 | 29/36 |

In one Urdu output, decode looping changed a completed donation of 60 sewing machines into a future donation. Both controls preserved the timing by copying the passage. [Per-case audit](manual_audit.jsonl)
