# Wasl prefill loop benchmark

The same repaired checkpoint answered 60 passages in both modes on the Mac. The loop applied each of four middle layers twice with damping 0.5 during the prompt pass. The first application wrote the KV cache and autoregressive decoding ran at native depth. The checkpoint checksum matched before and after the run. [Training-free looping preprint](https://arxiv.org/html/2605.23872v1)

## Delivery and timing

| Setup | Two complete sentences | Natural stops | High source overlap | Median prefill | Median total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 11/60 | 59/60 | 26/60 | 48.1 ms | 1.27 s |
| Damped prefill loop | 10/60 | 60/60 | 29/60 | 58.7 ms | 1.52 s |

Prefill timing covers the synchronized model backbone forward pass. Total timing includes tokenization and generation. Both modes used warm, single-request timings in alternating order. High source overlap means a normalized token-sequence similarity of at least 0.80 to the source passage.

## Local factuality estimates

The [same local multilingual classifier](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) scored both modes. These are estimates of source support and key-fact coverage. A copied passage can retain facts and still fail the summary instruction.

| Language | Setup | Supported two-sentence summaries | Key facts estimated retained |
| --- | --- | ---: | ---: |
| Urdu | Unchanged | 0/30 | 73/90 |
| Urdu | Damped prefill loop | 2/30 | 78/90 |
| English | Unchanged | 6/30 | 51/90 |
| English | Damped prefill loop | 4/30 | 48/90 |

See [paired outputs](answers.jsonl), [per-answer scores](per_answer_scores.jsonl), and [full metrics](comparison.json) for exact results.

The unchanged mode reproduced 60/60 prior baseline answers exactly. The loop changed the wording on 40/60 passages. The median paired prefill time ratio was 1.16×.

## Bilingual spot check

This assistant inspected one fixed example per fact type and language, for 12 paired passages. Mode names were hidden during the audit. Identical outputs received the same ratings. A material error changed a source fact or introduced an unsupported claim. Missed facts were counted separately.

| Setup | Responses with a material error | Key facts retained |
| --- | ---: | ---: |
| Unchanged | 5/12 | 29/36 |
| Damped prefill loop | 5/12 | 29/36 |

[Per-response audit notes](manual_audit.jsonl)
