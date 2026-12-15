# Wasl loop-trained LoRA pilot

One rank-16 adapter trained for 64 updates on 1,024 existing bilingual examples, with 1,466,368 trainable parameters. Both training passes used causal teacher forcing over the full sequence with the KV cache disabled. Evaluation used the same 60 held-out passages in all three arms. Both looped arms repeated layers 10–13 at damping 0.5 during prefill and decoding. At generation time, each decode step kept first-pass KV entries, so its second pass saw first-pass history. The base checkpoint checksum matched across training and evaluation. The comparisons measure the adapted system against the unchanged and frozen-loop baselines. Isolating the effect of training with the loop would require a matched LoRA run at native depth. [Training configuration](training.json), [loss and gradient trace](training-curve.jsonl)

## Delivery and timing

| Setup | Two complete sentences | Natural stops | High source overlap | Median tokens | Median prefill | Median total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 11/60 | 59/60 | 26/60 | 84 | 46.4 ms | 1.15 s |
| Frozen checkpoint + loop | 7/60 | 58/60 | 32/60 | 71 | 53.3 ms | 1.11 s |
| Loop-trained LoRA | 25/60 | 60/60 | 23/60 | 63 | 63.3 ms | 1.16 s |

Prefill timing covers the synchronized model backbone forward pass. Total timing includes tokenization and generation. Each mode used warm, single-request timings with the setup order rotated. High source overlap means a normalized token-sequence similarity of at least 0.80 to the source passage.

## Local factuality estimates

The [same local multilingual classifier](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) scored every mode. These are estimates of source support and key-fact coverage. A copied passage can retain facts and still fail the summary instruction.

| Language | Setup | Supported two-sentence summaries | Key facts estimated retained |
| --- | --- | ---: | ---: |
| Urdu | Unchanged | 0/30 | 73/90 |
| Urdu | Frozen checkpoint + loop | 0/30 | 78/90 |
| Urdu | Loop-trained LoRA | 3/30 | 64/90 |
| English | Unchanged | 6/30 | 51/90 |
| English | Frozen checkpoint + loop | 3/30 | 50/90 |
| English | Loop-trained LoRA | 4/30 | 39/90 |

The pilot improved two-sentence compliance in Urdu from 1/30 to 7/30 and in English from 10/30 to 18/30 against the unchanged checkpoint. All 60 responses stopped naturally. The local classifier found three faithful two-sentence Urdu summaries, up from zero, while estimating lower key-fact coverage in both languages. Shorter answers and less copying can reduce coverage even when the remaining claims are accurate.

See [paired outputs](answers.jsonl), [per-answer scores](per_answer_scores.jsonl), and [full metrics](comparison.json) for exact results.

## Manual spot check

The same fixed 12 cases as the prior review cover one passage per fact type in each language. Controls reused ratings only where the output text matched. This was a spot check of the pilot responses.

| Setup | Urdu material errors | Urdu facts retained | English material errors | English facts retained |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 1/6 | 16/18 | 4/6 | 13/18 |
| Frozen checkpoint + loop | 2/6 | 16/18 | 4/6 | 13/18 |
| Loop-trained LoRA | 2/6 | 14/18 | 3/6 | 14/18 |

One Urdu summary changed 38 usable sewing machines to 25 and 22 machines kept for parts to 17. One English summary said electric delivery vans were barred, reversing the passage's rule for extended hours.

[Per-case audit](manual_audit.jsonl)
