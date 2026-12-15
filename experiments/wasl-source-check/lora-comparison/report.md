# Wasl saved LoRA adapter comparison

The saved native-depth LoRA adapter answered the same 60 passages on the Mac. The unchanged checkpoint and loop-trained adapter answers came from the previous run with the same checkpoint, prompts, and greedy generation settings. All 180 answers were rescored together offline. The original adapter updated projections throughout the model. The loop-trained adapter updated layers 10–13 and ran the two damped passes during prefill and decoding. Adapter coverage and inference depth both differ. [Run configuration](answers.metadata.json)

## Delivery and timing

| Setup | Two complete sentences | Natural stops | High source overlap | Median tokens | Median prefill | Median total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 11/60 | 59/60 | 26/60 | 84 | 46.4 ms | 1.15 s |
| Original LoRA | 13/60 | 60/60 | 21/60 | 53 | 72.1 ms | 1.40 s |
| Loop-trained LoRA | 25/60 | 60/60 | 23/60 | 63 | 63.3 ms | 1.16 s |

Prefill timing covers the synchronized model backbone forward pass. Total timing includes tokenization and generation. Each mode used warm, single-request timings. The original LoRA was timed on the same Mac in a separate session from the two controls. High source overlap means a normalized token-sequence similarity of at least 0.80 to the source passage.

## Local factuality estimates

The [same local multilingual classifier](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) scored every mode. These are estimates of source support and key-fact coverage. A copied passage can retain facts and still fail the summary instruction.

| Language | Setup | Two complete sentences | Supported two-sentence summaries | Key facts estimated retained | Natural stops |
| --- | --- | ---: | ---: | ---: | ---: |
| Urdu | Unchanged | 1/30 | 0/30 | 73/90 | 29/30 |
| Urdu | Original LoRA | 1/30 | 1/30 | 65/90 | 30/30 |
| Urdu | Loop-trained LoRA | 7/30 | 3/30 | 64/90 | 30/30 |
| English | Unchanged | 10/30 | 6/30 | 51/90 | 30/30 |
| English | Original LoRA | 12/30 | 2/30 | 22/90 | 30/30 |
| English | Loop-trained LoRA | 18/30 | 4/30 | 39/90 | 30/30 |

Both adapters stopped naturally on every passage. The loop-trained adapter produced more supported two-sentence summaries in both languages than the original adapter. The unchanged checkpoint retained the most labeled facts in both languages and produced the most supported two-sentence English summaries.

See [paired outputs](answers.jsonl), [per-answer scores](per_answer_scores.jsonl), and [full metrics](comparison.json) for exact results.

## Manual spot check

The same fixed 12 cases as the prior review cover one passage per fact type in each language. Controls reused ratings only where the output text matched. This was a spot check of the pilot responses.

| Setup | Urdu material errors | Urdu facts retained | English material errors | English facts retained |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 1/6 | 16/18 | 4/6 | 13/18 |
| Loop-trained LoRA | 2/6 | 14/18 | 3/6 | 14/18 |
| Original LoRA | 1/6 | 15/18 | 4/6 | 5/18 |

In one English passage, the original adapter invented a 7–10 p.m. delivery window for weekends and holidays. The source allowed evening deliveries until 9 during the summer fair and restricted the extension to electric delivery vans.

[Per-case audit](manual_audit.jsonl)
