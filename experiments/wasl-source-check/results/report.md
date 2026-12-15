# Offline Wasl verification comparison

All runs used the repaired Urdu checkpoint and the same 60 fresh passages. The benchmark reused each initial draft to isolate the effect of the two rewrite approaches.

## Result

The checked setup accepted two initial drafts and attempted 58 rewrites. None of those rewrites passed the local checks. The setup returned 58 labeled source excerpts and no abstentions. It was useful as a fallback mechanism, but it did not reliably deliver generated summaries or preserve the baseline's stopping rate. The runtime used Wasl and deterministic rules. The separate local classifier was used only for evaluation. In one of the two accepted drafts, Wasl said the rehearsal hall would remain open on Thursday when the passage explicitly said it would be closed. The local rules accepted that contradiction. On Urdu prompts, the checker returned excerpts in all 30 cases and 25 rewrites hit the generation limit.

## All passages

| Setup | Generated summaries | Labeled excerpts | Two-sentence summaries | Final generation stopped | Model calls per prompt | Median time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single draft | 60 | 0 | 11 | 59/60 | 1.00 | 1.28 s |
| Unchecked rewrite | 60 | 0 | 13 | 45/60 | 2.00 | 2.80 s |
| Checked rewrite | 2 | 58 | 2 | 35/60 | 1.97 | 3.52 s |

## Local factuality estimates

The [mDeBERTa model](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) scored whether each output sentence is supported by the passage and whether each key fact is supported by the output. We used the same 0.50 entailment threshold for both languages. These are classifier estimates and may misread quantities, paraphrases, and roles. Excerpts are excluded from the summary columns.

| Language | Setup | Supported two-sentence summaries | Key facts in all delivered text |
| --- | --- | ---: | ---: |
| Urdu | Single draft | 0/30 | 73/90 |
| Urdu | Unchecked rewrite | 0/30 | 72/90 |
| Urdu | Checked rewrite | 0/30 | 46/90 |
| English | Single draft | 6/30 | 51/90 |
| English | Unchecked rewrite | 7/30 | 52/90 |
| English | Checked rewrite | 1/30 | 52/90 |

See the JSON metrics for separate coverage of generated summaries, abstentions, and tail latency.

## Bilingual spot check

The local scorer correctly classified 15/16 separate diagnostic pairs. It rejected all eight altered claims and missed one faithful English role paraphrase. This small check is evidence of basic sensitivity, with no claim of benchmark-wide accuracy.

A bilingual audit by this assistant reviewed the second example in each fact type and language, for 12 passages. Generated answers were presented without setup names. Labeled excerpts were visible. Duplicated answers received the same ratings. A material error changed a source fact or introduced an unsupported claim. Missing facts were counted separately from errors.

| Setup | Reviewed responses with a material error | Key facts preserved in reviewed responses | Excerpts in sample |
| --- | ---: | ---: | ---: |
| Single draft | 5/12 | 29/36 | 0/12 |
| Unchecked rewrite | 3/12 | 28/36 | 0/12 |
| Checked rewrite | 0/12 | 22/36 | 12/12 |

The [audit notes](manual_audit.jsonl) identify the source claims that survived and show where paraphrases or fallbacks lost detail.
