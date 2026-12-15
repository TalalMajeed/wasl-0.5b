# Wasl six-model benchmark

All six models answered the same 60 prompts, with 10 QA, 10 summarization, and 10 translation prompts in each prompt language. Sonnet 5.5 scored each response independently without the model name. The four previously scored models contributed 240 saved verdicts. Sonnet scored 120 new responses from the two saved adapters using the same rubric. Both adapters used the repaired CPT → SFT checkpoint. The loop-trained adapter used the loop at prefill and decode. Neither adapter was retrained.

| Rank | Model | Overall /10 | Urdu prompts /10 | English prompts /10 | QA /10 | Summaries /10 | Translation /10 | Natural stops |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Loop-trained LoRA | 3.68 | 3.33 | 4.03 | 3.40 | 3.55 | 4.10 | 60/60 |
| 2 | Original LoRA | 3.45 | 3.60 | 3.30 | 2.75 | 3.35 | 4.25 | 60/60 |
| 3 | Wasl direct SFT | 3.42 | 3.30 | 3.53 | 2.65 | 2.80 | 4.80 | 60/60 |
| 4 | Wasl CPT → SFT | 3.37 | 3.13 | 3.60 | 2.85 | 2.85 | 4.40 | 60/60 |
| 5 | Qwen2.5-0.5B-Instruct | 2.45 | 1.60 | 3.30 | 2.05 | 4.25 | 1.05 | 46/60 |
| 6 | Qwen2.5-0.5B Base | 1.88 | 1.17 | 2.60 | 2.10 | 2.55 | 1.00 | 20/60 |

The top two averaged a gap of 0.23 judge points. The 95% paired bootstrap interval across prompts was -0.17 to +0.62.

See [full metrics](ranking.json), [generation settings](evaluation.json), and [individual judge verdicts](outputs/judge/verdicts.jsonl).
