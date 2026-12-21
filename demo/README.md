# Live demos

| Folder | What | Where |
|---|---|---|
| `web/` | The local browser build runs the 994 MB FP16 GGUF through Wllama. The hosted Space serves Q4_K_M. | https://huggingface.co/spaces/TalalCoder/Wasl-0.5B-demo |
| `gradio-space/` | Gradio app on transformers, same behaviour. Hugging Face now needs PRO to host Gradio Spaces, so run it locally: `pip install -r requirements.txt && python app.py` | local |

To redeploy `web/`: run `web/fetch_wllama.sh`, then upload the folder to a static Space. The README front matter
sets the COOP/COEP headers that let wllama use multiple threads.

The [Wasl-0.5B release](https://huggingface.co/SadCan/Wasl-0.5B) provides Transformers weights and the
[FP16 GGUF](https://huggingface.co/SadCan/Wasl-0.5B/blob/main/wasl-0.5b-f16.gguf). The [CPT checkpoint](https://huggingface.co/SadCan/Wasl-0.5B-CPT) has its own repository.

## Presentation walkthrough

The [Google Drive submission folder](https://drive.google.com/drive/folders/1hg6urp5AARJOyN65WA-jbz7tp0pbLHSZ) contains the
presentation materials and project ZIP.

Open the [browser demo](https://talalcoder-wasl-0-5b-demo.static.hf.space/index.html)
before presenting and wait for the model to load. Keep local Gradio ready as a
backup. If presenting on the phone, rehearse the same sequence on that device.

| Mode | Enter this text | What to check |
|---|---|---|
| English → Urdu | The weather is very pleasant today. | آج موسم بہت خوشگوار ہے۔ |
| Urdu → English | لاہور اپنے کھانوں کے لیے مشہور ہے۔ | Lahore is famous for its food. |
| Chat | What is the capital of Pakistan? | Islamabad |
| Summarise | The Indus River flows through Pakistan and supports farming across Punjab and Sindh, providing water for millions of people. | One faithful sentence about the Indus and its role in supporting farming and supplying water. |

Local Chrome with FP16 and Gradio with the Transformers checkpoint produced
the expected responses for the four curated examples on the Mac. The two
translations matched exactly. The summary wording varied and preserved the
same facts. Present these as curated examples and use the
[full Mac scorecard](../experiments/mac-translation-baseline/report.md) to
discuss translation quality and its limitations.

## macOS translation smoke test

On 15 December 2026, the published browser demo and the local Gradio
`/answer` endpoint returned the same output on both inputs.

| Direction | Input | Output on both demos |
|---|---|---|
| English → Urdu | The weather is very pleasant today. | آج موسم بہت خوشگوار ہے۔ |
| Urdu → English | لاہور اپنے کھانوں کے لیے مشہور ہے۔ | Lahore is famous for its food. |

## Mac translation scorecard

[Read the FP16 results and earlier Q4 bilingual review](../experiments/mac-translation-baseline/report.md).

Use the stop-calibrated [Transformers checkpoint](https://huggingface.co/SadCan/Wasl-0.5B)
and the released [F16 GGUF](https://huggingface.co/SadCan/Wasl-0.5B/blob/main/wasl-0.5b-f16.gguf).
From the repository root, with Python 3.12, the Wasl dependencies including
Gradio 6.17.3, Google Chrome, and `playwright-cli` installed:

```bash
bash demo/web/fetch_wllama.sh
PYTHONPATH=src python demo/translation_scorecard.py \
  --checkpoint experiments/wasl-v1-stop/models/sft_cpt_u75 \
  --gguf /path/to/wasl-0.5b-f16.gguf \
  --output /tmp/wasl-f16-scorecard.json
```

Pass `--playwright-cli /absolute/path/to/playwright-cli` to use a CLI
outside `PATH`. The runner verifies both weight checksums, serves the apps on
loopback using local weights, runs them sequentially, and closes the servers
and browser session after the run.

To reproduce the original Q4_K_M run, pass `--gguf-variant q4_k_m`
with the Q4_K_M file and choose a separate output path.

Both demos must pass the two smoke cases, report a natural stop for each,
and report a token-limit finish for a one-token probe. The scorecard then
uses the current translation mode instructions on the 20 existing source
sentences and references. The weather sentence is also one of the 20 cases.
The report keeps the exact rendered prompts, sampled token counts including
the end token when generated, and elapsed time to first nonblank streamed
text and to completion. Timings are measured inside each runtime after
loading and warm-up. The browser scorecard disables prompt cache reuse.
