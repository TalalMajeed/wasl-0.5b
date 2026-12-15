# Live demos

| Folder | What | Where |
|---|---|---|
| `web/` | Static page that runs the q4_k_m GGUF in the browser with wllama (llama.cpp in WebAssembly). Same modes as the phone app. | https://huggingface.co/spaces/TalalCoder/Wasl-0.5B-demo |
| `gradio-space/` | Gradio app on transformers, same behaviour. Hugging Face now needs PRO to host Gradio Spaces, so run it locally: `pip install -r requirements.txt && python app.py` | local |

To redeploy `web/`: run `web/fetch_wllama.sh`, then upload the folder to a static Space. The README front matter
sets the COOP/COEP headers that let wllama use multiple threads.

Weights: https://huggingface.co/TalalCoder/Wasl-0.5B, https://huggingface.co/TalalCoder/Wasl-0.5B-CPT,
https://huggingface.co/TalalCoder/Wasl-0.5B-GGUF

## macOS translation smoke test

On 15 December 2026, the published browser demo and the local Gradio
`/answer` endpoint returned the same output on both inputs.

| Direction | Input | Output on both demos |
|---|---|---|
| English → Urdu | The weather is very pleasant today. | آج موسم بہت خوشگوار ہے۔ |
| Urdu → English | لاہور اپنے کھانوں کے لیے مشہور ہے۔ | Lahore is famous for its food. |
