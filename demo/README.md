# Live demos

| Folder | What | Where |
|---|---|---|
| `web/` | Static page that runs the q4_k_m GGUF in the browser with wllama (llama.cpp in WebAssembly). Same modes as the phone app. | https://huggingface.co/spaces/TalalCoder/Wasl-0.5B-demo |
| `gradio-space/` | Gradio app on transformers, same behaviour. Hugging Face now needs PRO to host Gradio Spaces, so run it locally: `pip install -r requirements.txt && python app.py` | local |

To redeploy `web/`: run `web/fetch_wllama.sh`, then upload the folder to a static Space. The README front matter
sets the COOP/COEP headers that let wllama use multiple threads.

Weights: https://huggingface.co/TalalCoder/Wasl-0.5B, https://huggingface.co/TalalCoder/Wasl-0.5B-CPT,
https://huggingface.co/TalalCoder/Wasl-0.5B-GGUF
