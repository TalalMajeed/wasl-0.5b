"""Live demo: a Gradio bilingual chat with Wasl, with the official instruct model
one click away for comparison."""
from __future__ import annotations

from threading import Thread

from ..chat import CHATML_TEMPLATE, STOP_TOKENS
from ..config import ExperimentConfig, resolve_model
from ..eval.common import load_for_inference
from ..paths import ExperimentPaths

EXAMPLES = [
    "پاکستان کا قومی شاعر کون ہے؟",
    "درج ذیل جملے کا انگریزی میں ترجمہ کریں: محنت کامیابی کی کنجی ہے۔",
    "Translate into Urdu: Clean water is essential for good health.",
    "Give three practical ways to save water at home.",
]


CSS = ".message{font-size:16px}"


def build_demo(cfg: ExperimentConfig, paths: ExperimentPaths, models: list[str]):
    """The Gradio app; models load on first use, so building it is cheap."""
    import gradio as gr
    import torch
    from transformers import TextIteratorStreamer

    loaded = {}

    def get(ref):
        if ref not in loaded:
            model, tok, dev = load_for_inference(resolve_model(cfg, paths, ref))
            if ref not in ("base", "instruct"):
                tok.chat_template = CHATML_TEMPLATE
            loaded[ref] = (model, tok, dev)
        return loaded[ref]

    def respond(message, history, ref, max_new_tokens, temperature):
        model, tok, dev = get(ref)
        def text(c):  # Gradio 6 may hand content over as a list of typed parts
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))

        msgs = [{"role": h["role"], "content": text(h["content"])} for h in history]
        msgs.append({"role": "user", "content": text(message)})
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**enc, streamer=streamer, max_new_tokens=int(max_new_tokens), repetition_penalty=1.1,
                      eos_token_id=[tok.convert_tokens_to_ids(t) for t in STOP_TOKENS], pad_token_id=tok.pad_token_id)
        kwargs |= {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0 else {"do_sample": False}
        Thread(target=lambda: torch.no_grad()(model.generate)(**kwargs), daemon=True).start()
        text = ""
        for piece in streamer:
            text += piece
            yield text

    with gr.Blocks(title="Wasl-0.5B") as demo:
        gr.Markdown("## Wasl-0.5B · وصل\nA 0.5B bilingual Urdu-English assistant. Write in Urdu or English.")
        model = gr.Dropdown(models, value=models[0], label="Model")
        with gr.Row():
            tokens = gr.Slider(32, 1024, value=384, step=32, label="Max new tokens")
            temp = gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="Temperature (0 = greedy)")
        gr.ChatInterface(respond, additional_inputs=[model, tokens, temp],
                         examples=[[e, models[0], 384, 0.0] for e in EXAMPLES], chatbot=gr.Chatbot(height=480))
    return demo


def launch(cfg: ExperimentConfig, paths: ExperimentPaths, models: list[str], share: bool = False, port: int = 7860):
    build_demo(cfg, paths, models).queue().launch(share=share, server_port=port, css=CSS)
