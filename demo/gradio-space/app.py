"""Wasl-0.5B live demo (Hugging Face Space).

Same behaviour as the phone app: pick a task mode, type only the text, and the
app adds the fixed instruction the model was fine-tuned and evaluated with.
Each message is answered on its own (the model was trained on single turns),
with greedy decoding and repetition penalty 1.1, as in the evaluation.
"""
from concurrent.futures import Future
import os
from threading import Thread
from time import perf_counter

import gradio as gr
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("WASL_MODEL_PATH", "TalalCoder/Wasl-0.5B")
SCORECARD = os.environ.get("WASL_SCORECARD") == "1"
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
STOP_IDS = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]

MODES = {
    "Chat": "",
    "English → Urdu": "Translate into Urdu: ",
    "Urdu → English": "درج ذیل جملے کا انگریزی میں ترجمہ کریں: ",
    "Summarise": "Summarize in one sentence: ",
}

EXAMPLES = [
    ["The weather is very pleasant today.", "English → Urdu"],
    ["لاہور اپنے کھانوں کے لیے مشہور ہے۔", "Urdu → English"],
    ["What is the capital of Pakistan?", "Chat"],
    ["The Indus River flows through Pakistan and supports farming across Punjab and Sindh, "
     "providing water for millions of people.", "Summarise"],
]


def stream_answer(text, mode, max_new_tokens):
    started = perf_counter()
    prompt = MODES[mode] + text.strip()
    messages = [{"role": "user", "content": prompt}]
    rendered_prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok(rendered_prompt, add_special_tokens=False, return_tensors="pt")
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    limit = int(max_new_tokens)
    kwargs = dict(**ids, streamer=streamer, max_new_tokens=limit, do_sample=False,
                  repetition_penalty=1.1, eos_token_id=STOP_IDS, pad_token_id=tok.pad_token_id)
    generation = Future()

    def generate():
        try:
            with torch.no_grad():
                generation.set_result(model.generate(**kwargs))
        except Exception as exc:
            generation.set_exception(exc)
            streamer.end()

    Thread(target=generate, daemon=True).start()
    out = ""
    first_text_ms = None
    for piece in streamer:
        if first_text_ms is None and piece.strip():
            first_text_ms = (perf_counter() - started) * 1000
        out += piece
        yield out, None
    tokens = generation.result()[0, ids.input_ids.shape[1]:].tolist()
    finish_reason = "stop" if tokens and tokens[-1] in STOP_IDS else "length"
    yield out, {
        "text": out,
        "rendered_prompt": rendered_prompt,
        "prompt_tokens": ids.input_ids.shape[1],
        "generated_tokens": len(tokens),
        "finish_reason": finish_reason,
        "first_text_ms": first_text_ms,
        "elapsed_ms": (perf_counter() - started) * 1000,
        "decode": {"max_new_tokens": limit, "temperature": 0, "repetition_penalty": 1.1,
                   "stop_tokens": tok.convert_ids_to_tokens(STOP_IDS)},
        "runtime": {"transformers": transformers.__version__, "torch": torch.__version__,
                    "gradio": gr.__version__, "device": str(model.device), "dtype": str(model.dtype),
                    "threads": torch.get_num_threads()},
    }


def answer(text, mode, max_new_tokens):
    if not (text or "").strip():
        yield ""
        return
    for out, telemetry in stream_answer(text, mode, max_new_tokens):
        if telemetry is None:
            yield out


def scorecard_answer(text, mode, max_new_tokens):
    for _, telemetry in stream_answer(text, mode, max_new_tokens):
        if telemetry is not None:
            return telemetry


CSS = """
.urdu textarea, .urdu .prose { font-size: 18px; line-height: 1.7; }
footer { display: none !important; }
"""

with gr.Blocks(title="Wasl-0.5B") as demo:
    gr.Markdown(
        "# Wasl-0.5B\n"
        "A 0.5B bilingual **Urdu-English** assistant: Qwen2.5-0.5B after continual pre-training on Urdu "
        "and supervised fine-tuning. CS-417 Large Language Models, NUST SEECS.  \n"
        "Pick a mode and type only the text. Works best for translation and short questions; "
        "like any 0.5B model it can state wrong facts. "
        "[Model](https://huggingface.co/TalalCoder/Wasl-0.5B) · "
        "[GGUF for phones](https://huggingface.co/TalalCoder/Wasl-0.5B-GGUF)"
    )
    mode = gr.Radio(list(MODES), value="Chat", label="Mode")
    inp = gr.Textbox(label="Your text", lines=3, rtl=False, elem_classes="urdu",
                     placeholder="Type in Urdu or English")
    with gr.Row():
        send = gr.Button("Send", variant="primary")
        clear = gr.Button("Clear")
    out = gr.Textbox(label="Wasl", lines=6, elem_classes="urdu", interactive=False)
    tokens = gr.Slider(32, 512, value=256, step=32, label="Max new tokens")
    gr.Examples(EXAMPLES, inputs=[inp, mode], label="Try these")
    send.click(answer, [inp, mode, tokens], out)
    inp.submit(answer, [inp, mode, tokens], out)
    clear.click(lambda: ("", ""), None, [inp, out])
    if SCORECARD:
        scorecard = gr.Button(visible=False)
        scorecard_tokens = gr.Number(minimum=1, maximum=512, precision=0, visible=False)
        result = gr.JSON(visible=False)
        scorecard.click(scorecard_answer, [inp, mode, scorecard_tokens], result, api_name="scorecard")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(css=CSS)
