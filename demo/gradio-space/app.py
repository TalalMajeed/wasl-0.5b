"""Wasl-0.5B live demo (Hugging Face Space).

Same behaviour as the phone app: pick a task mode, type only the text, and the
app adds the fixed instruction the model was fine-tuned and evaluated with.
Each message is answered on its own (the model was trained on single turns),
with greedy decoding and repetition penalty 1.1, as in the evaluation.
"""
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "TalalCoder/Wasl-0.5B"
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
    ["آج بارش ہو رہی ہے۔", "Urdu → English"],
    ["The Indus River flows through Pakistan and supports farming across Punjab and Sindh, "
     "providing water for millions of people.", "Summarise"],
    ["What is machine learning? Answer in one sentence.", "Chat"],
    ["What is the capital of Pakistan?", "Chat"],
]


def answer(text, mode, max_new_tokens):
    text = (text or "").strip()
    if not text:
        yield ""
        return
    prompt = MODES[mode] + text
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**ids, streamer=streamer, max_new_tokens=int(max_new_tokens), do_sample=False,
                  repetition_penalty=1.1, eos_token_id=STOP_IDS, pad_token_id=tok.pad_token_id)
    Thread(target=lambda: torch.no_grad()(model.generate)(**kwargs), daemon=True).start()
    out = ""
    for piece in streamer:
        out += piece
        yield out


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

demo.queue(default_concurrency_limit=2).launch(css=CSS)
