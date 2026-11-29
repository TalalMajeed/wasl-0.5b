"""Gradio bilingual chat demo (needs the demo extra: pip install -e '.[demo]')."""
from wasl.config import load_config
from wasl.demo.app import launch
from wasl.runlog import experiment_parser

p = experiment_parser(__doc__)
p.add_argument("--models", nargs="+", help="default: report.final_model and instruct")
p.add_argument("--share", action="store_true", help="public gradio.live link (for Colab)")
p.add_argument("--port", type=int, default=7860)
a = p.parse_args()
cfg, paths = load_config(a.experiment)
launch(cfg, paths, a.models or [m for m in (cfg.report.final_model, "instruct") if m], share=a.share, port=a.port)
