"""Build GGUF files (f16, q8_0, q4_k_m, ...) for phones and laptops and measure what each level costs."""
from wasl.deploy.gguf import build_gguf
from wasl.runlog import experiment_parser, step

p = experiment_parser(__doc__)
p.add_argument("--run", help="model to quantise (default: quant.model, then report.final_model)")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    st.summary = build_gguf(st.cfg, st.paths, a.run)
    st.output(st.paths.outputs / "quant")
