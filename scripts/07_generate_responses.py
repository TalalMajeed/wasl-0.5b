"""Answer the 60 bilingual evaluation prompts with every model in eval.gen_models."""
from wasl.eval.generate import generate_all
from wasl.runlog import experiment_parser, step

p = experiment_parser(__doc__)
p.add_argument("--models", nargs="+", help="override eval.gen_models")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    st.summary = generate_all(st.cfg, st.paths, a.models or st.cfg.eval.gen_models)
    st.output(st.paths.outputs / "generations")
