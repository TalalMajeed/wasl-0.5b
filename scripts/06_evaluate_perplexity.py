"""Perplexity on held-out Urdu and English test text, for every model in eval.ppl_models."""
from wasl.eval.perplexity import evaluate_perplexity
from wasl.runlog import experiment_parser, step

p = experiment_parser(__doc__)
p.add_argument("--models", nargs="+", help="override eval.ppl_models")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    res = evaluate_perplexity(st.cfg, st.paths, a.models or st.cfg.eval.ppl_models)
    st.summary = {m: {"urdu": r["urdu"]["ppl"], "english": r["english"]["ppl"]} for m, r in res.items()}
    st.output(st.paths.outputs / "ppl")
