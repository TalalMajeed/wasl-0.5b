"""Score every response: script-language and chrF always, LLM-as-a-judge unless --auto-only."""
from wasl.eval.judge import auto_score_all, judge_all
from wasl.runlog import experiment_parser, step

p = experiment_parser(__doc__)
p.add_argument("--auto-only", action="store_true", help="skip the LLM judge (no API key needed)")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    models = st.cfg.eval.gen_models
    st.summary["auto_rows"] = len(auto_score_all(st.paths, models))
    if not a.auto_only:
        st.summary |= judge_all(st.cfg, st.paths, models)
    st.output(st.paths.outputs / "judge")
