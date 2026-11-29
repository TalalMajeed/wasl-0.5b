"""Continual pre-training of the base model on one (or every) CPT mix."""
from wasl.runlog import experiment_parser, step
from wasl.train.cpt import train_cpt

p = experiment_parser(__doc__)
p.add_argument("--run", nargs="+", help="CPT run names (default: every CPT run in the config)")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    for name in a.run or [r.name for r in st.cfg.cpt_runs]:
        st.summary[name] = train_cpt(st.cfg, st.paths, name)["final_eval"]
        st.output(st.paths.model_dir(name))
