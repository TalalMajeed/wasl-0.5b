"""Supervised fine-tuning in ChatML, from the base model or from a CPT run."""
from wasl.runlog import experiment_parser, step
from wasl.train.sft import train_sft

p = experiment_parser(__doc__)
p.add_argument("--run", nargs="+", help="SFT run names (default: every SFT run in the config)")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    for name in a.run or [r.name for r in st.cfg.sft_runs]:
        st.summary[name] = train_sft(st.cfg, st.paths, name)["final_eval"]
        st.output(st.paths.model_dir(name))
