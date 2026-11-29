"""Build the bilingual ChatML SFT set (Urdu + English instructions)."""
from wasl.data.sft import build_sft_dataset
from wasl.runlog import experiment_parser, step

a = experiment_parser(__doc__).parse_args()
with step(a.experiment, __file__) as st:
    s = build_sft_dataset(st.cfg, st.paths)
    st.summary = {"train": s["train"], "val": s["val"]}
    st.output(st.paths.data / "sft")
