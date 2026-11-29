"""Tokenise the clean corpus and pack one Urdu-English CPT mix per run, plus held-out sets."""
from wasl.data.mix import build_cpt_mixes
from wasl.runlog import experiment_parser, step

a = experiment_parser(__doc__).parse_args()
with step(a.experiment, __file__) as st:
    s = build_cpt_mixes(st.cfg, st.paths)
    st.summary = {k: v["blocks"] for k, v in s["runs"].items()}
    st.output(st.paths.data / "cpt"); st.output(st.paths.data / "heldout")
