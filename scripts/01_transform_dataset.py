"""Clean, normalise and deduplicate the Urdu corpus and the English replay buffer."""
from wasl.data.clean import build_clean_corpus
from wasl.runlog import experiment_parser, step

a = experiment_parser(__doc__).parse_args()
with step(a.experiment, __file__) as st:
    st.summary = build_clean_corpus(st.cfg, st.paths)["documents"]
    st.output(st.paths.data / "clean")
