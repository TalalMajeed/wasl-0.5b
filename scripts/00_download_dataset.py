"""Download every raw source (Urdu corpus, English replay buffer, SFT data) into data/raw/."""
from wasl.data.download import download_all
from wasl.runlog import experiment_parser, step

p = experiment_parser(__doc__)
p.add_argument("--only", nargs="+", choices=["urdu", "english", "sft"], help="download only these parts")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    st.summary = download_all(st.cfg, set(a.only) if a.only else None)
