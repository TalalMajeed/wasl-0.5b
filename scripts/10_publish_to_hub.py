"""Upload a merged model to the Hugging Face Hub (private unless --public)."""
from wasl.publish.hub import publish
from wasl.runlog import experiment_parser, step

p = experiment_parser(__doc__)
p.add_argument("--run", required=True, help="the trained run to upload")
p.add_argument("--repo", required=True, help="e.g. <user>/Wasl-0.5B")
p.add_argument("--public", action="store_true")
a = p.parse_args()
with step(a.experiment, __file__) as st:
    st.summary = publish(st.cfg, st.paths, a.run, a.repo, private=not a.public)
