"""Build experiments/<name>/report.html from what the experiment folder holds."""
from wasl.report.build import build_report
from wasl.runlog import experiment_parser, step

a = experiment_parser(__doc__).parse_args()
with step(a.experiment, __file__) as st:
    st.output(build_report(st.cfg, st.paths))
