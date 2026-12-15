"""Fit an end-of-turn embedding for each selected, fully trained SFT checkpoint."""
from wasl.runlog import experiment_parser, step
from wasl.train.stop_token import calibrate_stop_row

parser = experiment_parser(__doc__)
parser.add_argument("--run", nargs="+", help="SFT run names (default: every configured SFT run)")
args = parser.parse_args()
with step(args.experiment, __file__) as record:
    for name in args.run or [run.name for run in record.cfg.sft_runs]:
        record.cfg.sft_run(name)
        output = record.paths.outputs / "train" / name / "end-token-row.safetensors"
        record.summary[name] = calibrate_stop_row(
            record.paths.model_dir(name), record.paths.data / "sft/train.jsonl", output, record.cfg.seed
        )
        record.output(output)
