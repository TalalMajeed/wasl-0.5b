# Technical report sources

`CS417_Wasl-0.5B_Report.docx` (and its PDF) in `submission/` is built by these scripts, using the CS-333 OS
report as the formatting template (cover page, page border, footer, headings, lists, tables, captions).

```bash
python make_figures.py <Wasl-0.5B>/experiments figures      # black-and-white charts and diagrams
python term.py figures/term-quant.png "title" output.txt      # terminal-window figure from real output
python build_report.py CS333_Gp-A3_M15.docx <Wasl-0.5B>/experiments figures CS417_Wasl-0.5B_Report.docx
```

The report reads the saved training and evaluation results in `wasl-v1`,
`wasl-v1-stop`, and `wasl-v1-six-models`. The deployment section uses the
[FP16 Mac scorecard](../../experiments/mac-translation-baseline/baseline-f16.json)
and the [historical quantization measurements](quant-results.json) from the
Apple M4 run on 14 December 2026. The earlier Q4 simulator images remain labeled
as historical evidence.
