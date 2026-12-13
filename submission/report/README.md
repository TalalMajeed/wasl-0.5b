# Technical report sources

`CS417_Wasl-0.5B_Report.docx` (and its PDF) in `submission/` is built by these scripts, using the CS-333 OS
report as the formatting template (cover page, page border, footer, headings, lists, tables, captions).

```bash
python make_figures.py <Wasl-0.5B>/experiments figures      # black-and-white charts and diagrams
python term.py figures/term-quant.png "title" output.txt      # terminal-window figure from real output
python build_report.py CS333_Gp-A3_M15.docx <Wasl-0.5B>/experiments figures CS417_Wasl-0.5B_Report.docx
```

Every number is read from Saad's experiment folders (`wasl-v1`, `wasl-v1-stop`, `wasl-v1-six-models`)
and from `quant-results.json` (scripts/11_quantize.py on an Apple M4, 14 December 2026).
