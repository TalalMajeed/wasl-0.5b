# Submission

The [public submission folder on Google Drive](https://drive.google.com/drive/folders/1hg6urp5AARJOyN65WA-jbz7tp0pbLHSZ)
contains the clean project ZIP and individual submission documents.

The ZIP includes the source code, submission documents, and saved evaluation
results. Get the model weights from Hugging Face. To rerun training with the
original Assignment 01 corpus, set `data.urdu.drive_folder` to a folder you
can access that contains `train.txt`, `val.txt`, and `test.txt`.

| File | What it is |
|---|---|
| [Technical report (PDF)](CS417_Wasl-0.5B_Report.pdf) · [Editable DOCX](CS417_Wasl-0.5B_Report.docx) | The final Wasl-0.5B report. |
| [Report sources](report/README.md) | Figure and document builders with reproduction commands. |

The report draws on the [full training run](../experiments/wasl-v1/report.html),
[stop-token calibration](../experiments/wasl-v1-stop/report.html),
[six-model benchmark](../experiments/wasl-v1-six-models/ranking.md), and
[quantization results](report/quant-results.json). The
[source-checked summarization experiments](../experiments/wasl-source-check/README.md)
include their own reports and audits.

The local browser and Flutter builds use the 994 MB FP16 GGUF. Local Chrome
produced the expected responses for the four curated examples. The hosted browser
demo serves Q4_K_M. The FP16 phone build awaits a physical-device test. The
quantization table and simulator screenshots document the earlier comparison.

For the presentation, use the [demo walkthrough](../demo/README.md#presentation-walkthrough)
and cite the [Mac translation scorecards](../experiments/mac-translation-baseline/report.md)
when discussing translation quality. The [Wasl release (Transformers and FP16 GGUF)](https://huggingface.co/SadCan/Wasl-0.5B)
and [research adapters](https://huggingface.co/SadCan/Wasl-0.5B-Research) are in Saad’s
Hugging Face account. See the [Flutter app](../mobile/README.md) for the phone build.
