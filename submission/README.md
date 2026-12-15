# Submission

The [public submission folder on Google Drive](https://drive.google.com/drive/folders/1hg6urp5AARJOyN65WA-jbz7tp0pbLHSZ)
contains the clean project ZIP and individual submission documents.

The ZIP includes the source code, submission documents, and saved evaluation
results. Get the model weights from Hugging Face. To rerun training with the
original Assignment 01 corpus, set `data.urdu.drive_folder` to a folder you
can access that contains `train.txt`, `val.txt`, and `test.txt`.

| File | What it is |
|---|---|
| [Semester Project.pdf](Semester%20Project.pdf) | The CS-417 course specification. |
| [assignment-01-report.pdf](assignment-01-report.pdf) | The Urdu corpus and BPE tokenizer report for Assignment 01. |
| [Technical report (PDF)](CS417_Wasl-0.5B_Report.pdf) · [Editable DOCX](CS417_Wasl-0.5B_Report.docx) | The final Wasl-0.5B report. |
| [Report sources](report/README.md) | Figure and document builders with reproduction commands. |

The report draws on the [full training run](../experiments/wasl-v1/report.html),
[stop-token calibration](../experiments/wasl-v1-stop/report.html),
[six-model benchmark](../experiments/wasl-v1-six-models/ranking.md), and
[quantization results](report/quant-results.json). The
[source-checked summarization experiments](../experiments/wasl-source-check/README.md)
include their own reports and audits.

The submission documents describe the 994 MB FP16 GGUF configured for the browser
and Flutter demos. Local Chrome passed the four presentation prompts. The hosted
rollout and physical-phone test are pending. The quantization table and simulator
screenshots document the earlier comparison.

For the presentation, use the [demo walkthrough](../demo/README.md#presentation-walkthrough)
and cite the [Mac translation scorecards](../experiments/mac-translation-baseline/report.md)
when discussing translation quality. The [model weights](https://huggingface.co/SadCan/Wasl-0.5B)
and [research adapters](https://huggingface.co/SadCan/Wasl-0.5B-Research) are in Saad’s
Hugging Face account. See the [Flutter app](../mobile/README.md) for the phone build.
