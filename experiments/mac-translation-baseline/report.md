# Wasl Mac translation scorecards

## FP16 demo validation

The 994 MB FP16 GGUF is the model configured in the browser and Flutter
source builds. Local Chrome passed both translation smoke checks, the
Islamabad question and the Indus River summary. It also correctly reported
the one-token limit in the telemetry probe.

| Direction | Mean sentence chrF | Natural stops | Median first text | Median completion |
|---|---:|---:|---:|---:|
| English → Urdu | 32.72 | 10/10 | 97.0 ms | 451.7 ms |
| Urdu → English | 58.38 | 10/10 | 118.0 ms | 209.3 ms |

All 20 responses used the expected language by script. The results describe
local Chrome on the test Mac. The physical-phone test and hosted rollout
are pending. The bilingual error audit below applies to the earlier run.

[FP16 raw responses, telemetry, and hashes](baseline-f16.json)

## Earlier Q4_K_M baseline

The stop-calibrated Transformers checkpoint ran in local Gradio on CPU. The
released Q4_K_M weights ran in headless Chrome through Wllama 4.0.0 on the same
Apple silicon Mac. Both demos passed the weather and Lahore smoke checks
and reported a natural stop. Both correctly reported a length stop after
one generated token in the forced-cap check. The 20 benchmark cases used
identical rendered prompts and prompt token counts across the two runtimes.

This run compared float32 Transformers in Gradio with Q4_K_M in Chrome.
Its bilingual error audit provides context for the translation limitations.

[Raw responses, telemetry, and hashes](baseline.json) · [Reproduction instructions](../../demo/README.md#mac-translation-scorecard)

## Measured results

| Runtime | Direction | Mean sentence chrF | Natural stops | Material errors | Median first text | Median completion |
|---|---|---:|---:|---:|---:|---:|
| Gradio | English → Urdu | 32.72 | 10/10 | 9/10 | 298.9 ms | 2063.3 ms |
| Gradio | Urdu → English | 59.01 | 10/10 | 4/10 | 179.8 ms | 720.8 ms |
| Chrome | English → Urdu | 33.52 | 10/10 | 9/10 | 139.2 ms | 504.3 ms |
| Chrome | Urdu → English | 61.09 | 10/10 | 5/10 | 151.0 ms | 260.3 ms |

All outputs used the target language by script. Gradio used 2 inference threads.
Chrome used 5 WebAssembly threads. The latency figures describe this Mac and these settings.
The quality figures establish a baseline for comparing future candidates.

## Bilingual review

One bilingual review checked the 40 outputs against their source sentences.
An error is material when it changes, drops, or adds information that changes
the meaning. Natural paraphrases and minor differences in emphasis pass.
This is a single review of 20 source sentences, with ten in each direction.
The weather smoke sentence is also in the benchmark set.

| Case | Gradio | Browser |
|---|---|---|
| tra-en-01 | Pass | Pass |
| tra-en-02 | Omits closing the door and leaving | Omits closing the door and leaving |
| tra-en-03 | Changes brother to daughter and drops engineering | Keeps brother but changes the university and field of study |
| tra-en-04 | Replaces imagination with emotions | Replaces imagination with emotions |
| tra-en-05 | Omits the station, departure time, and schedule | Retains the train and the digit 8 but loses the meaning of the schedule |
| tra-en-06 | Replaces helping and respecting elders with a line about friends | Replaces helping and respecting elders with meeting friends |
| tra-en-07 | Replaces clean water with the sea | Omits water and its role in health |
| tra-en-08 | Replaces hospital work with university studies and drops five years | Keeps five years but changes the work and omits the hospital |
| tra-en-09 | Replaces the crowded weekend market with a claim about business | Replaces the crowded weekend market with unrelated details |
| tra-en-10 | Omits that communication became faster and easier | Conveys greater ease loosely but omits increased speed |
| tra-ur-01 | Pass | Pass |
| tra-ur-02 | Changes the grandfather and village to a friend's house and omits tomorrow | Keeps tomorrow but changes the destination to a park and omits the grandfather |
| tra-ur-03 | Replaces the book on the table with a book read by the moon | Replaces the book on the table with a book read by the moon |
| tra-ur-04 | Pass | Pass |
| tra-ur-05 | Pass | Pass |
| tra-ur-06 | Changes the request to speak slowly into a warning | Drops the request to speak slowly and reverses who does not understand whom |
| tra-ur-07 | Pass | Pass |
| tra-ur-08 | Changes advice to rest into advice to take medicine | Changes advice to rest into advice to take medicine |
| tra-ur-09 | Pass | Pass |
| tra-ur-10 | Pass | Adds an evening schedule absent from the source |

The smoke checks and correct script use verify that the demos run in both
directions. The benchmark also shows why release decisions need a review of
meaning. Both runtimes changed the doctor's advice from rest to medicine, even
though the output scored 74.36 chrF against the reference.
