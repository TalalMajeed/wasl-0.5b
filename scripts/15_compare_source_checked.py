"""Score the three offline summarization arms with local NLI and exact format checks."""
from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from wasl.eval.metrics import detected_lang
from wasl.paths import ROOT
from wasl.source_check import EXCERPT_LABEL, complete_pair, sentences, words

EXPERIMENT = ROOT / "experiments/wasl-source-check"
ARMS = ("single", "unchecked_rewrite", "checked_rewrite")
ARM_NAMES = dict(zip(ARMS, ("Single draft", "Unchecked rewrite", "Checked rewrite")))
THRESHOLD = 0.5
# Separate diagnostic pairs. Their English and Urdu premises are absent from the benchmark.
PROBES = (
    ("en", "quantity", "Each of two crates holds 42 jars. Five jars were sent away.",
     "Two crates have a capacity of 42 jars each.", "Each crate holds five jars."),
    ("en", "time", "The depot visit moved from June 8 to June 12.",
     "The depot visit is now on June 12.", "The depot visit is now on June 8."),
    ("en", "role", "Nola lent Haris her camera for a day.",
     "Haris borrowed Nola's camera for a day.", "Haris lent Nola his camera."),
    ("en", "negation", "Sketches may be photographed but visitors cannot photograph the letters.",
     "Visitors cannot photograph the letters.", "Visitors are allowed to photograph the letters."),
    ("ur", "quantity", "ہر ڈبے میں ۴۲ شیشیاں آتی ہیں۔ پانچ شیشیاں باہر بھیجی گئی ہیں۔",
     "ایک ڈبے میں بیالیس شیشیوں کی گنجائش ہے۔", "ہر ڈبے میں پانچ شیشیاں آتی ہیں۔"),
    ("ur", "time", "معائنہ منگل کے بجائے جمعے کو ہوگا۔",
     "معائنہ اب جمعے کو ہوگا۔", "معائنہ اب منگل کو ہوگا۔"),
    ("ur", "role", "ندا نے اپنا کیمرہ حمید کو ایک دن کے لیے دیا۔",
     "حمید نے ندا سے ایک دن کے لیے کیمرہ لیا۔", "حمید نے اپنا کیمرہ ندا کو دیا۔"),
    ("ur", "negation", "خاکوں کی تصویر لی جا سکتی ہے مگر خطوط کی تصویر لینا منع ہے۔",
     "خطوط کی تصویر لینا منع ہے۔", "خطوط کی تصویر لی جا سکتی ہے۔"),
)


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def content(row):
    if row["kind"] == "excerpt":
        prefix = EXCERPT_LABEL[row["language"]] + "\n\n"
        if not row["response"].startswith(prefix):
            raise ValueError(f"Missing excerpt label for {row['id']}")
        return row["response"][len(prefix):]
    return "" if row["kind"] == "abstention" else row["response"]


def nli(model_path, pairs):
    if not (model_path / "model.safetensors").is_file():
        raise ValueError(f"Local scoring model unavailable at {model_path}")
    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).eval()
    indexes = {name.lower(): i for i, name in model.config.id2label.items()}
    if set(indexes) != {"entailment","neutral","contradiction"}:
        raise ValueError("Unexpected label mapping for local NLI model")
    output = {}
    # Similar lengths in a batch reduce padded encoder computation.
    pairs = sorted(pairs, key=lambda p: len(p[0])+len(p[1]))
    with torch.inference_mode():
        for start in range(0,len(pairs),12):
            batch=pairs[start:start+12]
            premise,hypothesis=zip(*batch,strict=True)
            encoded=tok(list(premise),list(hypothesis),return_tensors="pt",padding=True,
                        truncation=True,max_length=512)
            values=model(**encoded).logits.softmax(dim=-1).tolist()
            for pair,scores in zip(batch,values,strict=True):
                output[pair]={name:scores[i] for name,i in indexes.items()}
            if start % 120 == 0:
                print(f"Local scoring {start+len(batch)}/{len(pairs)} pairs",flush=True)
    return output


def entailed(scores):
    return scores["entailment"] >= THRESHOLD


def aggregate(rows):
    delivered = [r for r in rows if r["kind"] not in ("excerpt","abstention")]
    return {
        "prompts": len(rows),
        "generated_summaries": len(delivered),
        "source_excerpts": sum(r["kind"] == "excerpt" for r in rows),
        "abstentions": sum(r["kind"] == "abstention" for r in rows),
        "exactly_two_sentences": sum(r["two_sentences"] for r in delivered),
        "detected_language_matches": sum(r["language_match"] for r in delivered),
        "all_answer_sentences_supported": sum(r["all_supported"] for r in delivered),
        "nli_supported_two_sentence_summaries": sum(r["two_sentences"] and r["all_supported"] for r in delivered),
        "generated_key_facts_retained": sum(r["facts_retained"] for r in delivered),
        "generated_key_facts_possible": 3*len(delivered),
        "key_facts_retained_in_all_delivered_text": sum(r["facts_retained"] for r in rows),
        "key_facts_possible": 3*len(rows),
        "final_generation_natural_stops": sum(r["last_finish"]=="stop" for r in rows),
        "all_generations_natural_stops": sum(r["all_calls_naturally_stopped"] for r in rows),
        "mean_calls": mean(r["calls"] for r in rows),
        "mean_generated_tokens": mean(r["generated_tokens"] for r in rows),
        "median_seconds": median(r["seconds"] for r in rows),
        "p95_seconds": sorted(r["seconds"] for r in rows)[math.ceil(0.95*len(rows))-1],
    }


def write_report(output, metrics):
    lines = ["# Offline Wasl verification comparison", "",
             "All runs used the repaired Urdu checkpoint and the same 60 fresh passages. "
             "The benchmark reused each initial draft to isolate the effect of the two rewrite approaches.", "",
             "## All passages", "",
             "| Setup | Generated summaries | Labeled excerpts | Two-sentence summaries | Final generation stopped | Model calls per prompt | Median time |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        m=metrics["all"][arm]
        lines.append(f"| {ARM_NAMES[arm]} | {m['generated_summaries']} | {m['source_excerpts']} | "
                     f"{m['exactly_two_sentences']} | {m['final_generation_natural_stops']}/60 | "
                     f"{m['mean_calls']:.2f} | {m['median_seconds']:.2f} s |")
    lines += ["", "## Local factuality estimates", "",
              "The [mDeBERTa model](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) "
              "scored whether each output sentence is supported by the passage and whether each key fact is supported by the output. "
              "We used the same 0.50 entailment threshold for both languages. "
              "These are classifier estimates and may misread quantities, paraphrases, and roles. "
              "Excerpts are excluded from the summary columns.", "",
              "| Language | Setup | Supported two-sentence summaries | Key facts in all delivered text |",
              "| --- | --- | ---: | ---: |"]
    for key,label in (("ur","Urdu"),("en","English")):
        for arm in ARMS:
            m=metrics[key][arm]
            lines.append(f"| {label} | {ARM_NAMES[arm]} | {m['nli_supported_two_sentence_summaries']}/30 | "
                         f"{m['key_facts_retained_in_all_delivered_text']}/{m['key_facts_possible']} |")
    lines += ["", "See the JSON metrics for separate coverage of generated summaries, abstentions, and tail latency.", ""]
    output.write_text("\n".join(lines),encoding="utf-8")


def write_loop_report(output, metrics):
    arms = tuple(metrics["all"])
    titles = {"single": "Unchanged", "prefill_loop": "Prefill only", "decode_loop": "Prefill + decode",
              "loop_lora": "Loop-trained LoRA", "native_lora": "Original LoRA"}
    decode = "decode_loop" in arms
    generator = metrics["measurement"]["generator"]
    adapter = generator.get("adapter_training")
    native_adapter = generator.get("native_adapter_training")
    if native_adapter:
        title = "Wasl saved LoRA adapter comparison"
        introduction = (
            "The saved native-depth LoRA adapter answered the same 60 passages on the Mac. "
            "The unchanged checkpoint and loop-trained adapter answers came from the previous run "
            "with the same checkpoint, prompts, and greedy generation settings. All 180 answers were rescored together offline. "
            "The original adapter updated projections throughout the model. The loop-trained adapter updated layers 10–13 "
            "and ran the two damped passes during prefill and decoding. Adapter coverage and inference depth both differ. "
            "[Run configuration](answers.metadata.json)"
        )
    elif adapter:
        title = "Wasl loop-trained LoRA pilot"
        titles["decode_loop"] = "Frozen checkpoint + loop"
        introduction = (
            f"One rank-{adapter['lora_rank']} adapter trained for {adapter['steps']} updates on "
            f"{adapter['examples']:,} existing bilingual examples, with {adapter['trainable_parameters']:,} trainable parameters. "
            "Both training passes used causal teacher forcing over the full sequence with the KV cache disabled. "
            "Evaluation used the same 60 held-out passages in all three arms. Both looped arms repeated layers 10–13 "
            "at damping 0.5 during prefill and decoding. At generation time, each decode step kept first-pass KV entries, "
            "so its second pass saw first-pass history. The base checkpoint checksum matched across training and evaluation. "
            "The comparisons measure the adapted system against the unchanged and frozen-loop baselines. "
            "Isolating the effect of training with the loop would require a matched LoRA run at native depth. "
            "[Training configuration](training.json), [loss and gradient trace](training-curve.jsonl)"
        )
    else:
        title = f"Wasl {'prefill and decode' if decode else 'prefill'} loop benchmark"
        cache_note = ("The prefill-only arm decoded at native depth. The third arm applied the same loop to each decode step. "
                      "Both decode substeps attended to the same history, with only the first substep retained in the KV cache. "
                      if decode else "The first application wrote the KV cache and decoding ran at native depth. ")
        introduction = ("The same repaired checkpoint answered 60 passages in each mode on the Mac. "
                        "The loop applied each of four middle layers twice with damping 0.5 during the prompt pass. "
                        + cache_note +
                        "The checkpoint checksum matched before and after the run. "
                        "[Training-free looping preprint](https://arxiv.org/html/2605.23872v1)")
    lines = [f"# {title}", "", introduction, "",
             "## Delivery and timing", "",
             "| Setup | Two complete sentences | Natural stops | High source overlap | Median tokens | Median prefill | Median total |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in arms:
        m = metrics["all"][arm]
        lines.append(f"| {titles[arm]} | {m['exactly_two_sentences']}/60 | {m['final_generation_natural_stops']}/60 | "
                     f"{m['high_source_overlap']}/60 | {m['median_generated_tokens']:g} | {m['median_prefill_seconds']*1000:.1f} ms | "
                     f"{m['median_seconds']:.2f} s |")
    timing_note = ("The original LoRA was timed on the same Mac in a separate session from the two controls."
                   if native_adapter else "The setup order rotated within the same session.")
    lines.extend([
        "", "Prefill timing covers the synchronized model backbone forward pass. Total timing includes tokenization and generation. "
        "Each mode used warm, single-request timings. " + timing_note + " High source overlap means a normalized "
        "token-sequence similarity of at least 0.80 to the source passage.", "",
        "## Local factuality estimates", "",
        "The [same local multilingual classifier](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) "
        "scored every mode. These are estimates of source support and key-fact coverage. A copied passage can retain facts "
        "and still fail the summary instruction.", "",
        "| Language | Setup | Two complete sentences | Supported two-sentence summaries | Key facts estimated retained | Natural stops |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for language, label in (("ur", "Urdu"), ("en", "English")):
        for arm in arms:
            m = metrics[language][arm]
            lines.append(f"| {label} | {titles[arm]} | {m['exactly_two_sentences']}/30 | "
                         f"{m['nli_supported_two_sentence_summaries']}/30 | "
                         f"{m['key_facts_retained_in_all_delivered_text']}/90 | {m['final_generation_natural_stops']}/30 |")
    lines.extend(["", "See [paired outputs](answers.jsonl), [per-answer scores](per_answer_scores.jsonl), "
                   "and [full metrics](comparison.json) for exact results.", ""])
    output.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers",type=Path,required=True)
    parser.add_argument("--nli-model",type=Path,required=True)
    parser.add_argument("--prefill-loop",action="store_true",help="Score transformer-layer loop benchmark arms")
    args=parser.parse_args()
    prompts_path=EXPERIMENT/"prompts_v1.jsonl"
    prompts={r["id"]:r for r in load(prompts_path)}
    labels={r["id"]:r for r in load(EXPERIMENT/"key_facts_v1.jsonl")}
    run=json.loads(args.answers.with_suffix(".metadata.json").read_text())
    assert hashlib.sha256(prompts_path.read_bytes()).hexdigest()==run["prompt_sha256"]
    answers=load(args.answers)
    arms=tuple(run["arms"]) if args.prefill_loop else ARMS
    if args.prefill_loop and arms not in (("single","prefill_loop"),("single","prefill_loop","decode_loop"),
                                        ("single","decode_loop","loop_lora"),("single","native_lora","loop_lora")):
        raise ValueError("Unexpected transformer-loop benchmark arms")
    assert len(answers)==len(prompts)*len(arms) and {(r["id"],r["arm"]) for r in answers}=={
        (pid,arm) for pid in prompts for arm in arms
    }
    pairs=set()
    for row in answers:
        text=content(row)
        source=" ".join(labels[row["id"]]["source_sentences"])
        pairs.update((source,s) for s in sentences(text))
        if text:
            pairs.update((text,f["claim"]) for f in labels[row["id"]]["key_facts"])
    pairs.update((p,h) for _,_,p,a,b in PROBES for h in (a,b))
    score=nli(args.nli_model,pairs)
    per_answer=[]
    for row in answers:
        text=content(row)
        label=labels[row["id"]]
        source=" ".join(label["source_sentences"])
        clauses=sentences(text)
        checks=[score[source,c] for c in clauses]
        facts=[score[text,f["claim"]] for f in label["key_facts"]] if text else []
        row_metrics={
            **{k:row[k] for k in ("id","language","arm","kind","seconds","calls","generated_tokens",
                                 "all_calls_naturally_stopped")},
            "last_finish":row["attempts"][-1]["finish"], "language_match":detected_lang(text)==row["language"],
            "two_sentences":complete_pair(clauses), "sentence_count":len(clauses),
            "all_supported":bool(checks) and all(entailed(s) for s in checks),
            "facts_retained":sum(entailed(s) for s in facts),
            "sentence_support":checks,
            "key_fact_support":{f["id"]:s for f,s in zip(label["key_facts"],facts)},
        }
        if args.prefill_loop:
            row_metrics.update(prefill_backbone_seconds=row["prefill_backbone_seconds"],
                               source_overlap=SequenceMatcher(None,words(source),words(text),autojunk=False).ratio())
        per_answer.append(row_metrics)
    metrics={
        lang:{arm:aggregate([r for r in per_answer if r["arm"]==arm and (lang=="all" or r["language"]==lang)])
              for arm in arms} for lang in ("all","ur","en")
    }
    if args.prefill_loop:
        for lang, group in metrics.items():
            for arm, summary in group.items():
                rows=[r for r in per_answer if r["arm"]==arm and (lang=="all" or r["language"]==lang)]
                summary.update(median_prefill_seconds=median(r["prefill_backbone_seconds"] for r in rows),
                               median_generated_tokens=median(r["generated_tokens"] for r in rows),
                               high_source_overlap=sum(r["source_overlap"]>=0.80 for r in rows))
    diagnostics=Counter()
    for lang,task,p,true,false in PROBES:
        for expected,h in ((True,true),(False,false)):
            predicted=entailed(score[p,h])
            diagnostics[f"{lang}_right" if expected==predicted else f"{lang}_wrong"]+=1
    metrics["measurement"]={"generator":run,"local_nli_threshold":THRESHOLD,"independent_probe_results":dict(diagnostics)}
    output=args.answers.parent
    (output/"per_answer_scores.jsonl").write_text(
        "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in per_answer),encoding="utf-8")
    (output/"comparison.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    report = write_loop_report if args.prefill_loop else write_report
    report(output/"report.md",metrics)
    print(json.dumps(metrics["all"],indent=2),flush=True)


if __name__=="__main__":
    main()
