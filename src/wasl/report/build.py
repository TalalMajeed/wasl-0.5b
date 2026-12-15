"""The experiment report: experiments/<name>/report.html.

Built only from files already in the experiment folder (config, run log,
stats, loss logs, perplexities, generations, verdicts), with sorted keys,
fixed number formats, a fixed bootstrap seed and no clock reads, so the same
folder always produces the same bytes. Sections whose inputs do not exist yet
say so instead of failing."""
from __future__ import annotations

import json
import random
from html import escape
from pathlib import Path
from statistics import mean

import yaml

from ..config import ExperimentConfig
from ..eval.generate import load_prompts
from ..paths import ExperimentPaths
from ..runlog import read_run_log
from .svg import bar_chart, line_chart

CATEGORIES = ("qa", "summarization", "translation")
LANG_NAME = {"ur": "Urdu", "en": "English"}


# ---------------------------------------------------------------- helpers
def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _n(v, digits: int = 2) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.{digits}f}"


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def _table(headers: list[str], rows: list[list], numeric_from: int = 1) -> str:
    th = "".join(f'<th class="{"num" if i >= numeric_from else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(
        f'<td class="{"num" if i >= numeric_from else ""}">{c if str(c).startswith("<") else escape(str(c))}</td>'
        for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _section(sid: str, title: str, body: str) -> str:
    return f'<section id="{sid}"><h2>{escape(title)}</h2>{body}</section>'


def _missing(what: str, script: str) -> str:
    return f'<p class="muted">Not run yet: {escape(what)} appears after <code>{escape(script)}</code>.</p>'


def _text(t: str) -> str:
    """Response text with direction set per paragraph (Urdu right-to-left)."""
    from ..eval.metrics import urdu_share

    def para(line):
        ur = (urdu_share(line) or 0) >= 0.5
        return f'<p dir="{"rtl" if ur else "ltr"}" class="{"ur" if ur else ""}">{escape(line)}</p>'

    return "".join(para(l) for l in t.split("\n") if l.strip()) or '<p class="muted">(empty)</p>'


# ---------------------------------------------------------------- sections
def _overview(cfg: ExperimentConfig) -> str:
    rows = [["Base model", cfg.base_model], ["Instruct baseline", cfg.instruct_model], ["Seed", str(cfg.seed)],
            ["CPT runs", ", ".join(f"{r.name} ({_pct(r.urdu_share)} Urdu)" for r in cfg.cpt_runs) or "none"],
            ["SFT runs", ", ".join(f"{r.name} (from {r.init})" for r in cfg.sft_runs) or "none"],
            ["Final model", cfg.report.final_model or "not chosen"], ["Judge", cfg.eval.judge.model]]
    return (f'<p>{escape(cfg.description)}</p>' if cfg.description else "") + _table(["Setting", "Value"], rows, 9)


def _run_log(paths: ExperimentPaths) -> str:
    log = read_run_log(paths)
    if not log:
        return '<p class="muted">No script has run in this experiment yet.</p>'
    def args(argv):
        out, skip = [], False
        for x in argv:
            if skip:
                skip = False
            elif x in ("--experiment", "-e"):
                skip = True
            elif not x.startswith("--experiment="):
                out.append(x)
        return " ".join(out) or "–"

    rows = [[str(i + 1), f"<code>{escape(r['script'])}</code>", args(r.get("argv", [])),
             r["started"].replace("T", " ").replace("Z", " UTC"), _n(r.get("seconds"), 1),
             f'<span class="st {r["status"]}">{r["status"]}</span>', r.get("device", "–"), r.get("git") or "–"]
            for i, r in enumerate(log)]
    return ("<p>Every script run in this experiment, in order. Arguments after the experiment name are shown.</p>"
            + _table(["#", "Script", "Arguments", "Started", "Seconds", "Status", "Device", "Commit"], rows, 4))


def _data(paths: ExperimentPaths) -> str:
    out = []
    clean = _json(paths.data / "clean" / "clean_stats.json")
    if clean:
        st = clean["steps"]
        rows = []
        for lang in ("urdu", "english"):
            for split in ("train", "val", "test"):
                k = f"{lang}_{split}"
                rows.append([f"{lang.title()} {split}", st.get(f"{k}_docs_in", 0), st.get(f"{k}_dropped_short", 0),
                             st.get(f"{k}_dropped_duplicate", 0), st.get(f"{k}_docs_out", 0),
                             _n(st.get(f"{k}_bytes_out", 0) / 1e6, 1), st.get(f"{k}_words_out", 0)])
        out.append("<h3>CPT corpus after cleaning</h3><p>Documents in and out of each cleaning step. Held-out "
                   "splits are deduplicated first, so no evaluation text survives in the training split.</p>"
                   + _table(["Split", "Docs in", "Too short", "Duplicates", "Docs out", "MB out", "Words"], rows))
        extra = [[k.replace("_", " "), v] for k, v in st.items()
                 if not any(k.startswith(f"{l}_{s}_") for l in ("urdu", "english") for s in ("train", "val", "test"))]
        if extra:
            out.append(_table(["Cleaning counter", "Count"], extra))
    else:
        out.append(_missing("corpus statistics", "01_transform_dataset.py"))
    mix = _json(paths.data / "mix_stats.json")
    if mix:
        rows = [[name, _pct(r["urdu_share"]), r["blocks"], r["urdu_tokens"], r["english_tokens"]]
                for name, r in sorted(mix["runs"].items())]
        held = [[k.replace("_", " "), v["tokens"], v["documents_used"], _n(v["tokens_per_word"])]
                for k, v in sorted(mix["heldout"].items())]
        streams = [[l, mix[f"{l}_train_stream"]["tokens"], _n(mix[f"{l}_train_stream"]["tokens_per_word"])]
                   for l in ("urdu", "english") if f"{l}_train_stream" in mix]
        out.append(f"<h3>CPT mixes</h3><p>Every run sees the same number of {mix['seq_len']}-token blocks; "
                   "only the Urdu share changes. Tokens are counted with the Qwen2.5 tokenizer.</p>"
                   + _table(["Run", "Urdu share", "Blocks", "Urdu tokens", "English tokens"], rows)
                   + _table(["Held-out set", "Tokens", "Documents", "Tokens per word"], held)
                   + (_table(["Training stream", "Tokens", "Tokens per word"], streams) if streams else ""))
    sft = _json(paths.data / "sft" / "sft_stats.json")
    if sft:
        st = sft["steps"]
        rows = [[k.replace("_", " "), v] for k, v in st.items()]
        out.append(f"<h3>SFT set</h3><p>{sft['train']:,} training and {sft['val']:,} validation conversations "
                   "in ChatML; loss is on the assistant turn only.</p>" + _table(["Counter", "Count"], rows))
    else:
        out.append(_missing("SFT statistics", "03_build_sft_dataset.py"))
    return "".join(out)


def _curves(cfg: ExperimentConfig, paths: ExperimentPaths) -> str:
    out = []
    for run in [r.name for r in cfg.cpt_runs] + [r.name for r in cfg.sft_runs]:
        log = _json(paths.outputs / "train" / run / "log_history.json")
        if not log:
            out.append(f"<h3>{escape(run)}</h3>" + _missing(f"loss curves for {run}", "04/05 training scripts"))
            continue
        hist = log["log_history"]
        series = [{"name": "train", "points": [(h["step"], h["loss"]) for h in hist if "loss" in h]}]
        for key, name in (("eval_urdu_loss", "val Urdu"), ("eval_english_loss", "val English"), ("eval_loss", "val")):
            pts = sorted({h["step"]: h[key] for h in hist if key in h}.items())  # one point per step
            if pts:
                series.append({"name": name, "points": pts})
        s = log["summary"]
        fe = ", ".join(f"{k.replace('eval_', '').replace('_loss', '')} {v:.3f}" for k, v in sorted(s["final_eval"].items()))
        kind = f"{_pct(s['urdu_share'])} Urdu CPT" if s["kind"] == "cpt" else f"SFT from {s['init']}"
        out.append(f"<h3>{escape(run)} <span class='muted'>· {escape(kind)}</span></h3>"
                   f"<p>{s['parameters']['trainable']:,} trainable parameters ({s['parameters']['percent']}%), "
                   f"{_n(s['train_runtime_s'] / 60, 1)} min. Final validation loss: {escape(fe)}.</p>"
                   + line_chart(series, "optimizer step", "loss"))
    return "".join(out) or '<p class="muted">No training runs are configured.</p>'


def _ppl(cfg: ExperimentConfig, paths: ExperimentPaths) -> tuple[str, dict]:
    res = {m: _json(paths.outputs / "ppl" / f"{m}.json") for m in cfg.eval.ppl_models}
    res = {k: v for k, v in res.items() if v}
    if not res:
        return _missing("perplexity", "06_evaluate_perplexity.py"), {}
    base = res.get("base")
    rows = []
    for m, r in res.items():
        d_ur = f"{100 * (r['urdu']['ppl'] / base['urdu']['ppl'] - 1):+.1f}%" if base else "–"
        d_en = f"{100 * (r['english']['ppl'] / base['english']['ppl'] - 1):+.1f}%" if base else "–"
        rows.append([m, _n(r["urdu"]["ppl"]), d_ur, _n(r["urdu"]["bits_per_byte"], 3),
                     _n(r["english"]["ppl"]), d_en, _n(r["english"]["bits_per_byte"], 3)])
    models = list(res)
    html = ("<p>Perplexity on the held-out <b>test</b> blocks (never used for training or for choosing "
            "checkpoints). Change is relative to the untouched base model; lower is better.</p>"
            + _table(["Model", "Urdu PPL", "vs base", "Urdu bits/byte", "English PPL", "vs base", "English bits/byte"], rows)
            + "<div class='pair'>"
            + bar_chart(models, [{"name": "Urdu PPL", "values": [res[m]["urdu"]["ppl"] for m in models]}], "Urdu perplexity")
            + bar_chart(models, [{"name": "English PPL", "values": [res[m]["english"]["ppl"] for m in models]}], "English perplexity")
            + "</div>")
    return html, res


def _q1(cfg: ExperimentConfig, ppl: dict) -> str:
    runs = sorted((r for r in cfg.cpt_runs if r.name in ppl), key=lambda r: r.urdu_share)
    if len(runs) < 2:
        return _missing("the Urdu-share comparison (two or more CPT runs with perplexity)", "06_evaluate_perplexity.py")
    pts_ur = [(100 * r.urdu_share, ppl[r.name]["urdu"]["ppl"]) for r in runs]
    pts_en = [(100 * r.urdu_share, ppl[r.name]["english"]["ppl"]) for r in runs]
    lo, hi = runs[0], runs[-1]
    ur_change = ppl[hi.name]["urdu"]["ppl"] / ppl[lo.name]["urdu"]["ppl"] - 1
    en_change = ppl[hi.name]["english"]["ppl"] / ppl[lo.name]["english"]["ppl"] - 1
    base = ppl.get("base")
    base_note = ""
    if base:
        base_note = (f" The untouched base model scores {base['urdu']['ppl']:.2f} on Urdu and "
                     f"{base['english']['ppl']:.2f} on English.")
    verdict = ("Yes: more Urdu bought Urdu fluency at a cost in English." if ur_change < 0 < en_change else
               "Not cleanly: the two perplexities did not move in opposite directions.")
    pct = lambda v: f"{100 * v:+.1f}%"
    fmt = lambda x: f"{x:.0f}%"
    return (f"<p class='answer'><b>{verdict}</b> Going from {_pct(lo.urdu_share)} to {_pct(hi.urdu_share)} Urdu at "
            f"the same token budget changes Urdu perplexity by {pct(ur_change)} and English perplexity by "
            f"{pct(en_change)}.{base_note}</p><div class='pair'>"
            + line_chart([{"name": "Urdu PPL", "points": pts_ur}], "Urdu share of CPT tokens", "Urdu perplexity (test)", x_fmt=fmt, markers=True)
            + line_chart([{"name": "English PPL", "points": pts_en}], "Urdu share of CPT tokens", "English perplexity (test)", x_fmt=fmt, markers=True)
            + "</div>")


def _scores(cfg: ExperimentConfig, paths: ExperimentPaths) -> tuple[dict, dict]:
    auto = {(r["id"], r["model"]): r for r in _jsonl(paths.outputs / "judge" / "auto_metrics.jsonl")}
    verdicts = {}
    for r in _jsonl(paths.outputs / "judge" / "verdicts.jsonl"):
        verdicts[(r["id"], r["model"])] = r  # the latest verdict for a prompt and model wins
    gens = {}
    for m in cfg.eval.gen_models:
        for g in _jsonl(paths.outputs / "generations" / f"{m}.jsonl"):
            gens[(g["id"], m)] = g["response"]
    # keep only verdicts for the response currently on disk
    import hashlib
    verdicts = {k: v for k, v in verdicts.items() if k in gens and
                v["key"].endswith(hashlib.sha1(gens[k].encode()).hexdigest()[:12])}
    return auto, verdicts


def _agg(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return mean(float(v) for v in vals)


def _judge(cfg: ExperimentConfig, paths: ExperimentPaths, auto: dict, verdicts: dict) -> str:
    models = [m for m in cfg.eval.gen_models if any(k[1] == m for k in auto)]
    if not models:
        return _missing("response scores", "07_generate_responses.py and 08_judge_responses.py")
    prompts = load_prompts()
    out = []
    rows = []
    for m in models:
        a = [auto[(p["id"], m)] for p in prompts if (p["id"], m) in auto]
        v = [verdicts[(p["id"], m)] for p in prompts if (p["id"], m) in verdicts]
        rows.append([m, len(v), _n(_agg(v, "overall")), _n(_agg(v, "correctness")), _n(_agg(v, "fluency")),
                     _n(_agg(v, "instruction_following")), _pct(_agg(v, "language_correct")),
                     _pct(_agg(v, "hallucination")), _pct(_agg(a, "language_match")), _n(_agg(a, "chrf"), 1)])
    out.append(f"<p>{len(prompts)} prompts: QA, summarisation and translation, half written in Urdu and half in "
               f"English. Judge: <code>{escape(cfg.eval.judge.model)}</code>, blind to the model name. "
               "Script language and chrF are computed without the judge.</p>"
               + _table(["Model", "Judged", "Overall /10", "Correct /5", "Fluency /5", "Follows /5",
                         "Right language (judge)", "Hallucinates", "Right language (script)", "chrF (translation)"], rows))
    stop_rows = []
    for m in models:
        generations = {g["id"]: g for g in _jsonl(paths.outputs / "generations" / f"{m}.jsonl")}
        if not any("finish_reason" in g for g in generations.values()):
            continue
        row = [m]
        for language in ("ur", "en"):
            reasons = [generations.get(p["id"], {}).get("finish_reason")
                       for p in prompts if p["expected_lang"] == language]
            measured = [reason for reason in reasons if reason in ("stop", "length")]
            row.append(f"{measured.count('stop')}/{len(measured)}" if measured else "—")
        stop_rows.append(row)
    if stop_rows:
        out.append("<h3>Natural stops by expected answer language</h3>"
                   "<p>A natural stop occurs when the model emits an end token within the generation limit.</p>"
                   + _table(["Model", "Urdu", "English"], stop_rows))
    if verdicts:
        cats = [f"{c[:3]}-{l}" for c in CATEGORIES for l in ("ur", "en")]
        series = []
        crow = []
        for m in models:
            vals = []
            for c in CATEGORIES:
                for l in ("ur", "en"):
                    v = [verdicts[(p["id"], m)] for p in prompts
                         if p["category"] == c and p["lang"] == l and (p["id"], m) in verdicts]
                    vals.append(_agg(v, "overall"))
            series.append({"name": m, "values": vals})
            crow.append([m] + [_n(x) for x in vals])
        out.append("<h3>Overall score by task and prompt language</h3>"
                   "<p>qa / sum / tra = QA, summarisation, translation; ur / en = the language the prompt is written in "
                   "(translation prompts ask for the other language).</p>"
                   + bar_chart(cats, series, "judge overall (1–10)") + _table(["Model"] + cats, crow))
    return "".join(out)


def _bootstrap_diff(a: list[float], b: list[float], seed: int = 0, n: int = 2000) -> tuple[float, float, float]:
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(n))
    return mean(diffs), boots[int(0.025 * n)], boots[int(0.975 * n)]


def _q2(cfg: ExperimentConfig, verdicts: dict, auto: dict) -> str:
    a, b = cfg.report.q2_cpt_sft, cfg.report.q2_direct_sft
    if not a or not b:
        return '<p class="muted">Set report.q2_cpt_sft and report.q2_direct_sft in the config.</p>'
    prompts = load_prompts()
    pairs = [(verdicts[(p["id"], a)], verdicts[(p["id"], b)], p) for p in prompts
             if (p["id"], a) in verdicts and (p["id"], b) in verdicts]
    if not pairs:
        return _missing(f"judge scores for both {a} and {b}", "08_judge_responses.py")
    xa, xb = [float(x["overall"]) for x, _, _ in pairs], [float(y["overall"]) for _, y, _ in pairs]
    d, lo, hi = _bootstrap_diff(xa, xb)
    wins = sum(x > y for x, y in zip(xa, xb))
    losses = sum(x < y for x, y in zip(xa, xb))
    ties = len(pairs) - wins - losses
    rows = []
    for lang in ("ur", "en"):
        for c in CATEGORIES:
            sel = [(x, y) for x, y, p in pairs if p["lang"] == lang and p["category"] == c]
            if sel:
                rows.append([f"{c} ({LANG_NAME[lang]} prompt)", _n(mean(x["overall"] for x, _ in sel)),
                             _n(mean(y["overall"] for _, y in sel)),
                             f"{mean(x['overall'] - y['overall'] for x, y in sel):+.2f}"])
    lm_a = _agg([auto[(p["id"], a)] for p in prompts if (p["id"], a) in auto], "language_match")
    lm_b = _agg([auto[(p["id"], b)] for p in prompts if (p["id"], b) in auto], "language_match")
    sig = lo > 0 or hi < 0
    verdict = (f"Yes: CPT then SFT scores higher." if d > 0 and sig else
               f"No: direct SFT scores higher." if d < 0 and sig else
               "No clear difference at this sample size.")
    return (f"<p class='answer'><b>{verdict}</b> Over {len(pairs)} paired prompts, <code>{escape(a)}</code> minus "
            f"<code>{escape(b)}</code> averages {d:+.2f} judge points (95% bootstrap interval {lo:+.2f} to {hi:+.2f}); "
            f"it wins {wins}, ties {ties} and loses {losses}. Right-language rate by script: "
            f"{_pct(lm_a)} versus {_pct(lm_b)}.</p>"
            + _table(["Task", a, b, "Difference"], rows))


def _failures(cfg: ExperimentConfig, paths: ExperimentPaths, auto: dict, verdicts: dict) -> str:
    m = cfg.report.final_model
    if not m:
        return '<p class="muted">Set report.final_model in the config.</p>'
    gens = {g["id"]: g["response"] for g in _jsonl(paths.outputs / "generations" / f"{m}.jsonl")}
    if not gens:
        return _missing(f"generations for {m}", "07_generate_responses.py")
    cases = []
    for p in load_prompts():
        a, v = auto.get((p["id"], m)), verdicts.get((p["id"], m))
        reasons = []
        if a and not a["language_match"]:
            reasons.append("wrong language")
        if a and a["code_switched"]:
            reasons.append("code-switching")
        if v and v["hallucination"]:
            reasons.append("hallucination")
        if v and v["overall"] <= 4:
            reasons.append(f"low score ({v['overall']}/10)")
        if reasons:
            cases.append((p, reasons, v))
    if not cases:
        return f"<p>No failure flags for <code>{escape(m)}</code>.</p>"
    counts = {}
    for _, rs, _ in cases:
        for r in rs:
            k = r.split(" (")[0]
            counts[k] = counts.get(k, 0) + 1
    items = "".join(
        f"<details><summary><code>{escape(p['id'])}</code> {escape(', '.join(rs))}</summary>"
        f"<div class='qa'><div><h4>Prompt</h4>{_text(p['prompt'])}</div><div><h4>{escape(m)}</h4>{_text(gens.get(p['id'], ''))}"
        + (f"<p class='muted'>Judge: {escape(v['rationale'])}</p>" if v else "") + "</div></div></details>"
        for p, rs, v in cases)
    return (f"<p>{len(cases)} of {len(gens)} responses from <code>{escape(m)}</code> carry a flag: "
            + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())) + ".</p>" + items)


def _samples(cfg: ExperimentConfig, paths: ExperimentPaths) -> str:
    models = cfg.eval.gen_models
    gens = {m: {g["id"]: g["response"] for g in _jsonl(paths.outputs / "generations" / f"{m}.jsonl")} for m in models}
    if not any(gens.values()):
        return _missing("sample responses", "07_generate_responses.py")
    pick = [p for p in load_prompts() if p["id"].endswith("-01")]
    out = []
    for p in pick:
        cells = "".join(f"<div><h4>{escape(m)}</h4>{_text(gens[m].get(p['id'], ''))}</div>" for m in models if gens[m])
        out.append(f"<details><summary><code>{escape(p['id'])}</code> {escape(p['prompt'].splitlines()[0][:90])}</summary>"
                   f"<div class='qa'><div><h4>Prompt</h4>{_text(p['prompt'])}</div>{cells}</div></details>")
    return "<p>The first prompt of each task and language, answered by every model.</p>" + "".join(out)


def _quant(paths: ExperimentPaths) -> str:
    q = _json(paths.outputs / "quant" / "results.json")
    if not q:
        return _missing("quantised models", "11_quantize.py")
    rows = [[r["type"], _n(r["size_mb"], 0), _n(r.get("urdu_ppl")), _n(r.get("english_ppl")),
             _n(r.get("tokens_per_s"), 1)] for r in q["variants"]]
    return (f"<p>GGUF builds of <code>{escape(q['model'])}</code> for on-device use, measured with llama.cpp "
            f"on {escape(q.get('device', 'this machine'))}.</p>"
            + _table(["Type", "Size (MB)", "Urdu PPL", "English PPL", "Tokens/s"], rows))


CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--fg:#0b0b0b;--fg2:#52514e;--fg3:#7a7975;--line:#e4e3df;--soft:#f3f2ef;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--s6:#008300;--s7:#6250d6;--s8:#e34948;--ok:#008300;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#1a1a19;--fg:#f0efec;--fg2:#c3c2b7;--fg3:#97968f;--line:#33332f;--soft:#242422;
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--s7:#9085e9;--s8:#e66767;--ok:#3fbf3f;--bad:#ef6b6b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
main{max-width:1040px;margin:0 auto;padding:40px 24px 80px}h1{font-size:28px;font-weight:600;margin:0 0 4px}
h2{font-size:20px;font-weight:600;margin:48px 0 12px;padding-top:16px;border-top:1px solid var(--line)}h3{font-size:16px;font-weight:600;margin:28px 0 8px}
h4{font-size:12px;font-weight:500;color:var(--fg3);margin:0 0 4px}p{margin:8px 0;max-width:75ch}.muted{color:var(--fg3)}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--soft);padding:1px 5px;border-radius:4px}
nav{display:flex;flex-wrap:wrap;gap:6px 16px;margin:16px 0 0;font-size:14px}nav a{color:var(--fg2)}
.tw{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{font-weight:500;color:var(--fg2)}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.st{font-size:12px;padding:1px 8px;border-radius:10px;background:var(--soft)}.st.ok{color:var(--ok)}.st.failed,.st.interrupted{color:var(--bad)}
.chart{margin:12px 0;max-width:760px}.chart svg{width:100%;height:auto;display:block}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:760px){.pair{grid-template-columns:1fr}}
.grid{stroke:var(--line);stroke-width:1}.axis{stroke:var(--fg3);stroke-width:1}.tick,.direct{fill:var(--fg2);font-size:11px}.label{fill:var(--fg3);font-size:12px}
.line{fill:none;stroke-width:2}.dot{stroke:var(--bg);stroke-width:2}
""" + "".join(f".line.s{i}{{stroke:var(--s{i})}}.dot.s{i},.bar.s{i},.sw.s{i}{{fill:var(--s{i});background:var(--s{i})}}" for i in range(1, 9)) + """
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12.5px;color:var(--fg2);margin-top:4px}.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.answer{background:var(--soft);padding:12px 16px;border-radius:8px;max-width:none}
details{border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:8px 12px}summary{cursor:pointer;font-size:14px}
.qa{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin-top:10px}.qa p{font-size:14px;margin:4px 0}
.ur{font-family:"Noto Nastaliq Urdu","Jameel Noori Nastaleeq","Noto Naskh Arabic",serif;line-height:2.1;text-align:right}
"""


def build_report(cfg: ExperimentConfig, paths: ExperimentPaths) -> Path:
    auto, verdicts = _scores(cfg, paths)
    ppl_html, ppl = _ppl(cfg, paths)
    sections = [
        ("overview", "Overview", _overview(cfg)),
        ("runs", "Pipeline run log", _run_log(paths)),
        ("data", "Data", _data(paths)),
        ("training", "Training and validation loss", _curves(cfg, paths)),
        ("ppl", "Perplexity before and after CPT", ppl_html),
        ("q1", "Question 1: does more Urdu cost English?", _q1(cfg, ppl)),
        ("judge", "LLM-as-a-judge evaluation", _judge(cfg, paths, auto, verdicts)),
        ("q2", "Question 2: CPT then SFT, or SFT alone?", _q2(cfg, verdicts, auto)),
        ("failures", "Failure cases", _failures(cfg, paths, auto, verdicts)),
        ("samples", "Sample responses", _samples(cfg, paths)),
        ("quant", "On-device builds", _quant(paths)),
        ("config", "Configuration", f"<pre><code>{escape(yaml.safe_dump(json.loads(cfg.model_dump_json()), sort_keys=False, allow_unicode=True))}</code></pre>"),
    ]
    nav = "".join(f'<a href="#{sid}">{escape(t.split(":")[0])}</a>' for sid, t, _ in sections)
    html = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(cfg.name)} · Wasl-0.5B experiment report</title><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap"><style>{CSS}</style></head><body><main>'
            f'<h1>Wasl-0.5B · {escape(cfg.name)}</h1><p class="muted">Experiment report, built from the files in '
            f'<code>experiments/{escape(cfg.name)}/</code>.</p><nav>{nav}</nav>'
            + "".join(_section(*s) for s in sections) + "</main></body></html>\n")
    paths.report.write_text(html)
    return paths.report
