#!/usr/bin/env python3
"""
extract_wikipedia.py - turn the Urdu Wikipedia XML dump into plain-text documents.

    python -m wasl.corpus.extract_wikipedia data/raw/urwiki-latest-pages-articles.xml.bz2 data/raw/wiki_ur.jsonl

Own wiki-markup stripper (no external wiki parser):
  * only namespace-0 articles, redirects skipped
  * comments, <ref>, <gallery>, <math>, tables, templates ({{...}}, nested) removed
  * [[link|label]] -> label, [[link]] -> link, file/category links removed
  * [http://x label] -> label, bare URLs removed
  * references, external links, see-also, and bibliography sections are dropped
  * list markers, bold/italic quotes, headings markup and HTML tags removed
Output: JSONL with {"url","title","text"} per article.
"""
import bz2, html, json, re, sys
from multiprocessing import Pool
import xml.etree.ElementTree as ET

STOP_SECTIONS = {"حوالہ جات", "حوالہ‌جات", "بیرونی روابط", "مزید دیکھیے", "مزید دیکھئے", "کتابیات", "نگار خانہ", "نگارخانہ",
                 "حوالے", "ماخذ", "مآخذ", "بیرونی ربط", "متعلقہ مضامین", "References", "External links", "See also", "حواشی", "منابع"}
FILE_PREFIX = re.compile(r"^\s*(?:File|Image|Category|تصویر|فائل|زمرہ|ملف|تصنيف)\s*:", re.I)

RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_REF = re.compile(r"<ref[^>/]*/\s*>|<ref[^>]*>.*?</ref\s*>", re.S | re.I)
RE_DROP_TAGS = re.compile(r"<(gallery|math|timeline|imagemap|source|syntaxhighlight|code|pre|score|hiero|graph|mapframe|maplink|categorytree|inputbox)\b[^>]*>.*?</\1\s*>", re.S | re.I)
RE_HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
RE_EXT_LINK = re.compile(r"\[(?:https?|ftp)://[^\s\]]+\s*([^\]]*)\]")
RE_URL = re.compile(r"(?:https?|ftp)://\S+")
RE_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*=+\s*$")
RE_MAGIC = re.compile(r"__[A-Z]+__")
RE_BOLD = re.compile(r"'{2,5}")
RE_LIST = re.compile(r"^[*#:;]+\s*")


def strip_nested(text, open_s, close_s):
    """Remove balanced open_s ... close_s blocks (handles nesting) by scanning."""
    out, depth, i, n = [], 0, 0, len(text)
    lo, lc = len(open_s), len(close_s)
    while i < n:
        if text.startswith(open_s, i):
            depth += 1; i += lo
        elif depth and text.startswith(close_s, i):
            depth -= 1; i += lc
        elif depth == 0:
            out.append(text[i]); i += 1
        else:
            i += 1
    return "".join(out)


def strip_tables(text):
    # {| ... |} possibly nested
    return strip_nested(text, "{|", "|}")


def replace_links(text):
    # handle nested [[ ]] (e.g. in file captions) from the inside out
    def repl(m):
        inner = m.group(1)
        if FILE_PREFIX.match(inner):
            return ""
        parts = inner.split("|")
        target = parts[0]
        label = parts[-1] if len(parts) > 1 else target
        if ":" in target and not label.strip():
            return ""
        return label
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\[\[([^\[\]]*)\]\]", repl, text)
    return text


def clean_wikitext(wt):
    wt = RE_COMMENT.sub("", wt)
    wt = RE_REF.sub("", wt)
    wt = RE_DROP_TAGS.sub("", wt)
    wt = strip_nested(wt, "{{", "}}")
    wt = strip_tables(wt)
    wt = RE_EXT_LINK.sub(lambda m: m.group(1), wt)
    wt = replace_links(wt)
    wt = RE_URL.sub("", wt)
    wt = RE_MAGIC.sub("", wt)
    wt = html.unescape(wt)
    wt = RE_HTML_TAG.sub("", wt)
    wt = RE_BOLD.sub("", wt)
    lines, skip_level = [], None
    for raw in wt.split("\n"):
        line = raw.strip()
        m = RE_HEADING.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if title in STOP_SECTIONS:
                skip_level = level
                continue
            if skip_level is None and title:
                lines.append(title)
            continue
        if skip_level is not None:
            continue
        line = RE_LIST.sub("", line)
        if line.startswith("|") or line.startswith("!"):   # leftover table rows
            continue
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def process(batch):
    out = []
    for title, wt in batch:
        text = clean_wikitext(wt)
        if len(text) >= 200:
            out.append(json.dumps({"url": "https://ur.wikipedia.org/wiki/" + title.replace(" ", "_"), "title": title, "text": text}, ensure_ascii=False))
    return out


def iter_pages(path):
    with bz2.open(path, "rb") as f:
        ns_tag = None
        for event, el in ET.iterparse(f, events=("end",)):
            if ns_tag is None and el.tag.endswith("}page"):
                ns_tag = el.tag[: el.tag.index("}") + 1]
            if el.tag.endswith("}page"):
                ns = el.findtext(ns_tag + "ns")
                if ns == "0" and el.find(ns_tag + "redirect") is None:
                    title = el.findtext(ns_tag + "title") or ""
                    rev = el.find(ns_tag + "revision")
                    text = rev.findtext(ns_tag + "text") if rev is not None else None
                    if text:
                        yield title, text
                el.clear()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    n_pages = n_kept = 0
    batch, BATCH = [], 200
    with open(dst, "w", encoding="utf-8") as out, Pool(8) as pool:
        pending = []
        for page in iter_pages(src):
            batch.append(page); n_pages += 1
            if len(batch) >= BATCH:
                pending.append(pool.apply_async(process, (batch,))); batch = []
            while len(pending) > 32:
                for line in pending.pop(0).get():
                    out.write(line + "\n"); n_kept += 1
            if n_pages % 20000 == 0:
                print(f"pages={n_pages} kept={n_kept}", flush=True)
        if batch:
            pending.append(pool.apply_async(process, (batch,)))
        for p in pending:
            for line in p.get():
                out.write(line + "\n"); n_kept += 1
    print(f"DONE pages={n_pages} kept={n_kept}")


if __name__ == "__main__":
    main()
