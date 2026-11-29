#!/usr/bin/env python3
"""
collect_news.py - polite sitemap-driven collector for Urdu news sites.

Usage:
    python -m wasl.corpus.collect_news --site voa --target-mb 45 --workers 8
    python -m wasl.corpus.collect_news --site ary --target-mb 25
    python -m wasl.corpus.collect_news --site express --target-mb 25

Every request is logged to  evidence/scrape_log_<site>.tsv
(timestamp, url, status, bytes_of_text)  - this is the evidence of collection.
Articles are written to  data/raw/scraped_<site>.jsonl  (one JSON object per line:
url, title, text, fetched_at).

Rules followed:
  * robots.txt of each site was read by hand before collection (see DATA_CARD.md);
    only article pages listed in the sites' public sitemaps are fetched.
  * A custom User-Agent identifies the crawler; requests are rate-limited.
  * No login / paywall / comments / profile pages are touched.
"""
import argparse, gzip, io, json, os, re, sys, time, threading, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

from wasl.paths import ROOT  # noqa: E402
ROOT = str(ROOT)
UA = {"User-Agent": "Mozilla/5.0 (compatible; NUST-CS417-corpus-bot/0.1; student project; contact via course)"}

SITES = {
    "voa": {  # Voice of America Urdu - US government work, public domain
        "index": "https://www.urduvoa.com/sitemap.xml",
        "sub_re": r"sitemap_\d+_\d+\.xml\.gz$",
        "article_re": r"^https://www\.urduvoa\.com/a/.+/\d+\.html$",
        "body": lambda soup: soup.select("div.wsw"),
    },
    "ary": {  # ARY News Urdu - WordPress; robots.txt: User-agent:* Allow:/
        "index": "https://urdu.arynews.tv/sitemap.xml",
        "sub_re": r"post-sitemap\d*\.xml$",
        "article_re": r"^https://urdu\.arynews\.tv/.+/$",
        "body": lambda soup: soup.select("div.tdb-block-inner"),
    },
    "express": {  # Express News Urdu - robots.txt: User-agent:* Disallow: (empty)
        "index": "https://www.express.pk/sitemap.xml",
        "sub_re": r"/sitemap/posts-\d+\.xml$",
        "article_re": r"^https://www\.express\.pk/story/\d+/",
        "body": lambda soup: soup.select("div.story-text"),
    },
}

URDU_RE = re.compile(r"[؀-ۿ]")


def fetch(url, timeout=30):
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r


def read_sitemap(url):
    r = fetch(url)
    data = r.content
    if url.endswith(".gz") or data[:2] == b"\x1f\x8b":
        data = gzip.GzipFile(fileobj=io.BytesIO(data)).read()
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", data.decode("utf-8", "replace"))


def extract(html, cfg):
    soup = BeautifulSoup(html, "lxml")
    for bad in soup(["script", "style", "noscript", "iframe", "figure", "aside", "nav", "footer", "header"]):
        bad.decompose()
    title = soup.find("h1")
    title = title.get_text(" ", strip=True) if title else ""
    best, best_n = "", 0
    for block in cfg["body"](soup):
        paras = [p.get_text(" ", strip=True) for p in block.find_all(["p", "h2", "h3", "li"])]
        paras = [p for p in paras if p]
        txt = "\n".join(paras)
        n = len(URDU_RE.findall(txt))
        if n > best_n:
            best, best_n = txt, n
    return title, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=SITES)
    ap.add_argument("--target-mb", type=float, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--delay", type=float, default=0.25, help="seconds between requests per worker")
    ap.add_argument("--max-sitemaps", type=int, default=400)
    args = ap.parse_args()
    cfg = SITES[args.site]

    out_path = os.path.join(ROOT, "data", "raw", f"scraped_{args.site}.jsonl")
    log_path = os.path.join(ROOT, "evidence", f"scrape_log_{args.site}.tsv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    done = set()
    collected = 0
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line); done.add(d["url"]); collected += len(d["text"].encode("utf-8"))
                except Exception:
                    pass
    if os.path.exists(log_path):                     # on resume skip every URL already requested
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[1].startswith("http"):
                    done.add(parts[1])
    print(f"[{args.site}] resuming with {len(done)} urls already requested, {collected/1e6:.1f} MB", flush=True)

    subs = [u for u in read_sitemap(cfg["index"]) if re.search(cfg["sub_re"], u)]
    subs.sort(reverse=True)                  # newest sitemap parts first
    subs = subs[: args.max_sitemaps]
    print(f"[{args.site}] {len(subs)} sitemap parts", flush=True)

    target = args.target_mb * 1e6
    lock = threading.Lock()
    out = open(out_path, "a", encoding="utf-8")
    log = open(log_path, "a", encoding="utf-8")
    if os.path.getsize(log_path) == 0:
        log.write("fetched_at\turl\tstatus\ttext_bytes\n")
    n_ok = n_err = 0
    stop = False

    def work(url):
        time.sleep(args.delay + random.random() * 0.2)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            r = fetch(url)
            title, text = extract(r.text, cfg)
            nb = len(text.encode("utf-8"))
            return url, ts, r.status_code, title, text, nb
        except Exception as e:
            return url, ts, f"ERR:{type(e).__name__}", "", "", 0

    for sm in subs:
        if stop:
            break
        try:
            urls = [u for u in read_sitemap(sm) if re.match(cfg["article_re"], u) and u not in done]
        except Exception as e:
            print(f"[{args.site}] sitemap fail {sm}: {e}", flush=True); continue
        print(f"[{args.site}] sitemap {sm}: {len(urls)} new urls", flush=True)
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(work, u) for u in urls]
            for fut in as_completed(futs):
                url, ts, status, title, text, nb = fut.result()
                with lock:
                    log.write(f"{ts}\t{url}\t{status}\t{nb}\n")
                    if nb > 200:
                        out.write(json.dumps({"url": url, "title": title, "text": text, "fetched_at": ts}, ensure_ascii=False) + "\n")
                        collected += nb; n_ok += 1
                    else:
                        n_err += 1
                    if (n_ok + n_err) % 200 == 0:
                        print(f"[{args.site}] ok={n_ok} err/empty={n_err} {collected/1e6:.1f} MB", flush=True)
                        out.flush(); log.flush()
                    if collected >= target:
                        stop = True
                if stop:
                    for f2 in futs: f2.cancel()
                    break
    out.close(); log.close()
    print(f"[{args.site}] DONE ok={n_ok} err/empty={n_err} total={collected/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
