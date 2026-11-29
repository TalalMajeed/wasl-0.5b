# DATA_CARD — Urdu text corpus for CS 417 Assignment 1

**Authors:** Muhammad Talal Majeed (CMS 481401), Saad Khan (CMS 457796). **Built:** 2026-10-05. **Encoding:** UTF-8, one document per block, `<|endoftext|>` after every document.

## 1. Sources

| Source | URL | Licence / terms | Genre | Collected | Raw docs | Raw MB | Clean docs | Clean MB |
|---|---|---|---|---|---:|---:|---:|---:|
| Urdu Wikipedia dump (`urwiki-latest-pages-articles.xml.bz2`) | https://dumps.wikimedia.org/urwiki/latest/ | CC BY-SA 4.0 (text), attribution required | encyclopedia | 2026-10-05 | 302,262 | 530.9 | 288,797 | 507.9 |
| CC-100 Urdu (`ur.txt.xz`, 12 % md5 sample × 0.75 = 9 % of file) | https://data.statmt.org/cc-100/ | Common Crawl Terms of Use; CC-100 release by Conneau et al. 2020 (research use) | web (Common Crawl) | 2026-10-05 | 203,356 | 548.9 | 153,852 | 483.9 |
| VOA Urdu, scraped by us from the site's sitemaps | https://www.urduvoa.com/ | Voice of America content is a US-government work in the public domain (voanews.com/usage); robots.txt allows `/a/` article pages | news | 2026-10-05 | 14,379 | 45.0 | 14,279 | 44.6 |
| ARY News Urdu, scraped by us from WordPress post sitemaps | https://urdu.arynews.tv/ | © ARY News; robots.txt `User-agent: * Allow: /`; used for course work only, not redistributed | news | 2026-10-05 | 10,558 | 25.0 | 10,505 | 24.0 |
| Urdu Wikisource dump (`urwikisource-latest-pages-articles.xml.bz2`) | https://dumps.wikimedia.org/urwikisource/latest/ | Public-domain works; CC BY-SA 4.0 for contributed text | literature / religious texts | 2026-10-05 | 10,896 | 44.1 | 10,884 | 43.8 |
| **Total** | | | | | **541,451** | **1193.9** | **478,317** | **1104.3** |

Self-collected share (VOA + ARY): **68.7 MB clean / 70.0 MB raw** (requirement: ≥ 50 MB). Evidence: `evidence/scrape_log_voa.tsv` (17,019 requests, 14,379 articles with text, 2026-10-05T12:31Z – 2026-10-05T13:15Z UTC); `evidence/scrape_log_ary.tsv` (10,566 requests, 10,558 articles with text, 2026-10-05T12:31Z – 2026-10-05T13:05Z UTC); collector `scripts/collect_news.py` (custom User-Agent `NUST-CS417-corpus-bot`, 8 threads with 0.25–0.45 s delay, only article URLs from public sitemaps, no login/paywall/comment/profile pages, no personal data). Express.pk was also permitted by robots.txt but its article bodies are loaded by JavaScript, so it was dropped.

## 2. Corpus totals

| | documents | MB (UTF-8) | words (whitespace) | unique words |
|---|---:|---:|---:|---:|
| **all** | 478,317 | 1104.3 | 132.28 M | 2,261,559 |
| train.txt | 468,751 | 1081.4 | 129.53 M | |
| val.txt | 4,783 | 11.6 | 1.39 M | |
| test.txt | 4,783 | 11.2 | 1.35 M | |

Split by **document**, not by line, with `random.Random(42)`: 98 % train / 1 % val / 1 % test. Pre-tokens in train.txt: 146.0 M (1,330,868 distinct).

## 3. Cleaning pipeline and what each step removed

| Step | What it does | MB removed |
|---|---|---:|
| 1. Plain-text extraction | own wiki-markup stripper (`scripts/extract_wikipedia.py`: templates, tables, refs, file/category links, reference sections removed); BeautifulSoup article-body extraction for news (`scripts/collect_news.py`); CC-100 is already plain text (`scripts/extract_cc100.py`) | n/a (raw = after extraction) |
| 2. `normalize()` (`normalize.py`) | NFC; presentation forms → letters; ي ى→ی, ك ڪ→ک, ه ە→ہ, ۀ→ۂ, ة→ۃ, ٱ→ا; ہ/ھ kept apart; tatweel removed; ZWJ, ZWNJ, LRM/RLM, bidi controls, BOM, soft hyphen removed; Arabic-Indic and Urdu digits → ASCII 0-9 (٫ ٬ ٪ → . , %); NBSP/Unicode spaces → space; runs of spaces and blank lines collapsed; diacritics kept | 0.4 |
| 3. Language filter | drop a line when < 50 % of its letters are Arabic-script (keeps English words inside Urdu sentences); 1,058 documents became empty | 9.1 |
| 4a. Boilerplate lines | a line of ≤ 300 characters that occurs in ≥ 5 different documents is removed everywhere (menus, 'read more', share buttons, section headings) | 70.9 |
| 4b. Exact duplicate documents | md5 of the cleaned text; 1,476 documents removed | 2.8 |
| 5. Short documents | < 25 words after cleaning; 60,600 documents removed | 6.4 |
| 6. Split | 98/1/1 by document, seed 42 | 0 |

Raw 1193.9 MB → clean 1104.3 MB (92 % kept).

**Decisions worth noting.** ZWNJ is removed although Urdu occasionally uses it on purpose: in our raw data the same word appears both with and without it, and removing it unifies those variants (the tokenizer still accepts ZWNJ losslessly). Digits are unified to ASCII because ASCII digits dominate Urdu web text and this keeps numbers identical in Urdu and English segments; the cost is that Urdu-digit input is unseen at training time (see report Q3). Diacritics are kept because they are meaningful in poetry and religious text.

## 4. Known gaps and biases

- **Genre balance:** encyclopedia 46 %, web 44 %, news 6 %, literature 4 %. Encyclopedic text dominates; literature and poetry are a small share and blogs/social text are absent (deliberately: no personal data).
- **Wikipedia bias:** Urdu Wikipedia contains many bot-generated geographic/astronomy stubs with formulaic sentences and transliterated foreign names, which inflates those patterns and the vocabulary of place names.
- **Register:** news (VOA, ARY) is formal Pakistani standard Urdu; Indian Urdu, Dakhini and colloquial/Roman Urdu are under-represented, so Roman Urdu tokenises poorly.
- **Web noise:** CC-100 is a Common Crawl snapshot; despite the line filter and boilerplate removal some machine-translated, SEO or religious-spam pages remain. Near-duplicates (same article on two sites) are not removed, only exact duplicates.
- **Time:** news is skewed to recent years (VOA archive 2014–2026, ARY 2016–2026); CC-100 is from 2018 crawls.
- **Diacritics and ZWNJ** are rare in the training text, so vowelled or ZWNJ-containing input fragments badly (report Q3).
- **Redistribution:** CC-100 and ARY text are kept inside the course (shared-drive link only); VOA, Wikipedia and Wikisource text may be redistributed under their licences.
