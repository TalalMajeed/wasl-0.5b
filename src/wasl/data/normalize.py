# Assignment 01 Urdu normaliser, reused by the CPT and SFT cleaning steps.
"""
normalize.py - Urdu Unicode normalisation (own implementation, no NLP library).

    from normalize import normalize
    clean = normalize(text)

Decisions (see DATA_CARD.md / report for the reasoning):

  1. NFC canonical composition first (Python's unicodedata, standard library),
     so that e.g. U+06C1 + U+0654 becomes the single code point U+06C2.
  2. Arabic Presentation Forms (U+FB50-FDFF, U+FE70-FEFF) are decomposed with
     NFKC *only for those ranges*, so "ﭘﺎﻛﺴﺘﺎﻥ" becomes ordinary letters.
  3. Letter unification (Arabic/Persian code points typed for Urdu letters):
        U+064A (Arabic yeh), U+0649 (alef maksura), and yeh-less variants
            -> U+06CC (Urdu yeh)
        U+0643 (Arabic kaf), U+06AA (swash kaf) -> U+06A9 (Urdu kaf)
        U+0647 (Arabic heh), U+06D5 (ae) -> U+06C1 (gol heh)
        U+06C0 -> U+06C2; U+0629 -> U+06C3; U+0671 (alef wasla) -> U+0627
        U+06CC and U+06D2 are kept; U+06C1 and U+06BE are kept distinct.
  4. Tatweel U+0640 removed.
  5. Invisible characters removed: ZWJ, ZWNJ, LRM/RLM, bidi embeddings and
     isolates, BOM, soft hyphen, word joiner.  ZWNJ is removed on purpose:
     in Urdu (unlike Persian) it is not orthographically required, and the
     same word appears with and without it in web text, so keeping it would
     double the vocabulary for those words.
  6. Digits: Arabic-Indic (U+0660-0669) and Extended Arabic-Indic / Urdu
     (U+06F0-06F9) digits are mapped to ASCII 0-9.  ASCII digits are by far
     the most frequent form in Urdu web text, and this keeps numbers identical
     in Urdu and English segments.  Arabic decimal/thousands separators and
     the Arabic percent sign are mapped to . , % as well.
  7. Whitespace: NBSP and all Unicode spaces -> ' ', tabs -> ' ', other
     control characters removed, runs of spaces collapsed, spaces trimmed at
     line ends, runs of blank lines collapsed to a single newline.
  Diacritics (harakat) are KEPT: they carry meaning in poetry and religious
  text and are part of the test inputs the tokenizer must handle.
"""
import re
import unicodedata

# --- 3. letter unification -------------------------------------------------
_CHAR_MAP = {
    "ي": "ی",  # U+064A Arabic yeh -> U+06CC Urdu yeh
    "ى": "ی",  # U+0649 alef maksura -> U+06CC Urdu yeh
    "ۍ": "ی",  # U+06CD yeh with tail -> U+06CC Urdu yeh
    "ك": "ک",  # U+0643 Arabic kaf -> U+06A9 Urdu kaf
    "ڪ": "ک",  # U+06AA swash kaf -> U+06A9 Urdu kaf
    "ه": "ہ",  # U+0647 Arabic heh -> U+06C1 gol heh
    "ە": "ہ",  # U+06D5 ae -> U+06C1 gol heh
    "ۀ": "ۂ",  # U+06C0 heh with yeh above -> U+06C2
    "ة": "ۃ",  # U+0629 teh marbuta -> U+06C3
    "ٱ": "ا",  # U+0671 alef wasla -> U+0627
    "ـ": "",        # U+0640 tatweel (4)
    # 6. digits
    **{chr(0x0660 + i): str(i) for i in range(10)},
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    "٫": ".",       # U+066B Arabic decimal separator
    "٬": ",",       # U+066C Arabic thousands separator
    "٪": "%",       # U+066A Arabic percent sign
    # 5. invisible characters
    "​": "", "‌": "", "‍": "", "‎": "", "‏": "",
    "‪": "", "‫": "", "‬": "", "‭": "", "‮": "",
    "⁦": "", "⁧": "", "⁨": "", "⁩": "",
    "﻿": "", "­": "", "⁠": "", "؜": "",
    # 7. whitespace
    " ": " ", " ": " ", " ": " ", "　": " ", "\t": " ",
    **{chr(c): " " for c in range(0x2000, 0x200B)},
    "\r": "",
}
_TRANS = str.maketrans(_CHAR_MAP)

_PRES_FORMS = re.compile(r"[ﭐ-﷿ﹰ-﻿]+")
_CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]")
_SPACES = re.compile(r" {2,}")
_LINE_EDGE = re.compile(r"^ +| +$", re.M)
_BLANK_LINES = re.compile(r"\n{2,}")


def normalize(text: str) -> str:
    """Return the normalised form of `text` (see module docstring)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)                        # 1
    text = _PRES_FORMS.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)  # 2
    text = text.translate(_TRANS)                                     # 3-7 (single pass)
    text = _CONTROL.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _LINE_EDGE.sub("", text)
    text = _BLANK_LINES.sub("\n", text)
    return text.strip()


if __name__ == "__main__":
    tests = {
        "arabic yeh/kaf": ("كتاب يہ", "کتاب یہ"),
        "arabic heh":     ("ہے هے", "ہے ہے"),
        "do-chashmi kept": ("بھی", "بھی"),
        "tatweel":        ("پاکـــستان", "پاکستان"),
        "zwnj/bidi":      ("می‌خواہم‏", "میخواہم"),
        "digits":         ("۲۰۲۴ء میں ٣٪", "2024ء میں 3%"),
        "whitespace":     ("ایک  دو   تین \n\n\n چار", "ایک دو تین\nچار"),
        "presentation":   ("ﭘﺎﻛﺴﺘﺎﻥ", "پاکستان"),
        "teh marbuta":    ("حکومة", "حکومۃ"),
    }
    ok = True
    for name, (src, exp) in tests.items():
        got = normalize(src)
        flag = "OK " if got == exp else "BAD"
        ok &= got == exp
        print(f"{flag} {name:18s} {src!r} -> {got!r}")
    print("ALL OK" if ok else "FAILURES")
