#!/usr/bin/env python3
"""
bpe.py - byte-level Byte-Pair Encoding tokenizer written from scratch.

    from wasl.tokenizer.bpe import BPETokenizer
    tok = BPETokenizer()
    tok.train(text, vocab_size=50000, method="fast")      # or method="reference"
    ids = tok.encode("book")
    tok.decode(ids) == "book"
    tok.save("tokenizer.json");  tok = BPETokenizer.load("tokenizer.json")

Specification implemented
  * base vocabulary: the 256 byte values, ids 0..255
  * special token <|endoftext|> = id 256; never split, never merged
  * merges get ids 257, 258, ... in the order they are learned
  * pre-tokenisation with a Unicode-aware regex (module `regex`) so merges
    never cross a word boundary; a leading space belongs to the word after it
  * tie-break: equal counts -> merge the greater pair, pairs compared as
    tuples of bytes (deterministic training)
  * lossless: decode(encode(s)) == s for every Python string

Two trainers
  * reference : recount every pair over the whole word list after every merge
                (O(corpus) per merge; only for small texts / sanity checks)
  * fast      : (1) every distinct word counted once, pairs weighted by its
                frequency; (2) incremental counts - after a merge only the
                words that contained the pair are revisited, found through a
                pair -> {word ids} index; a lazy max-heap gives the best pair;
                (3) encoding caches the ids of every word already encoded.
Only the standard library and `regex` are used.
"""
import heapq
import json
import time
from collections import Counter, defaultdict

import regex

SPECIAL = "<|endoftext|>"
SPECIAL_ID = 256

# Pre-tokenisation pattern (explained in the report):
#   ' ?[\p{L}\p{M}‌‍]+'   a word = letters + combining marks (Urdu
#                                    diacritics) + ZWNJ/ZWJ, with optional
#                                    leading space, so diacritics and ZWNJ
#                                    never split a word
#   ' ?\p{N}+'                       runs of digits (ASCII or Urdu)
#   ' ?[^\s\p{L}\p{N}\p{M}‌‍]+'  runs of punctuation / symbols
#   '\s+(?!\S)|\s+'                  whitespace, keeping the last space for the
#                                    following word (as in GPT-2)
PRETOK_PATTERN = r" ?[\p{L}\p{M}‌‍]+| ?\p{N}+| ?[^\s\p{L}\p{N}\p{M}‌‍]+|\s+(?!\S)|\s+"


def _inv(b: bytes):
    """Key that reverses byte-string order, so a min-heap pops the GREATER pair."""
    return tuple(255 - x for x in b) + (256,)


class BPETokenizer:
    def __init__(self, pattern: str = PRETOK_PATTERN):
        self.pattern = pattern
        self._re = regex.compile(pattern)
        self.merges = []                                    # [(a, b), ...] in learned order
        self.vocab = {i: bytes([i]) for i in range(256)}    # id -> bytes
        self.vocab[SPECIAL_ID] = SPECIAL.encode("utf-8")
        self.ranks = {}                                     # (a, b) -> merged id (== rank order)
        self._cache = {}                                    # word str -> ids

    # ------------------------------------------------------------------ utils
    @property
    def vocab_size(self):
        return len(self.vocab)

    def pretokenize(self, text: str):
        """Split text into pre-tokens. The special token is returned as itself."""
        out = []
        for i, chunk in enumerate(text.split(SPECIAL)):
            if i:
                out.append(SPECIAL)
            out.extend(m.group() for m in self._re.finditer(chunk))
        return out

    def word_counts(self, text: str) -> Counter:
        """Frequency of every distinct pre-token (special token excluded)."""
        c = Counter()
        for chunk in text.split(SPECIAL):
            c.update(m.group() for m in self._re.finditer(chunk))
        return c

    # --------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int = 50000, method: str = "fast", verbose: bool = False):
        if method == "reference":
            words = [w for w in self.pretokenize(text) if w != SPECIAL]
            return self._train_reference(words, vocab_size, verbose)
        return self.train_from_counts(self.word_counts(text), vocab_size, verbose)

    def _new_token(self, a, b):
        new_id = 257 + len(self.merges)
        self.merges.append((a, b))
        self.ranks[(a, b)] = new_id
        self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        return new_id

    @staticmethod
    def _merge_word(w, a, b, new_id):
        out, j, n = [], 0, len(w)
        while j < n:
            if j < n - 1 and w[j] == a and w[j + 1] == b:
                out.append(new_id); j += 2
            else:
                out.append(w[j]); j += 1
        return out

    def _train_reference(self, words, vocab_size, verbose=False):
        """Slow trainer: recount all pairs after every merge."""
        words = [list(w.encode("utf-8", "surrogatepass")) for w in words]
        n_merges = vocab_size - 257
        t0 = time.time()
        while len(self.merges) < n_merges:
            counts = Counter()
            for w in words:
                counts.update(zip(w, w[1:]))
            if not counts:
                break
            # max count; ties -> greater pair as tuple of bytes
            (a, b), c = max(counts.items(), key=lambda kv: (kv[1], self.vocab[kv[0][0]], self.vocab[kv[0][1]]))
            new_id = self._new_token(a, b)
            words = [self._merge_word(w, a, b, new_id) if len(w) > 1 else w for w in words]
            if verbose and len(self.merges) % 100 == 0:
                print(f"[reference] merge {len(self.merges)} {self.vocab[new_id]!r} count={c} {time.time()-t0:.0f}s", flush=True)
        self._cache.clear()
        return self

    def train_from_counts(self, word_counts, vocab_size: int = 50000, verbose: bool = False):
        """Fast trainer on a {word: frequency} mapping."""
        n_merges = vocab_size - 257
        t0 = time.time()
        words, freqs = [], []
        for w, f in word_counts.items():
            b = w.encode("utf-8", "surrogatepass") if isinstance(w, str) else w
            if len(b) > 1:                      # one-byte words never take part in a merge
                words.append(list(b)); freqs.append(f)
        inv = [_inv(self.vocab[i]) for i in range(257)]

        pair_counts = defaultdict(int)
        pair_words = defaultdict(set)
        for i, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                pair_words[p].add(i)
        heap = [(-c, inv[a], inv[b], a, b) for (a, b), c in pair_counts.items()]
        heapq.heapify(heap)
        if verbose:
            print(f"[fast] {len(words)} distinct words, {len(pair_counts)} pairs, setup {time.time()-t0:.1f}s", flush=True)

        while len(self.merges) < n_merges and heap:
            negc, _, _, a, b = heapq.heappop(heap)
            cur = pair_counts.get((a, b), 0)
            if cur != -negc:                    # stale entry: re-insert with the true count
                if cur > 0:
                    heapq.heappush(heap, (-cur, inv[a], inv[b], a, b))
                continue
            if cur <= 0:
                break
            new_id = self._new_token(a, b)
            inv.append(_inv(self.vocab[new_id]))
            affected = pair_words.pop((a, b))
            del pair_counts[(a, b)]
            increased = set()
            for i in affected:
                w = words[i]; f = freqs[i]
                nw = self._merge_word(w, a, b, new_id)
                old_pairs = list(zip(w, w[1:]))
                new_pairs = list(zip(nw, nw[1:]))
                for p in old_pairs:
                    if p != (a, b):
                        pair_counts[p] -= f
                for p in new_pairs:
                    pair_counts[p] += f
                    if p[0] == new_id or p[1] == new_id:
                        increased.add(p)
                so, sn = set(old_pairs), set(new_pairs)
                for p in so - sn:
                    if p != (a, b):
                        pair_words[p].discard(i)
                for p in sn - so:
                    pair_words[p].add(i)
                words[i] = nw
            for p in increased:
                c = pair_counts[p]
                if c > 0:
                    heapq.heappush(heap, (-c, inv[p[0]], inv[p[1]], p[0], p[1]))
            if verbose and (len(self.merges) % 500 == 0 or len(self.merges) <= 10):
                print(f"[fast] merge {len(self.merges)}/{n_merges} {self.vocab[new_id]!r} count={cur} "
                      f"words_touched={len(affected)} {time.time()-t0:.0f}s", flush=True)
        self._cache.clear()
        return self

    # ------------------------------------------------------------ encode/decode
    def _encode_bytes(self, b: bytes):
        ids = list(b)
        ranks = self.ranks
        while len(ids) > 1:
            best, best_rank = None, None
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = (ids[i], ids[i + 1]), r
            if best is None:
                break
            ids = self._merge_word(ids, best[0], best[1], best_rank)
        return ids

    def encode_word(self, word: str):
        ids = self._cache.get(word)
        if ids is None:
            ids = self._encode_bytes(word.encode("utf-8", "surrogatepass"))
            self._cache[word] = ids
        return ids

    def encode(self, text: str):
        ids = []
        for i, chunk in enumerate(text.split(SPECIAL)):
            if i:
                ids.append(SPECIAL_ID)
            for m in self._re.finditer(chunk):
                ids.extend(self.encode_word(m.group()))
        return ids

    def decode(self, ids) -> str:
        b = b"".join(self.vocab[i] for i in ids)
        try:
            return b.decode("utf-8", "surrogatepass")
        except UnicodeDecodeError:
            return b.decode("utf-8", "replace")

    def token_str(self, i: int) -> str:
        """Human-readable form of a token (invalid UTF-8 shown with escapes)."""
        return self.vocab[i].decode("utf-8", "backslashreplace")

    # ------------------------------------------------------------------ io
    def save(self, path: str):
        data = {
            "type": "byte-level BPE (CS417 assignment 1)",
            "pattern": self.pattern,
            "special_tokens": {SPECIAL: SPECIAL_ID},
            "num_merges": len(self.merges),
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
            "merges_text": [self.token_str(257 + i) for i in range(len(self.merges))],
            "vocab": {str(i): self.vocab[i].hex() for i in range(self.vocab_size)},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(data["pattern"])
        for a, b in data["merges"]:
            tok._new_token(a, b)
        # consistency check with the stored vocabulary
        for i, h in data["vocab"].items():
            assert tok.vocab[int(i)] == bytes.fromhex(h), f"vocab mismatch at id {i}"
        return tok


if __name__ == "__main__":
    # ---- sanity checks ----
    tok = BPETokenizer()
    for s in ["", "کتاب", "اُردُو زبان", "Hello, world! 123", "emoji 😀🙏 ok", "line\nbreak \n\n  x", "a<|endoftext|>b",
              "می‌خواہم", "\ud800 lone surrogate", "  "]:
        assert tok.decode(tok.encode(s)) == s, repr(s)
    assert tok.encode("کتاب") == list("کتاب".encode()) and len(tok.encode("کتاب")) == 8
    assert tok.encode("a<|endoftext|>b") == [97, 256, 98]
    # classic toy corpus
    toy = "aaabdaaabac " * 3
    ref = BPETokenizer().train(toy, 257 + 6, method="reference")
    fast = BPETokenizer().train(toy, 257 + 6, method="fast")
    assert ref.merges == fast.merges, (ref.merges, fast.merges)
    print("merges on toy corpus:", [ref.token_str(257 + i) for i in range(len(ref.merges))])
    assert ref.decode(ref.encode(toy)) == toy
    print("pretokens:", BPETokenizer().pretokenize("اُردُو کی کتاب، 2024ء میں Urdu text!"))
    print("ALL SANITY CHECKS PASSED")
