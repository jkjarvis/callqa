"""Word Error Rate with an explicit alignment.

WER = (S + D + I) / N, where N is the number of words in the reference.
It measures *transcript* accuracy, not audio quality, and can exceed 100%
because insertions are unbounded.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

_PUNCT_RE = re.compile(r"[^\w\s'ऀ-ॿ]|_", re.UNICODE)
_TAG_RE = re.compile(r"\[[^\]]{1,40}\]")


_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u0964": " ", "\u0965": " ",
                               "\u200c": None, "\u200d": None})


def normalize(text: str, lowercase: bool = True, strip_punct: bool = True,
              drop_tags: bool = True) -> list[str]:
    text = unicodedata.normalize("NFC", text).translate(_APOSTROPHES)
    if drop_tags:
        text = _TAG_RE.sub(" ", text)
    if lowercase:
        text = text.lower()
    if strip_punct:
        # Keep word-internal apostrophes (don't), drop the rest.
        text = _PUNCT_RE.sub(" ", text)
        text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return text.split()


@dataclass
class WerResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int
    ops: list = field(default_factory=list)  # (op, ref_word, hyp_word)

    def to_dict(self, include_ops: bool = False) -> dict:
        d = asdict(self)
        if not include_ops:
            d.pop("ops")
        return d


def align(ref: list[str], hyp: list[str]) -> WerResult:
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j - 1] + cost, prev[j] + 1, row[j - 1] + 1)
    i, j = n, m
    s = d = ins = h = 0
    ops = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                h += 1
                ops.append(("=", ref[i - 1], hyp[j - 1]))
            else:
                s += 1
                ops.append(("S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ins += 1
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    errors = s + d + ins
    if n:
        rate = errors / n
    else:
        rate = 0.0 if m == 0 else float("inf")
    return WerResult(round(rate, 6), s, d, ins, h, n, m, ops)


def wer(reference: str, hypothesis: str, **norm) -> WerResult:
    return align(normalize(reference, **norm), normalize(hypothesis, **norm))


def corpus_wer(pairs: list[tuple[str, str]], **norm) -> WerResult:
    """Corpus WER = total errors / total reference words (not a mean of per-file WERs)."""
    tot = WerResult(0.0, 0, 0, 0, 0, 0, 0)
    for ref, hyp in pairs:
        r = wer(ref, hyp, **norm)
        tot.substitutions += r.substitutions
        tot.deletions += r.deletions
        tot.insertions += r.insertions
        tot.hits += r.hits
        tot.ref_words += r.ref_words
        tot.hyp_words += r.hyp_words
    errs = tot.substitutions + tot.deletions + tot.insertions
    tot.wer = round(errs / tot.ref_words, 6) if tot.ref_words else 0.0
    return tot
