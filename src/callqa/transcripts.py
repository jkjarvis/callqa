"""Transcript loading and QA: timestamps, speakers, overlaps, [unclear] rate,
redaction tags, PII leak scan, script mix (code-switching).

Supported inputs
----------------
1. JSON (preferred):
   {"segments": [{"start": 0.0, "end": 2.3, "speaker": "Agent", "text": "..."}],
    "redacted_audio_segments": [{"start": 8.7, "end": 10.5}],   # optional
    "duration_sec": 302.5, "language": "English"}               # optional
   A bare list of segment objects is also accepted.
2. Text with start times, one segment per line:  "[  12.3] Speaker: text"
3. Plain text (no timing; only text-level checks apply).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

LINE_RE = re.compile(r"^\s*\[\s*(\d+(?:\.\d+)?)\s*\]\s*([^:]{1,40}):\s*(.*)$")
TAG_RE = re.compile(r"\[([A-Z][A-Z_]{1,30})\]")
UNCLEAR_RE = re.compile(r"\[(?:unclear|inaudible|unintelligible|crosstalk)\]", re.I)
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
LATIN_RE = re.compile(r"[A-Za-z]")
WORD_RE = re.compile("[\\w\u0900-\u0963\u0966-\u097F'\u2019]+")  # Devanagari letters; excludes danda (U+0964/5)

# --- PII patterns (things that should have been redacted) --------------------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
DIGIT_RUN_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){6,}\d(?!\d)")
IN_MOBILE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)
NUMBER_WORDS = (
    "zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple|"
    "शून्य|एक|दो|तीन|चार|पांच|पाँच|छह|छः|सात|आठ|नौ"
)
# \b does not work after Devanagari vowel signs (दो, नौ), so use explicit lookarounds.
_NB = r"(?<![\w\u0900-\u097F])"
_NA = r"(?![\w\u0900-\u097F])"
SPELLED_DIGITS_RE = re.compile(rf"(?:{_NB}(?:{NUMBER_WORDS}){_NA}[\s,.।-]*){{6,}}", re.I)
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


@dataclass
class Segment:
    start: float | None
    end: float | None
    speaker: str
    text: str
    end_explicit: bool = False  # end came from the file, not inferred from the next start


@dataclass
class Transcript:
    path: str
    segments: list[Segment]
    redacted_ranges: list[tuple[float, float]] = field(default_factory=list)
    duration: float | None = None
    language: str | None = None
    has_end_times: bool = False


def load_transcript(path: str | Path) -> Transcript:
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    stripped = raw.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            data = json.loads(raw)
            return _from_json(str(path), data)
        except json.JSONDecodeError:
            pass
    segs = []
    timed = False
    for line in raw.splitlines():
        if not line.strip():
            continue
        m = LINE_RE.match(line)
        if m:
            timed = True
            segs.append(Segment(float(m.group(1)), None, m.group(2).strip(), m.group(3).strip()))
        else:
            segs.append(Segment(None, None, "", line.strip()))
    if timed:
        # Approximate each segment's end with the next segment's start.
        for a, b in zip(segs, segs[1:]):
            if a.start is not None and b.start is not None:
                a.end = b.start
    return Transcript(str(path), segs, has_end_times=False)


def _from_json(path: str, data) -> Transcript:
    if isinstance(data, list):
        data = {"segments": data}
    segs = []
    has_end = True
    for s in data.get("segments", []):
        start = s.get("start", s.get("start_time"))
        end = s.get("end", s.get("end_time"))
        if end is None:
            has_end = False
        segs.append(Segment(
            None if start is None else float(start),
            None if end is None else float(end),
            str(s.get("speaker", s.get("speaker_label", "")) or ""),
            str(s.get("text", s.get("transcript", "")) or ""),
            end_explicit=end is not None,
        ))
    red = []
    for r in data.get("redacted_audio_segments", data.get("redactions", [])) or []:
        try:
            red.append((float(r["start"]), float(r["end"])))
        except (KeyError, TypeError, ValueError):
            continue
    dur = data.get("duration_sec", data.get("duration"))
    return Transcript(path, segs, red, None if dur is None else float(dur),
                      data.get("language"), has_end_times=has_end and bool(segs))


def find_transcript(audio_path: Path, transcripts_dir: Path | None) -> Path | None:
    """Locate a transcript for an audio file: same stem, prefer .json over .txt."""
    candidates = []
    dirs = [transcripts_dir] if transcripts_dir else []
    dirs.append(audio_path.parent)
    for d in dirs:
        for ext in (".json", ".txt"):
            candidates.append(d / f"{audio_path.stem}{ext}")
    for c in candidates:
        if c.exists() and c.resolve() != audio_path.resolve():
            return c
    return None


# ------------------------------------------------------------------- PII scan
def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def scan_pii(text: str) -> list[dict]:
    """Return possible PII left in text. Redaction tags like [PHONE_NUMBER] are ignored."""
    clean = TAG_RE.sub(" ", text).translate(DEVANAGARI_DIGITS)
    hits = []

    def add(kind, m):
        hits.append({"type": kind, "match": m.group(0).strip()})

    for m in EMAIL_RE.finditer(clean):
        add("email", m)
    for m in URL_RE.finditer(clean):
        add("url", m)
    for m in PAN_RE.finditer(clean):
        add("pan_like", m)
    seen_spans = []

    def overlaps(span):
        return any(s < span[1] and span[0] < e for s, e in seen_spans)

    # Card numbers first (Luhn-valid 13-19 digits), then specific ID shapes,
    # then any remaining long digit run.
    runs = list(DIGIT_RUN_RE.finditer(clean))
    for m in runs:
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            add("card_number_like", m)
            seen_spans.append(m.span())
    for kind, rx in (("in_mobile_like", IN_MOBILE_RE), ("aadhaar_like", AADHAAR_RE)):
        for m in rx.finditer(clean):
            if not overlaps(m.span()):
                add(kind, m)
                seen_spans.append(m.span())
    for m in runs:
        if not overlaps(m.span()):
            add("digit_run_7plus", m)
    for m in SPELLED_DIGITS_RE.finditer(clean):
        add("spelled_digits_6plus", m)
    return hits


# ------------------------------------------------------------------------- QA
@dataclass
class TranscriptQA:
    segments: int
    words: int
    speakers: dict
    talk_share: dict
    speech_seconds: float | None
    overlap_seconds: float | None
    timestamp_errors: int
    timestamp_issues: dict
    unclear_count: int
    unclear_per_100_words: float
    redaction_tags: dict
    redacted_audio_seconds: float
    pii_hits: list
    devanagari_char_share: float
    code_switched_segment_pct: float
    script: str

    def to_dict(self) -> dict:
        return asdict(self)


def qa(t: Transcript, audio_duration: float | None = None) -> TranscriptQA:
    words = 0
    speakers: dict[str, int] = {}
    talk: dict[str, float] = {}
    unclear = 0
    tags: dict[str, int] = {}
    pii = []
    dev_chars = lat_chars = 0
    mixed_segments = 0
    issues = {"out_of_order": 0, "end_before_start": 0, "beyond_duration": 0, "zero_length": 0}
    duration = audio_duration or t.duration
    timed = [s for s in t.segments if s.start is not None and s.end is not None]
    prev_start = -1.0
    for s in t.segments:
        text = s.text or ""
        words += len(WORD_RE.findall(TAG_RE.sub(" ", UNCLEAR_RE.sub(" ", text))))
        speakers[s.speaker or "?"] = speakers.get(s.speaker or "?", 0) + 1
        unclear += len(UNCLEAR_RE.findall(text))
        for tag in TAG_RE.findall(text):
            tags[tag] = tags.get(tag, 0) + 1
        for h in scan_pii(text):
            h["speaker"] = s.speaker
            h["start"] = s.start
            pii.append(h)
        d = len(DEVANAGARI_RE.findall(text))
        la = len(LATIN_RE.findall(TAG_RE.sub(" ", UNCLEAR_RE.sub(" ", text))))
        dev_chars += d
        lat_chars += la
        if d >= 2 and la >= 2:
            mixed_segments += 1
        if s.start is not None:
            if s.start < prev_start - 1e-6:
                issues["out_of_order"] += 1
            prev_start = s.start
            explicit_end = s.end is not None and (t.has_end_times or s.end_explicit)
            if explicit_end:
                if s.end < s.start:
                    issues["end_before_start"] += 1
                elif s.end == s.start and text.strip():
                    issues["zero_length"] += 1
            last = max(s.start, s.end if explicit_end else s.start)
            if duration and last > duration + 1.0:
                issues["beyond_duration"] += 1
            if explicit_end:
                talk[s.speaker or "?"] = talk.get(s.speaker or "?", 0.0) + max(0.0, s.end - s.start)

    speech_seconds = None
    overlap = None
    if timed and t.has_end_times:
        ivs = sorted((s.start, s.end) for s in timed if s.end > s.start)
        speech_seconds = _union_length(ivs)
        overlap = _cross_speaker_overlap(timed)
    total_talk = sum(talk.values()) or 0.0
    share = {k: round(v / total_talk, 3) for k, v in talk.items()} if total_talk else {}
    total_chars = dev_chars + lat_chars
    dev_share = dev_chars / total_chars if total_chars else 0.0
    script = "devanagari" if dev_share > 0.8 else "latin" if dev_share < 0.2 else "mixed"
    if dev_share and lat_chars and 0.05 < dev_share < 0.95:
        script = "mixed"
    return TranscriptQA(
        segments=len(t.segments),
        words=words,
        speakers=speakers,
        talk_share=share,
        speech_seconds=None if speech_seconds is None else round(speech_seconds, 2),
        overlap_seconds=None if overlap is None else round(overlap, 2),
        timestamp_errors=issues["out_of_order"] + issues["end_before_start"] + issues["beyond_duration"],
        timestamp_issues=issues,
        unclear_count=unclear,
        unclear_per_100_words=round(100 * unclear / words, 2) if words else 0.0,
        redaction_tags=tags,
        redacted_audio_seconds=round(sum(max(0.0, e - s) for s, e in t.redacted_ranges), 2),
        pii_hits=pii,
        devanagari_char_share=round(dev_share, 3),
        code_switched_segment_pct=round(100 * mixed_segments / len(t.segments), 2) if t.segments else 0.0,
        script=script,
    )


def _union_length(ivs) -> float:
    total, cs, ce = 0.0, None, None
    for s, e in sorted(ivs):
        if ce is None or s > ce:
            if ce is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        total += ce - cs
    return total


def _cross_speaker_overlap(segs) -> float:
    """Seconds during which at least two different speakers are talking."""
    by_spk: dict[str, list] = {}
    for s in segs:
        if s.end > s.start:
            by_spk.setdefault(s.speaker, []).append((s.start, s.end))
    events = []
    for ivs in by_spk.values():
        # Merge each speaker's own overlapping segments first.
        cs = ce = None
        for a, b in sorted(ivs):
            if ce is None or a > ce:
                if ce is not None:
                    events += [(cs, 1), (ce, -1)]
                cs, ce = a, b
            else:
                ce = max(ce, b)
        if ce is not None:
            events += [(cs, 1), (ce, -1)]
    events.sort(key=lambda e: (e[0], e[1]))
    total, active, prev = 0.0, 0, None
    for t, d in events:
        if prev is not None and active >= 2:
            total += t - prev
        active += d
        prev = t
    return total


def plain_text(t: Transcript, drop_tags: bool = True) -> str:
    text = " ".join(s.text for s in t.segments)
    if drop_tags:
        text = TAG_RE.sub(" ", UNCLEAR_RE.sub(" ", text))
    return text
