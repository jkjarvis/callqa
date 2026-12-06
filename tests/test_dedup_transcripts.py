import json

import numpy as np
import pytest

from callqa.dedup import find_repeats, fingerprint, repeated_seconds
from callqa.transcripts import load_transcript, qa, scan_pii

from .conftest import lowpassed_noise, speechlike


# --------------------------------------------------------------------- dedup
def _call(rng, seconds=40, sr=8000):
    # A "call": speech-like signal with random pitch content + background noise.
    s = speechlike(sr, seconds, rng)
    return (s + 0.02 * rng.standard_normal(len(s))).astype(np.float32)


def test_shared_prompt_found_with_correct_offset():
    rng = np.random.default_rng(7)
    sr = 8000
    prompt = lowpassed_noise(sr, 6, 3400, rng) * np.sin(np.linspace(0, 40 * np.pi, 6 * sr)) ** 2
    a = _call(rng)
    b = _call(rng)
    a[5 * sr:11 * sr] = prompt
    b[20 * sr:26 * sr] = prompt + 0.01 * rng.standard_normal(len(prompt))  # re-recorded copy
    c = _call(rng)
    prints = {"a": fingerprint(a, sr), "b": fingerprint(b, sr), "c": fingerprint(c, sr)}
    exact, matches = find_repeats(prints, min_duration_s=2.0)
    assert exact == []
    ab = [m for m in matches if {m.file_a, m.file_b} == {"a", "b"}]
    assert len(ab) == 1
    m = ab[0]
    assert m.start_a == pytest.approx(5.0, abs=0.4)
    assert m.start_b == pytest.approx(20.0, abs=0.4)
    assert m.duration_s == pytest.approx(6.0, abs=0.8)
    assert not [m for m in matches if "c" in (m.file_a, m.file_b)]
    rep = repeated_seconds(matches)
    assert rep["a"] == pytest.approx(6.0, abs=0.8)


def test_exact_duplicate_files():
    rng = np.random.default_rng(3)
    a = _call(rng, 10)
    prints = {"x": fingerprint(a, 8000), "y": fingerprint(a.copy(), 8000), "z": fingerprint(_call(rng, 10), 8000)}
    exact, _ = find_repeats(prints)
    assert exact == [["x", "y"]]


def test_unrelated_calls_do_not_match():
    rng = np.random.default_rng(11)
    prints = {str(i): fingerprint(_call(rng, 30), 8000) for i in range(6)}
    _, matches = find_repeats(prints)
    assert matches == []


# ---------------------------------------------------------------- PII scan
@pytest.mark.parametrize("text,kind", [
    ("call me at 9876543210 please", "in_mobile_like"),
    ("my number is +91 98765 43210", "in_mobile_like"),
    ("email me at raj.k@example.com", "email"),
    ("card 4111 1111 1111 1111 ok", "card_number_like"),
    ("it is nine eight seven six five four three", "spelled_digits_6plus"),
    ("PAN is ABCDE1234F", "pan_like"),
    ("aadhaar 2345 6789 0123", "aadhaar_like"),
    ("नंबर ९८७६५४३२१० है", "in_mobile_like"),
])
def test_pii_patterns(text, kind):
    kinds = {h["type"] for h in scan_pii(text)}
    assert kind in kinds


@pytest.mark.parametrize("text", [
    "my number is [PHONE_NUMBER] and email [EMAIL]",
    "the plan costs 4999 rupees for 12 months",
    "call at 10 30 tomorrow",
])
def test_pii_no_false_positive(text):
    assert scan_pii(text) == []


# -------------------------------------------------------------- transcripts
def test_json_transcript_qa(tmp_path):
    p = tmp_path / "c1.json"
    p.write_text(json.dumps({
        "duration_sec": 20,
        "segments": [
            {"start": 0, "end": 4, "speaker": "Agent", "text": "Hello, thank you for calling [ORG_NAME]."},
            {"start": 3.5, "end": 8, "speaker": "Customer", "text": "मेरा card block हो गया है [unclear]"},
            {"start": 8, "end": 12, "speaker": "Customer", "text": "number is 9876543210"},
        ],
        "redacted_audio_segments": [{"start": 1, "end": 2}],
    }), encoding="utf-8")
    t = load_transcript(p)
    q = qa(t)
    assert q.segments == 3
    assert q.overlap_seconds == pytest.approx(0.5)
    assert q.speech_seconds == pytest.approx(12.0)
    assert q.redaction_tags == {"ORG_NAME": 1}
    assert q.unclear_count == 1
    assert q.code_switched_segment_pct == pytest.approx(100 / 3, abs=0.1)
    assert [h["type"] for h in q.pii_hits] == ["in_mobile_like"]
    assert q.redacted_audio_seconds == pytest.approx(1.0)


def test_timed_text_transcript(tmp_path):
    p = tmp_path / "c2.txt"
    p.write_text("[    0.0] Agent: Hello.\n[    2.5] Customer: Hi there.\n", encoding="utf-8")
    t = load_transcript(p)
    assert [s.speaker for s in t.segments] == ["Agent", "Customer"]
    assert t.segments[0].end == 2.5
    assert not t.has_end_times


def test_identical_redaction_beeps_are_not_duplicates():
    """Regression: 1 kHz redaction beeps are identical across calls but are not duplicated content."""
    rng = np.random.default_rng(21)
    sr = 8000
    t = np.arange(int(4 * sr)) / sr
    beep = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    calls = {}
    for i in range(3):
        x = _call(rng, 30)
        x[int((5 + i) * sr):int((5 + i) * sr) + len(beep)] = beep
        calls[f"c{i}"] = fingerprint(x, sr)
    _, matches = find_repeats(calls)
    assert matches == []


def test_timestamp_issue_breakdown(tmp_path):
    p = tmp_path / "c3.json"
    p.write_text(json.dumps({"duration_sec": 10, "segments": [
        {"start": 0, "end": 2, "speaker": "A", "text": "one"},
        {"start": 3, "end": 2.5, "speaker": "B", "text": "two"},     # end before start
        {"start": 2.8, "end": 2.8, "speaker": "A", "text": "three"}, # out of order + zero length
        {"start": 4, "end": 12, "speaker": "B", "text": "four"},     # beyond duration
    ]}))
    q = qa(load_transcript(p))
    assert q.timestamp_issues == {"out_of_order": 1, "end_before_start": 1, "beyond_duration": 1, "zero_length": 1}
    assert q.timestamp_errors == 3
