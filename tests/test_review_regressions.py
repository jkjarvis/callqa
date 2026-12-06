"""Regression tests for issues found in an independent code review."""

import json
import subprocess

import numpy as np
import pytest

from callqa.analyze import Options, analyse_file
from callqa.bandwidth import effective_bandwidth
from callqa.cli import main
from callqa.clipping import clipping
from callqa.mos import MosUnavailable, model_path
from callqa.transcripts import load_transcript, qa, scan_pii
from callqa.wer import wer

from .conftest import ffmpeg_resample, lowpassed_noise, speechlike, write_wav


def _ffmpeg(src, dst, *args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *args, str(dst)], check=True)
    return str(dst)


# 1. DNSMOS must not hang (or score) empty / tiny inputs
@pytest.mark.skipif(not model_path().exists(), reason="DNSMOS model not downloaded")
def test_dnsmos_rejects_empty_and_tiny_audio():
    from callqa.mos import DNSMOS

    m = DNSMOS()
    for n in (0, 10, 4000):
        with pytest.raises(MosUnavailable):
            m.score(np.zeros(n, np.float32), 8000)


@pytest.mark.skipif(not model_path().exists(), reason="DNSMOS model not downloaded")
def test_inspect_with_mos_on_empty_file_finishes(tmp_path):
    p = write_wav(tmp_path / "empty.wav", np.zeros(0), 8000)
    r = analyse_file(p, Options(mos=True))
    assert any("empty or too short" in f for f in r["flags"])


# 2. same file name in different folders
def test_scan_keeps_same_named_files_apart(tmp_path):
    root = tmp_path / "rec"
    for d in "xyz":
        (root / d).mkdir(parents=True)
    a = speechlike(8000, 12, np.random.default_rng(1))
    b = speechlike(8000, 12, np.random.default_rng(2))
    write_wav(root / "x" / "call.wav", a, 8000)
    write_wav(root / "z" / "other.wav", a, 8000)
    write_wav(root / "y" / "call.wav", b, 8000)
    out = tmp_path / "out"
    assert main(["scan", str(root), "-r", "-j", "1", "-o", str(out)]) == 0
    data = json.loads((out / "results.json").read_text())
    names = sorted(f["file"] for f in data["files"])
    assert names == ["x/call.wav", "y/call.wav", "z/other.wav"]
    assert data["dedup"]["exact_duplicates"] == [["x/call.wav", "z/other.wav"]]


# 3. clipping on G.711 files
@pytest.mark.parametrize("codec", ["pcm_mulaw", "pcm_alaw"])
def test_clipping_detected_on_g711(tmp_path, codec):
    t = np.arange(8000 * 5) / 8000
    x = np.clip(2.0 * np.sin(2 * np.pi * 300 * t), -1, 1)
    src = write_wav(tmp_path / "pcm.wav", x, 8000)
    dst = _ffmpeg(src, tmp_path / f"{codec}.wav", "-c:a", codec)
    r = analyse_file(dst, Options())
    assert r["channels"][0]["clipping"]["clipping_rate_pct"] > 30
    assert any(f.startswith("clipping") for f in r["flags"])


# 4. transcript-mode cross-check must compare against the VAD, not itself
def test_transcript_mode_cross_check_uses_vad(tmp_path):
    x = speechlike(8000, 20, np.random.default_rng(3))
    x[: 8000 * 10] = 0.0  # first half silent
    x = x + 0.003 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    audio = tmp_path / "a"
    tr = tmp_path / "t"
    audio.mkdir()
    tr.mkdir()
    write_wav(audio / "c.wav", x, 8000)
    # transcript wrongly claims speech in the silent first half too
    (tr / "c.json").write_text(json.dumps({"segments": [{"start": 0, "end": 20, "speaker": "A", "text": "x"}]}))
    r = analyse_file(str(audio / "c.wav"), Options(transcripts_dir=str(tr), vad="transcript"))
    cov = r["channels"][0]["vad_vs_transcript"]["transcript_speech_covered_by_vad"]
    assert cov < 0.8


# 5. dual-channel: transcript masks not applied per channel
def test_dual_channel_skips_transcript_cross_checks(tmp_path):
    a = speechlike(8000, 20, np.random.default_rng(4))
    c = speechlike(8000, 20, np.random.default_rng(5))
    a[8000 * 10:] = 0
    c[: 8000 * 10] = 0
    rng = np.random.default_rng(0)
    x = np.stack([a, c], 1) + 0.005 * rng.standard_normal((len(a), 2))
    audio, tr = tmp_path / "a", tmp_path / "t"
    audio.mkdir()
    tr.mkdir()
    write_wav(audio / "d.wav", x, 8000)
    (tr / "d.json").write_text(json.dumps({"segments": [
        {"start": 0, "end": 10, "speaker": "Agent", "text": "a"},
        {"start": 10, "end": 20, "speaker": "Customer", "text": "b"}]}))
    r = analyse_file(str(audio / "d.wav"), Options(transcripts_dir=str(tr)))
    assert "transcript_note" in r
    assert all("vad_vs_transcript" not in ch for ch in r["channels"])
    r2 = analyse_file(str(audio / "d.wav"), Options(transcripts_dir=str(tr), vad="transcript"))
    assert r2["error"] and "multi-channel" in r2["error"]


# 6. a single missing end must not disable timestamp checks
def test_timestamp_checks_with_partial_end_times(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"duration_sec": 60, "segments": [
        {"start": 0, "end": 2, "speaker": "A", "text": "one"},
        {"start": 5, "end": 3, "speaker": "B", "text": "two"},
        {"start": 400, "end": 401, "speaker": "A", "text": "three"},
        {"start": 402, "speaker": "B", "text": "four"},
    ]}))
    q = qa(load_transcript(p))
    assert q.timestamp_issues["end_before_start"] == 1
    assert q.timestamp_issues["beyond_duration"] == 2


def test_text_transcript_beyond_duration(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("[    0.0] Agent: hi\n[  900.0] Customer: bye\n")
    assert qa(load_transcript(p), audio_duration=60).timestamp_issues["beyond_duration"] == 1


# 7. Hindi spelled-out digits
@pytest.mark.parametrize("text", ["एक दो तीन चार पांच छह सात", "नौ आठ सात छह पांच चार", "दो दो दो दो दो दो"])
def test_hindi_spelled_digits(text):
    assert "spelled_digits_6plus" in {h["type"] for h in scan_pii(text)}


# 8. frame timing at 22.05 kHz (masks must stay aligned with time)
def test_22k_redaction_mask_alignment(tmp_path):
    sr = 22050
    rng = np.random.default_rng(1)
    x = speechlike(sr, 600, rng) + 0.003 * rng.standard_normal(sr * 600).astype(np.float32)
    t = np.arange(int(2 * sr)) / sr
    x[int(580 * sr):int(580 * sr) + len(t)] = 0.3 * np.sin(2 * np.pi * 1000 * t)
    audio, tr = tmp_path / "a", tmp_path / "t"
    audio.mkdir()
    tr.mkdir()
    write_wav(audio / "c.wav", x, sr)
    (tr / "c.json").write_text(json.dumps({"segments": [{"start": 0, "end": 600, "speaker": "A", "text": "x"}],
                                           "redacted_audio_segments": [{"start": 580.0, "end": 582.0}]}))
    r = analyse_file(str(audio / "c.wav"), Options(transcripts_dir=str(tr)))
    assert r["channels"][0]["tones_vs_redactions"]["redacted_detected_as_tone"] > 0.9


# 9. WER normalisation for Devanagari danda, curly apostrophes, ZWJ/ZWNJ
def test_wer_unicode_normalisation():
    assert wer("नमस्ते। आप कैसे हैं", "नमस्ते आप कैसे हैं").wer == 0
    assert wer("don’t stop", "don't stop").wer == 0
    assert wer("क्‍ष", "क्ष").wer == 0


def test_word_count_ignores_danda(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"segments": [{"start": 0, "end": 1, "speaker": "A", "text": "नमस्ते। आप कैसे हैं।"}]}))
    assert qa(load_transcript(p)).words == 4


# 10. band class of upsampled audio follows the source rate
@pytest.mark.parametrize("src,dst,cls", [(16000, 48000, "wideband"), (32000, 48000, "super-wideband")])
def test_band_class_of_upsampled_audio(tmp_path, src, dst, cls):
    x = ffmpeg_resample(tmp_path, lowpassed_noise(src, 10, src / 2 - 10), src, dst)
    r = effective_bandwidth(x, dst)
    assert r.band_limited and r.likely_source_rate == src
    assert r.band_class == cls and r.effective_hz <= src / 2


# 11/12. flag table counts files, and flag kinds ignore file names
def test_flag_kind_and_file_counting():
    from callqa.report import _flag_kind, summarize

    assert _flag_kind("exact duplicate of clipping_test.wav") == "exact duplicate"
    assert _flag_kind("ch1: low SNR 3.0 dB") == "low SNR"
    fake = {"file": "s.wav", "error": None, "flags": ["ch0: low SNR 3 dB", "ch1: low SNR 4 dB"],
            "format": {"duration_s": 10, "codec_label": "PCM", "sample_rate": 8000, "channels": 2, "bit_rate": 0,
                       "bits_per_sample": 16},
            "channels": []}
    s = summarize([fake], {"tools": {}})
    assert s["flag_counts"]["low SNR"] == 1


# 14. silent / empty files: strict JSON, no -inf, excluded from distributions
def test_silent_and_empty_files_in_scan(tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    write_wav(d / "zero.wav", np.zeros(8000 * 3), 8000)
    write_wav(d / "empty.wav", np.zeros(0), 8000)
    write_wav(d / "ok.wav", speechlike(8000, 5) + 0.01 * np.random.default_rng(0).standard_normal(40000), 8000)
    out = tmp_path / "o"
    assert main(["scan", str(d), "-j", "1", "--no-dedup", "-o", str(out)]) == 0
    text = (out / "results.json").read_text()
    assert "Infinity" not in text and "NaN" not in text
    data = json.loads(text)
    flags = {f["file"]: f["flags"] for f in data["files"]}
    assert any("silent file" in f for f in flags["zero.wav"])
    assert any("empty or too short" in f for f in flags["empty.wav"])
    bw = data["summary"]["metrics"]["effective_bandwidth_hz"]
    assert bw["min"] > 1000


# 15. overlap counts time with >= 2 speakers, once
def test_overlap_counted_once(tmp_path):
    p = tmp_path / "o.json"
    p.write_text(json.dumps({"segments": [
        {"start": 0, "end": 5, "speaker": "A", "text": "a"},
        {"start": 1, "end": 6, "speaker": "A", "text": "a"},
        {"start": 4, "end": 7, "speaker": "B", "text": "b"},
        {"start": 10, "end": 12, "speaker": "A", "text": "a"},
        {"start": 10, "end": 12, "speaker": "B", "text": "b"},
        {"start": 10, "end": 12, "speaker": "C", "text": "c"},
    ]}))
    assert qa(load_transcript(p)).overlap_seconds == pytest.approx(4.0)


# 16. clean sine has no peak plateau
def test_clean_sine_no_plateau():
    t = np.arange(48000 * 2) / 48000
    r = clipping((0.5 * np.sin(2 * np.pi * 100 * t)).astype(np.float32))
    assert r.peak_plateau_samples == 0


# Second review round
def test_standalone_danda_not_a_word():
    from callqa.transcripts import WORD_RE

    assert WORD_RE.findall("नमस्ते । आप कैसे हैं।") == ["नमस्ते", "आप", "कैसे", "हैं"]


@pytest.mark.parametrize("n", [0, 10, 8000 * 3])
def test_inspect_and_spectrogram_on_silent_or_tiny_files(tmp_path, n):
    p = write_wav(tmp_path / "s.wav", np.zeros(n), 8000)
    assert main(["inspect", p]) == 0
    assert main(["spectrogram", p, "-o", str(tmp_path / "s.png")]) in (0, 1)


@pytest.mark.parametrize("hz", [15, 20, 30])
def test_low_frequency_near_full_scale_sine_is_not_clipping(hz):
    sr = 48000
    t = np.arange(sr * 4) / sr
    x = np.round(10 ** (-0.5 / 20) * np.sin(2 * np.pi * hz * t) * 32767) / 32768
    r = clipping(x.astype(np.float32), sr=sr)
    assert r.clipping_rate_pct < 0.1


def test_clip_then_attenuate_still_caught_at_48k():
    sr = 48000
    t = np.arange(sr * 2) / sr
    x = 0.95 * np.clip(2 * np.sin(2 * np.pi * 200 * t), -1, 1)
    r = clipping(x.astype(np.float32), sr=sr)
    assert r.clipping_rate_pct > 30


def test_no_talk_share_without_explicit_end_times(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("[    0.0] Agent: hi\n[   30.0] Customer: hello\n")
    assert qa(load_transcript(p)).talk_share == {}
