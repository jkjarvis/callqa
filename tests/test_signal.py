"""Synthetic signals with known ground truth for bandwidth, clipping, SNR and tones."""

import numpy as np
import pytest

from callqa.audio import decode, probe, resample
from callqa.bandwidth import effective_bandwidth
from callqa.clipping import clipping
from callqa.frames import FRAME_MS, frame_len, frame_power, ranges_to_mask
from callqa.speech import analyse_speech, snr_from_masks, tone_frames

from .conftest import ffmpeg_resample, lowpassed_noise, speechlike, write_wav


# ------------------------------------------------------------------ bandwidth
def test_narrowband_upsampled_to_44k_is_band_limited(tmp_path):
    x8 = lowpassed_noise(8000, 20, 3400)
    x44 = ffmpeg_resample(tmp_path, x8, 8000, 44100)
    r = effective_bandwidth(x44, 44100)
    assert r.band_limited
    assert 3000 <= r.effective_hz <= 4300
    assert r.likely_source_rate == 8000
    assert r.band_class == "narrowband"


def test_native_fullband_is_not_band_limited():
    x = lowpassed_noise(44100, 10, 30000)  # no filtering: white noise
    r = effective_bandwidth(x, 44100)
    assert not r.band_limited
    assert r.effective_hz > 20000
    assert r.band_class == "fullband"


def test_wideband_16k_upsampled_to_48k(tmp_path):
    x = ffmpeg_resample(tmp_path, lowpassed_noise(16000, 10, 7000), 16000, 48000)
    r = effective_bandwidth(x, 48000)
    assert r.band_limited and 6500 <= r.effective_hz <= 8500
    assert r.likely_source_rate == 16000
    assert r.band_class == "wideband"


def test_native_8k_file_reports_narrowband_without_flag():
    x = lowpassed_noise(8000, 10, 3990)
    r = effective_bandwidth(x, 8000)
    assert r.band_class == "narrowband"
    assert not r.band_limited


# ------------------------------------------------------------------ clipping
def test_clean_sine_has_no_clipping():
    t = np.arange(8000 * 5) / 8000
    r = clipping((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert r.clipped_samples == 0 and r.clip_events == 0


def test_hard_clipped_sine_rate_matches_theory():
    sr = 8000
    t = np.arange(sr * 5) / sr
    x = np.clip(2.0 * np.sin(2 * np.pi * 100 * t), -1, 1).astype(np.float32)
    r = clipping(x)
    # |2 sin| >= 1 for 2/3 of each cycle -> ~66.7% of samples sit on the rails.
    assert r.clipping_rate_pct == pytest.approx(66.7, abs=1.0)
    assert r.clip_events == pytest.approx(2 * 100 * 5, rel=0.02)


def test_single_peak_touching_full_scale_is_not_clipping():
    x = np.zeros(8000, dtype=np.float32)
    x[100:103] = [0.9, 1.0, 0.95]
    r = clipping(x)
    assert r.clip_events == 0


def test_clipping_after_volume_reduction_found_as_peak_plateau():
    t = np.arange(8000 * 2) / 8000
    x = (0.5 * np.clip(2.0 * np.sin(2 * np.pi * 100 * t), -1, 1)).astype(np.float32)
    r = clipping(x)
    assert r.clipped_samples == 0          # nothing at full scale
    assert r.peak_plateau_samples > 0.5 * len(x)


# ----------------------------------------------------------------------- SNR
def _oracle_mix(snr_db, sr=8000, seconds=30, gain=1.0, rng=None):
    rng = rng or np.random.default_rng(0)
    s = speechlike(sr, seconds, np.random.default_rng(1))
    flen = frame_len(sr)
    p = frame_power(s, flen)
    speech_mask = p > 1e-6
    sig_power = p[speech_mask].mean()
    noise = rng.standard_normal(len(s)).astype(np.float32)
    noise *= np.sqrt(sig_power / 10 ** (snr_db / 10))
    return gain * (s + noise), speech_mask


@pytest.mark.parametrize("snr", [0, 5, 10, 20, 30, 40])
def test_snr_recovers_known_value_with_oracle_mask(snr):
    x, mask = _oracle_mix(snr)
    p = frame_power(x, frame_len(8000))
    got, *_ = snr_from_masks(p, mask, np.zeros_like(mask), FRAME_MS / 1000)
    assert got == pytest.approx(snr, abs=0.7)


def test_snr_unchanged_by_volume():
    x1, mask = _oracle_mix(15, gain=1.0)
    x3, _ = _oracle_mix(15, gain=0.3)
    p1 = frame_power(x1, frame_len(8000))
    p3 = frame_power(x3, frame_len(8000))
    a, *_ = snr_from_masks(p1, mask, np.zeros_like(mask), 0.03)
    b, *_ = snr_from_masks(p3, mask, np.zeros_like(mask), 0.03)
    assert a == pytest.approx(b, abs=1e-6)


@pytest.mark.parametrize("snr", [10, 20, 30])
def test_snr_with_webrtc_vad_on_speechlike_signal(snr):
    x, _ = _oracle_mix(snr, seconds=40)
    res, *_ = analyse_speech(x, 8000)
    assert res.snr_db is not None
    # The VAD is not an oracle; allow a few dB.
    assert res.snr_db == pytest.approx(snr, abs=4.0)


def test_digital_silence_is_not_used_as_noise():
    x, mask = _oracle_mix(20)
    x = np.concatenate([x, np.zeros(8000 * 10, dtype=np.float32)])
    mask = np.concatenate([mask, np.zeros(len(x) // frame_len(8000) - len(mask), bool)])
    res, *_ = analyse_speech(x, 8000, speech_mask=mask)
    assert res.snr_db == pytest.approx(20, abs=0.8)
    assert res.digital_silence_pct > 20


# --------------------------------------------------------------------- tones
def test_redaction_tone_detection():
    sr = 8000
    x, _ = _oracle_mix(25, seconds=20)
    t = np.arange(int(1.5 * sr)) / sr
    beep = 0.3 * np.sin(2 * np.pi * 1000 * t)
    ranges = [(3.0, 4.5), (11.0, 12.5)]
    for s, e in ranges:
        x[int(s * sr):int(s * sr) + len(beep)] = beep
    tones = tone_frames(x, sr)
    truth = ranges_to_mask(ranges, len(tones), 0.03)
    recall = (tones & truth).sum() / truth.sum()
    false_pos = (tones & ~truth).sum() * 0.03
    assert recall > 0.9
    assert false_pos < 0.5


# ------------------------------------------------------------ probe / decode
def test_probe_and_decode_roundtrip(tmp_path):
    x = speechlike(16000, 3)
    p = write_wav(tmp_path / "a.wav", x, 16000)
    info = probe(p)
    assert info.sample_rate == 16000 and info.channels == 1
    assert info.lossless and info.bits_per_sample == 16
    y = decode(p, 1)
    assert y.shape == (len(x), 1)
    assert np.max(np.abs(y[:, 0] - x)) < 1e-3


def test_long_redaction_tones_do_not_fake_a_band_limit():
    """Regression: loud 1 kHz redaction tones must not set the spectrum reference."""
    sr = 8000
    x = lowpassed_noise(sr, 60, 3900) * 0.1
    t = np.arange(int(8 * sr)) / sr
    for start in (5, 20, 40):
        x[start * sr:start * sr + len(t)] = 0.9 * np.sin(2 * np.pi * 1000 * t)
    r = effective_bandwidth(x, sr)
    assert r.effective_hz > 3700 and not r.band_limited


def test_snr_fallback_when_vad_hears_speech_everywhere():
    x, _ = _oracle_mix(5, seconds=40)
    res, *_ = analyse_speech(x, 8000, vad_aggressiveness=0)
    assert res.snr_db is not None
    assert res.snr_db == pytest.approx(5, abs=3.0)
