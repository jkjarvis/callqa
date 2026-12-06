import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import butter, lfilter, sosfilt

RNG = np.random.default_rng(1234)


def speechlike(sr: int, seconds: float, rng=None) -> np.ndarray:
    """Voiced, formant-filtered pulse train with random pitch, formants and syllables.

    Each call with a different rng gives different "speech"; with rng=None the
    output is deterministic (fixed seed).
    """
    rng = rng if rng is not None else np.random.default_rng(99)
    n = int(sr * seconds)
    t = np.arange(n) / sr
    # Random pitch contour: smoothed random walk around a random base pitch.
    knots = rng.normal(0, 25, int(seconds * 4) + 2)
    f0 = rng.uniform(95, 220) + np.interp(t, np.linspace(0, seconds, len(knots)), knots)
    phase = np.cumsum(np.maximum(f0, 60) / sr)
    pulses = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
    # Syllables: random on/off durations, each with its own formant set.
    y = np.zeros(n)
    pos = 0
    while pos < n:
        on = int(sr * rng.uniform(0.12, 0.35))
        off = int(sr * rng.uniform(0.05, 0.4))
        seg = pulses[pos:pos + on]
        if seg.size:
            out = np.zeros(seg.size)
            for fc, bw in ((rng.uniform(300, 900), 120), (rng.uniform(900, 2200), 150), (rng.uniform(2200, 3300), 250)):
                if fc < sr / 2 - bw:
                    b, a = _resonator(fc, bw, sr)
                    out += lfilter(b, a, seg)
            y[pos:pos + seg.size] = out * np.hanning(seg.size) ** 0.3
        pos += on + off
    return (y / (np.abs(y).max() + 1e-12) * 0.5).astype(np.float32)


def _resonator(fc, bw, sr):
    r = np.exp(-np.pi * bw / sr)
    th = 2 * np.pi * fc / sr
    return [1 - r], [1, -2 * r * np.cos(th), r * r]


def lowpassed_noise(sr: int, seconds: float, cutoff: float, rng=RNG) -> np.ndarray:
    x = rng.standard_normal(int(sr * seconds))
    if cutoff < sr / 2:
        sos = butter(12, cutoff, fs=sr, output="sos")
        x = sosfilt(sos, x)
    return (0.2 * x / np.abs(x).max()).astype(np.float32)


def ffmpeg_resample(tmp_path, x, sr_in, sr_out, name="r"):
    """Resample with ffmpeg (sharp filter, like real-world tools)."""
    import subprocess

    from callqa.audio import decode

    src = write_wav(tmp_path / f"{name}_in.wav", x, sr_in)
    dst = tmp_path / f"{name}_out.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ar", str(sr_out), str(dst)], check=True)
    return decode(str(dst), 1)[:, 0]


def write_wav(path, x, sr):
    x = np.asarray(x)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)
    return str(path)


@pytest.fixture
def rng():
    return np.random.default_rng(42)
