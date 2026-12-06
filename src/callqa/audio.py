"""Probing and decoding audio files with ffprobe/ffmpeg."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from math import gcd
from typing import Optional

import numpy as np

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma",
    ".amr", ".au", ".aif", ".aiff", ".gsm", ".webm", ".mka", ".caf",
}

LOSSLESS_CODECS = {
    "pcm_s8", "pcm_u8", "pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be",
    "pcm_s32le", "pcm_s32be", "pcm_f32le", "pcm_f32be", "pcm_f64le", "pcm_f64be",
    "flac", "alac", "wavpack", "ape", "tta",
}

# Friendly names for codecs common in telephony / call recording.
CODEC_NAMES = {
    "pcm_mulaw": "G.711 mu-law",
    "pcm_alaw": "G.711 A-law",
    "g729": "G.729",
    "g723_1": "G.723.1",
    "g722": "G.722",
    "adpcm_g726": "G.726",
    "adpcm_g726le": "G.726",
    "amr_nb": "AMR-NB",
    "amr_wb": "AMR-WB",
    "gsm": "GSM",
    "gsm_ms": "GSM",
    "opus": "Opus",
    "mp3": "MP3",
    "aac": "AAC",
    "vorbis": "Vorbis",
    "flac": "FLAC",
    "pcm_s16le": "PCM 16-bit",
    "pcm_s16be": "PCM 16-bit",
    "pcm_s24le": "PCM 24-bit",
    "pcm_s32le": "PCM 32-bit",
    "pcm_f32le": "PCM float",
    "pcm_u8": "PCM 8-bit",
}


class ToolMissing(RuntimeError):
    """ffmpeg/ffprobe is not installed."""


class DecodeError(RuntimeError):
    """ffmpeg could not read the file."""


def require_ffmpeg() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise ToolMissing(
            f"{' and '.join(missing)} not found on PATH. Install ffmpeg "
            "(macOS: `brew install ffmpeg`, Ubuntu: `sudo apt install ffmpeg`)."
        )


@dataclass
class ProbeInfo:
    path: str
    container: str
    codec: str
    codec_label: str
    sample_rate: int
    channels: int
    duration_s: float
    bit_rate: Optional[int]
    bits_per_sample: Optional[int]
    lossless: bool
    companded: bool

    def to_dict(self) -> dict:
        return asdict(self)


def probe(path: str) -> ProbeInfo:
    require_ffmpeg()
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_streams", "-show_format", "-of", "json", path,
    ]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise DecodeError(out.stderr.decode(errors="replace").strip()[-400:] or "ffprobe failed")
    data = json.loads(out.stdout or b"{}")
    streams = data.get("streams") or []
    if not streams:
        raise DecodeError("no audio stream found")
    st = streams[0]
    fmt = data.get("format", {})
    codec = st.get("codec_name", "unknown")

    def _int(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    def _float(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    duration = _float(st.get("duration")) or _float(fmt.get("duration")) or 0.0
    lossless = codec in LOSSLESS_CODECS
    companded = codec in ("pcm_mulaw", "pcm_alaw")
    bits = None
    if lossless:
        bits = _int(st.get("bits_per_raw_sample")) or _int(st.get("bits_per_sample")) or None
    elif companded:
        bits = 8
    return ProbeInfo(
        path=path,
        container=fmt.get("format_name", "unknown"),
        codec=codec,
        codec_label=CODEC_NAMES.get(codec, codec),
        sample_rate=_int(st.get("sample_rate")) or 0,
        channels=_int(st.get("channels")) or 0,
        duration_s=round(duration, 3),
        bit_rate=_int(st.get("bit_rate")) or _int(fmt.get("bit_rate")),
        bits_per_sample=bits,
        lossless=lossless,
        companded=companded,
    )


def decode(path: str, channels: int, sample_rate: Optional[int] = None) -> np.ndarray:
    """Decode to float32 array of shape (n_samples, channels) at the native rate.

    Float output is not clipped by ffmpeg, so over-range samples from lossy
    decoders are preserved (useful for clipping analysis).
    """
    require_ffmpeg()
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
           "-f", "f32le", "-acodec", "pcm_f32le"]
    if sample_rate:
        cmd += ["-ar", str(sample_rate)]
    cmd += ["-ac", str(channels), "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise DecodeError(out.stderr.decode(errors="replace").strip()[-400:] or "ffmpeg failed")
    x = np.frombuffer(out.stdout, dtype="<f4").astype(np.float32)
    n = len(x) // channels
    return x[: n * channels].reshape(n, channels)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling of a 1-D signal."""
    if sr_in == sr_out:
        return x
    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
