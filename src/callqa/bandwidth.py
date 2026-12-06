"""Effective bandwidth and upsampling / band-limit detection.

The file's sample rate says how high a frequency *could* be stored (half the
sample rate, the Nyquist frequency). The effective bandwidth is the highest
frequency that actually carries energy (long-term spectrum within 50 dB of its
peak). A deep, empty band above that edge, well below Nyquist,
means the audio passed through a lower-rate stage (e.g. an 8 kHz phone line)
and was later upsampled, or a lossy codec low-passed it. Lost bandwidth can
never be recovered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .frames import db, frames

# Long-term spectrum level (relative to its peak) above which a frequency is
# considered to carry energy. Natural speech/noise at the top of a genuine
# full-band recording sits well within this range; filtered-out bands sit
# far below it.
THRESHOLD_DB = 50.0
# Ceiling depth: median level of the octave below the edge minus the 95th
# percentile level of everything above it. Upsampled / low-passed audio shows
# 50-75 dB here (empty band above the edge); natural recordings, even with
# little high-frequency content, stay below ~25 dB because noise fills the band.
DEPTH_DB = 30.0
STANDARD_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


@dataclass
class BandwidthResult:
    effective_hz: float | None
    nyquist_hz: float
    band_class: str
    ceiling_depth_db: float | None
    band_limited: bool
    likely_source_rate: int | None
    ltas_freqs: list | None = None
    ltas_db: list | None = None

    def to_dict(self, include_spectrum: bool = False) -> dict:
        d = asdict(self)
        if not include_spectrum:
            d.pop("ltas_freqs")
            d.pop("ltas_db")
        return d


def band_class(hz: float) -> str:
    if hz <= 4500:
        return "narrowband"
    if hz <= 8500:
        return "wideband"
    if hz <= 16500:
        return "super-wideband"
    return "fullband"


def long_term_spectrum(x: np.ndarray, sr: int, exclude_tones: bool = True):
    """Average power spectrum over the louder half of 32 ms frames.

    Steady tones (e.g. 1 kHz redaction beeps) are excluded: they would
    otherwise set the reference peak and make real content look quieter.
    """
    nfft = 1 << int(np.ceil(np.log2(0.032 * sr)))
    hop = nfft // 2
    f = frames(x, nfft, hop)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    if f.shape[0] < 4:
        return freqs, None
    if not np.any(f):
        return freqs, None  # digital silence
    win = np.hanning(nfft).astype(np.float32)
    spec = np.abs(np.fft.rfft(f * win, axis=1)) ** 2
    energy = spec.sum(axis=1)
    if exclude_tones:
        from .speech import tone_frames

        tones = tone_frames(x, sr)
        if tones.any():
            from .frames import frame_len

            tone_frame_s = frame_len(sr) / sr  # actual tone-frame length (rounded samples)
            centres = (np.arange(f.shape[0]) * hop + nfft / 2) / sr
            idx = np.clip((centres / tone_frame_s).astype(int), 0, len(tones) - 1)
            tonal = tones[idx]
            if (~tonal).sum() >= 4:
                spec, energy = spec[~tonal], energy[~tonal]
    keep = energy > max(np.percentile(energy, 50), 1e-20)
    if keep.sum() < 2:
        keep = energy > 0
    if keep.sum() < 2:
        return freqs, None
    ltas = spec[keep].mean(axis=0)
    # Light smoothing (~3 bins) so single-bin dips don't move the edge.
    k = np.ones(3) / 3
    ltas = np.convolve(ltas, k, mode="same")
    return freqs, ltas


def effective_bandwidth(x: np.ndarray, sr: int, threshold_db: float = THRESHOLD_DB,
                        keep_spectrum: bool = False) -> BandwidthResult:
    nyq = sr / 2
    freqs, ltas = long_term_spectrum(x, sr)
    if ltas is None:
        return BandwidthResult(None, nyq, "unknown", None, False, None)
    ltas_db = db(ltas, 1e-20)
    ref_band = (freqs >= 100) & (freqs <= min(4000, nyq))
    ref = ltas_db[ref_band].max() if ref_band.any() else ltas_db.max()
    above = np.flatnonzero(ltas_db >= ref - threshold_db)
    eff = float(freqs[above.max()]) if above.size else 0.0

    depth = None
    below = ltas_db[(freqs >= 0.5 * eff) & (freqs <= eff)]
    over = ltas_db[(freqs >= 1.1 * eff + 100) & (freqs <= nyq)]
    if below.size and over.size >= 5:
        depth = float(np.median(below) - np.percentile(over, 95))
    band_limited = bool(eff < 0.85 * nyq and depth is not None and depth >= DEPTH_DB)
    src = None
    if band_limited:
        # Refine the edge: the 50 dB rule follows the resampler's filter skirt
        # past the true cut-off when content is loud right up to it. Use the
        # last frequency within 20 dB of the octave below instead.
        local = np.median(below)
        within = np.flatnonzero((ltas_db >= local - 20) & (freqs <= eff))
        if within.size:
            eff = float(freqs[within.max()])
        # Smallest standard rate whose Nyquist covers the observed content
        # (10% slack for resampler transition bands).
        src = next((r for r in STANDARD_RATES if r / 2 >= eff * 0.9), None)
        if src is not None and src >= sr:
            src = None  # native-rate file: a codec low-pass or narrow channel, not upsampling
        if src is not None:
            # The measured edge includes the resampler's filter skirt; the source
            # cannot have held more than its own Nyquist frequency.
            eff = min(eff, src / 2)
    res = BandwidthResult(
        effective_hz=round(eff, 1),
        nyquist_hz=nyq,
        band_class=band_class(eff),
        ceiling_depth_db=None if depth is None else round(depth, 1),
        band_limited=band_limited,
        likely_source_rate=src,
    )
    if keep_spectrum:
        res.ltas_freqs = freqs.tolist()
        res.ltas_db = (ltas_db - ref).tolist()
    return res
