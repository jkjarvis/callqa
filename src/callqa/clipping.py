"""Clipping detection.

Clipping is a *plateau*: several consecutive samples stuck at the maximum
value. A single sample touching the top is just a peak. We count samples that
belong to runs of >= MIN_RUN consecutive samples at (or beyond) full scale, and
separately runs stuck at the file's own peak level (clipping that happened
before a later volume reduction).

Lossy codecs (MP3, AAC...) smear flat tops into ripples, so on lossy files the
plateau count understates clipping; `near_full_scale_pct` is reported as a
supporting indicator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

MIN_RUN = 3
FULL_SCALE = 1.0 - 1.0 / 32768  # int16 full scale expressed in float
LSB = 1.0 / 32768
# ffmpeg decodes G.711 to these maximum magnitudes; "full scale" for those codecs.
CODEC_FULL_SCALE = {"pcm_mulaw": 32124 / 32768, "pcm_alaw": 32256 / 32768}
# A plateau at the file's own peak counts as clipping when the peak is this close to full scale.
PLATEAU_AS_CLIP_DBFS = -1.0


@dataclass
class ClippingResult:
    peak_dbfs: float | None
    clipped_samples: int
    clipping_rate_pct: float
    clip_events: int
    peak_plateau_samples: int
    near_full_scale_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def _runs(mask: np.ndarray, min_run: int):
    """Return (samples_in_runs, n_runs) for True runs of length >= min_run."""
    if not mask.any():
        return 0, 0
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    lengths = edges[1::2] - edges[::2]
    long = lengths[lengths >= min_run]
    return int(long.sum()), int(long.size)


def _signed_runs(x: np.ndarray, level: float, min_run: int):
    pos, npos = _runs(x >= level, min_run)
    neg, nneg = _runs(x <= -level, min_run)
    return pos + neg, npos + nneg


def clipping(x: np.ndarray, min_run: int = MIN_RUN, codec: str | None = None,
             sr: int | None = None) -> ClippingResult:
    """Clipping statistics. `codec` (ffprobe name) sets full scale for G.711.

    Plateaus below full scale need longer runs at high sample rates (3 samples
    at 16 kHz, 9 at 48 kHz): a slow, clean crest can repeat a 16-bit value 3x.
    """
    n = len(x)
    if n == 0:
        return ClippingResult(None, 0, 0.0, 0, 0, 0.0)
    full = CODEC_FULL_SCALE.get(codec or "", FULL_SCALE)
    peak = float(np.max(np.abs(x)))
    clipped, events = _signed_runs(x, full - LSB / 2, min_run)
    plateau = 0
    if peak > 1e-4:
        # Flat tops at the file's own peak: runs of samples exactly equal to
        # +/-peak (float precision). A clipped wave that was later turned down
        # keeps identical flat-top values; a clean crest never repeats 3 times.
        p_run = max(min_run, int(round(min_run * (sr or 16000) / 16000)))
        plateau, p_events = _signed_runs(x, peak - 1e-6, p_run)
        if plateau > clipped and 20 * np.log10(peak / full) >= PLATEAU_AS_CLIP_DBFS:
            clipped, events = plateau, p_events
    near = float(np.mean(np.abs(x) >= full * 10 ** (-1 / 20))) * 100  # within 1 dB of full scale
    return ClippingResult(
        peak_dbfs=round(float(20 * np.log10(peak)), 2) if peak > 0 else None,
        clipped_samples=clipped,
        clipping_rate_pct=round(100 * clipped / n, 4),
        clip_events=events,
        peak_plateau_samples=plateau,
        near_full_scale_pct=round(near, 4),
    )
