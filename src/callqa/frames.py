"""Shared framing helpers. All per-frame analysis uses a fixed 30 ms grid."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FRAME_MS = 30


def frame_len(sr: int, frame_ms: int = FRAME_MS) -> int:
    return int(round(sr * frame_ms / 1000))


def frames(x: np.ndarray, flen: int, hop: int | None = None) -> np.ndarray:
    """Return a (n_frames, flen) view of a 1-D signal (no padding)."""
    hop = hop or flen
    if len(x) < flen:
        return np.zeros((0, flen), dtype=x.dtype)
    return sliding_window_view(x, flen)[::hop]


def frame_power(x: np.ndarray, flen: int) -> np.ndarray:
    """Mean-square power of non-overlapping frames."""
    f = frames(x, flen)
    if f.shape[0] == 0:
        return np.zeros(0)
    return np.einsum("ij,ij->i", f, f, dtype=np.float64) / flen


def db(p, floor: float = 1e-12):
    return 10.0 * np.log10(np.maximum(p, floor))


def ranges_to_mask(ranges, n_frames: int, frame_s: float) -> np.ndarray:
    """Boolean frame mask: True where the frame centre falls inside any (start, end) range."""
    mask = np.zeros(n_frames, dtype=bool)
    if n_frames == 0:
        return mask
    centres = (np.arange(n_frames) + 0.5) * frame_s
    for start, end in ranges:
        if end <= start:
            continue
        mask |= (centres >= start) & (centres < end)
    return mask


def mask_to_ranges(mask: np.ndarray, frame_s: float, min_len_s: float = 0.0):
    """Contiguous True runs as (start_s, end_s) tuples."""
    out = []
    if mask.size == 0:
        return out
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    for s, e in zip(edges[::2], edges[1::2]):
        if (e - s) * frame_s >= min_len_s:
            out.append((round(s * frame_s, 3), round(e * frame_s, 3)))
    return out
