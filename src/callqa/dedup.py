"""Duplicate and repeated-audio detection (IVR prompts, hold music, re-delivered files).

Uses a Haitsma-Kalker style acoustic fingerprint: for each 256 ms frame (32 ms
hop, 87.5% overlap) at 8 kHz, 33 log-spaced bands between 300 and 3400 Hz give
32 bits from the sign of energy differences across bands and time. Long,
heavily overlapping frames make the bits robust to misalignment and added
noise; it works on narrowband telephony and survives re-encoding.

Matching: an inverted index of 16-bit halves of each sub-fingerprint votes for
(other file, time offset) pairs, Shazam-style. Candidates are verified by the
bit error rate (BER) of the aligned fingerprints; matching regions are those
where the smoothed BER stays below a threshold (random audio sits near 0.5).
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .audio import resample
from .frames import frames

FP_SR = 8000
NFFT = 2048
HOP = 256
FRAME_S = HOP / FP_SR  # 0.032 s
_EDGES = np.geomspace(300, 3400, 34)


@dataclass
class Fingerprint:
    hashes: np.ndarray      # uint32 per frame
    active: np.ndarray      # bool per frame (not silence)
    pcm_sha256: str
    duration_s: float


def fingerprint(x: np.ndarray, sr: int, exclude_tones: bool = True) -> Fingerprint:
    """Fingerprint a mono signal.

    Steady tones (redaction beeps, dial/ring tones) are excluded from
    matching: they are identical across files but are not duplicated content.
    """
    x = np.asarray(x, dtype=np.float32)
    digest = hashlib.sha256(np.round(x * 32767).astype("<i2").tobytes()).hexdigest()
    y = resample(x, sr, FP_SR)
    f = frames(y, NFFT, HOP)
    if f.shape[0] < 3:
        return Fingerprint(np.zeros(0, np.uint32), np.zeros(0, bool), digest, len(x) / sr)
    win = np.hanning(NFFT).astype(np.float32)
    spec = np.abs(np.fft.rfft(f * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(NFFT, 1 / FP_SR)
    band_idx = np.digitize(freqs, _EDGES) - 1
    bands = np.zeros((spec.shape[0], 33), dtype=np.float64)
    for b in range(33):
        sel = band_idx == b
        if sel.any():
            bands[:, b] = spec[:, sel].sum(axis=1)
    d = bands[:, :-1] - bands[:, 1:]                 # (n, 32)
    bits = (d[1:] - d[:-1]) > 0                      # (n-1, 32)
    weights = (1 << np.arange(32, dtype=np.uint64)).astype(np.uint64)
    hashes = (bits.astype(np.uint64) * weights).sum(axis=1).astype(np.uint32)
    # Frame level in dBFS (Hann-windowed power normalised to a full-scale sine = 0 dB).
    energy = 10 * np.log10(bands.sum(axis=1)[1:] / (NFFT * NFFT * 0.375 / 4) + 1e-20)
    floor = np.percentile(energy, 5)
    active = (energy > -70.0) & (energy > floor + 3.0)
    if exclude_tones:
        from .frames import FRAME_MS
        from .speech import tone_frames

        tones = tone_frames(y, FP_SR)
        if tones.any():
            tf = FRAME_MS / 1000
            # Fingerprint frame i spans [i*hop, i*hop + NFFT] (+1 hop for the time difference).
            starts = (np.arange(len(active)) * HOP) / FP_SR
            ends = starts + (NFFT + HOP) / FP_SR
            cum = np.concatenate([[0], np.cumsum(tones)])
            a = np.clip((starts / tf).astype(int), 0, len(tones))
            b = np.clip(np.ceil(ends / tf).astype(int), 0, len(tones))
            frac = (cum[b] - cum[a]) / np.maximum(b - a, 1)
            active &= frac < 0.2
    return Fingerprint(hashes, active, digest, len(x) / sr)


def _keys(h: np.ndarray) -> np.ndarray:
    """Two index keys per frame: low and high 16-bit halves (high half tagged)."""
    h = h.astype(np.int64)
    return np.stack([h & 0xFFFF, (1 << 16) | (h >> 16)], axis=1)


def _popcount32(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(a.astype("<u4").view(np.uint8).reshape(-1, 4), axis=1).sum(axis=1)


@dataclass
class Match:
    file_a: str
    start_a: float
    end_a: float
    file_b: str
    start_b: float
    end_b: float
    duration_s: float
    ber: float

    def to_dict(self) -> dict:
        return asdict(self)


def _verify(fa: Fingerprint, fb: Fingerprint, offset: int, ber_thr: float, smooth: int):
    """Longest aligned region (in frames of A) where smoothed BER < ber_thr."""
    a_start = max(0, -offset)
    a_end = min(len(fa.hashes), len(fb.hashes) - offset)
    if a_end - a_start < smooth:
        return None
    ha = fa.hashes[a_start:a_end]
    hb = fb.hashes[a_start + offset:a_end + offset]
    err = _popcount32(ha ^ hb) / 32.0
    both_active = fa.active[a_start:a_end] & fb.active[a_start + offset:a_end + offset]
    err = np.where(both_active, err, 0.5)  # silence is not evidence of a match
    k = np.ones(smooth) / smooth
    sm = np.convolve(err, k, mode="same")
    good = sm < ber_thr
    if not good.any():
        return None
    # Bridge short dropouts (< 1 s) inside a matching region (e.g. a note the
    # tone filter removed, or a burst of line noise).
    gap_max = int(round(1.0 / FRAME_S))
    idx = np.flatnonzero(good)
    for p, q in zip(idx[:-1], idx[1:]):
        if 1 < q - p <= gap_max:
            good[p:q] = True
    padded = np.concatenate([[False], good, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    lengths = edges[1::2] - edges[::2]
    i = int(lengths.argmax())
    s, e = int(edges[2 * i]), int(edges[2 * i + 1])
    return a_start + s, a_start + e, float(err[s:e].mean())


def find_repeats(prints: dict[str, Fingerprint], min_duration_s: float = 2.0,
                 ber_thr: float = 0.35, max_mean_ber: float = 0.25, min_votes: int = 6,
                 stop_df: float = 0.3):
    """Find exact duplicates and repeated segments across files.

    A region is traced while the smoothed bit error rate stays below `ber_thr`
    and accepted only if its mean BER is <= `max_mean_ber`. Calibration on real
    calls: identical audio re-encoded scores ~0.00-0.05, the same hold music in
    two calls ~0.18, the same sentence spoken again (same voice, live) 0.29-0.35,
    unrelated audio ~0.5. Re-spoken scripts are new audio and are not flagged.

    Returns (exact_duplicate_groups, matches).
    """
    names = sorted(prints)
    by_digest = defaultdict(list)
    for n in names:
        by_digest[prints[n].pcm_sha256].append(n)
    exact = [g for g in by_digest.values() if len(g) > 1]

    # Inverted index over active frames, keyed by each 16-bit half of the
    # sub-fingerprint; drop keys present in too many files (silence, hum).
    index: dict[int, list] = defaultdict(list)
    df = Counter()
    for fid, n in enumerate(names):
        fp = prints[n]
        fr = np.flatnonzero(fp.active)
        keys = _keys(fp.hashes[fr])
        for k in set(keys.ravel().tolist()):
            df[k] += 1
        for i, (k1, k2) in zip(fr.tolist(), keys.tolist()):
            index[k1].append((fid, i))
            index[k2].append((fid, i))
    max_df = max(2, int(np.ceil(stop_df * len(names))))
    stop = {h for h, c in df.items() if c > max_df}

    smooth = max(4, int(round(0.5 / FRAME_S)))
    min_frames = int(np.ceil(min_duration_s / FRAME_S))
    matches: list[Match] = []
    for fa_id, na in enumerate(names):
        fa = prints[na]
        votes: Counter = Counter()
        fr = np.flatnonzero(fa.active)
        for i, pair in zip(fr.tolist(), _keys(fa.hashes[fr]).tolist()):
            for k in pair:
                if k in stop:
                    continue
                for fb_id, j in index.get(k, ()):
                    if fb_id > fa_id:
                        votes[(fb_id, j - i)] += 1
        # Merge votes of neighbouring offsets (+/-1 frame jitter).
        merged: Counter = Counter()
        for (fb_id, off), c in votes.items():
            merged[(fb_id, off)] += c + votes.get((fb_id, off - 1), 0) + votes.get((fb_id, off + 1), 0)
        seen_pairs = set()
        for (fb_id, off), c in merged.most_common():
            if c < min_votes:
                break
            if any((fb_id, o) in seen_pairs for o in range(off - 3, off + 4)):
                continue
            seen_pairs.add((fb_id, off))
            nb = names[fb_id]
            r = _verify(fa, prints[nb], off, ber_thr, smooth)
            if r is None:
                continue
            s, e, ber = r
            if e - s < min_frames or ber > max_mean_ber:
                continue
            matches.append(Match(
                file_a=na, start_a=round(s * FRAME_S, 2), end_a=round(e * FRAME_S, 2),
                file_b=nb, start_b=round((s + off) * FRAME_S, 2), end_b=round((e + off) * FRAME_S, 2),
                duration_s=round((e - s) * FRAME_S, 2), ber=round(ber, 3),
            ))
    return exact, _collapse(matches)


def _collapse(matches: list[Match]) -> list[Match]:
    """For each file pair keep the longest match among those overlapping in time
    (periodic audio such as music loops matches at several offsets)."""
    kept: list[Match] = []
    for m in sorted(matches, key=lambda m: -m.duration_s):
        dup = False
        for k in kept:
            if (k.file_a, k.file_b) != (m.file_a, m.file_b):
                continue
            ov_a = min(k.end_a, m.end_a) - max(k.start_a, m.start_a)
            ov_b = min(k.end_b, m.end_b) - max(k.start_b, m.start_b)
            if max(ov_a, ov_b) > 0.5 * m.duration_s:
                dup = True
                break
        if not dup:
            kept.append(m)
    return sorted(kept, key=lambda m: (m.file_a, m.start_a))


def repeated_seconds(matches: list[Match]) -> dict[str, float]:
    """Union of matched intervals per file (seconds of audio shared with another file)."""
    spans = defaultdict(list)
    for m in matches:
        spans[m.file_a].append((m.start_a, m.end_a))
        spans[m.file_b].append((m.start_b, m.end_b))
    out = {}
    for f, iv in spans.items():
        iv.sort()
        total, cur_s, cur_e = 0.0, None, None
        for s, e in iv:
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    total += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            total += cur_e - cur_s
        out[f] = round(total, 2)
    return out
