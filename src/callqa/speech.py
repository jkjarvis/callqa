"""Voice activity, tone detection and SNR on a fixed 30 ms frame grid.

SNR here is a *loudness ratio*: average power of speech frames compared with
average power of the non-speech frames (pauses) in the same channel. Turning
the volume up changes neither, so it does not change SNR.

Known limitation (by design, and worth reporting): any human voice counts as
speech, so background talkers / TV / call-floor babble are counted as signal
and inflate SNR. Cross-check with DNSMOS BAK.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .audio import resample
from .frames import FRAME_MS, db, frame_len, frame_power, frames

VAD_RATES = (8000, 16000, 32000, 48000)
DIGITAL_SILENCE_DBFS = -90.0


# --------------------------------------------------------------------------- VAD
def webrtc_vad(x: np.ndarray, sr: int, aggressiveness: int = 2) -> np.ndarray:
    import webrtcvad

    if sr not in VAD_RATES:
        x = resample(x, sr, 16000)
        sr = 16000
    flen = frame_len(sr)
    n = len(x) // flen
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    vad = webrtcvad.Vad(aggressiveness)
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        out[i] = vad.is_speech(pcm[i * flen:(i + 1) * flen].tobytes(), sr)
    return out


# ------------------------------------------------------------------------- tones
def tone_frames(x: np.ndarray, sr: int, concentration: float = 0.93,
                min_frames: int = 3, min_dbfs: float = -50.0) -> np.ndarray:
    """Frames dominated by a single steady sinusoid (redaction beeps, test/dial tones).

    A frame is tonal if >= `concentration` of its energy sits within +/-2 FFT
    bins of the spectral peak. Measured on real calls: a 1 kHz redaction beep
    scores 0.97; speech exceeds 0.93 in ~4% of frames and hold music in ~3%,
    and the run/stability rule below removes most of those. Runs shorter than `min_frames` are discarded,
    and the peak frequency must stay within a few bins across the run.
    """
    flen = frame_len(sr)
    f = frames(x, flen)
    n = f.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    nfft = 1 << int(np.ceil(np.log2(flen * 2)))
    win = np.hanning(flen).astype(np.float32)
    spec = np.abs(np.fft.rfft(f * win, n=nfft, axis=1)) ** 2
    total = spec.sum(axis=1) + 1e-20
    peak_bin = spec.argmax(axis=1)
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(spec, axis=1)], axis=1)
    lo = np.clip(peak_bin - 2, 0, spec.shape[1])
    hi = np.clip(peak_bin + 3, 0, spec.shape[1])
    rows = np.arange(n)
    local = cum[rows, hi] - cum[rows, lo]
    power = frame_power(x, flen)[:n]
    tonal = (local / total >= concentration) & (db(power) >= min_dbfs)
    # Keep only runs of >= min_frames with a stable peak frequency.
    out = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not tonal[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and tonal[j + 1] and abs(int(peak_bin[j + 1]) - int(peak_bin[j])) <= 3:
            j += 1
        if j - i + 1 >= min_frames:
            out[i:j + 1] = True
        i = j + 1
    return out


# --------------------------------------------------------------------------- SNR
@dataclass
class SpeechResult:
    speech_ratio: float          # share of the channel's duration classified as speech
    speech_seconds: float
    digital_silence_pct: float   # frames below -90 dBFS (true zeros, mute, hold gaps)
    tone_seconds: float
    active_level_dbfs: float | None
    noise_floor_dbfs: float | None
    snr_db: float | None
    snr_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def snr_from_masks(power: np.ndarray, speech: np.ndarray, exclude: np.ndarray,
                   frame_s: float) -> tuple[float | None, float | None, float | None, str]:
    """SNR from frame powers and a speech mask.

    speech power = mean power of speech frames (contains speech + noise)
    noise power  = mean power of non-speech frames, top 10% trimmed so stray
                   missed speech does not dominate
    SNR = 10*log10((Ps+n - Pn) / Pn)
    Frames marked in `exclude` (tones, redaction) and digital silence are ignored.
    """
    silent = power < 10 ** (DIGITAL_SILENCE_DBFS / 10)
    usable = ~exclude & ~silent
    sp = speech & usable
    nz = ~speech & usable
    if sp.sum() * frame_s < 1.0:
        return None, None, None, "not enough speech (<1 s)"
    note = "ok"
    if nz.sum() * frame_s < 0.5 or nz.sum() < 0.03 * usable.sum():
        # The VAD called (almost) everything speech - typical when noise is
        # loud. Fall back to: noise = mean of the quietest 20% of usable
        # frames, speech+noise = mean of all usable frames. Validated against
        # known-SNR mixtures of real speech: ~1.6 dB mean abs error for white,
        # pink and babble noise (babble still reads high at very low SNR).
        vals = np.sort(power[usable])
        k = max(1, int(len(vals) * 0.2))
        noise = vals[:k]
        p_sn = float(vals.mean())
        note = "few pauses detected: noise estimated from quietest 20% of frames (lower confidence)"
        if len(vals) * frame_s < 2.0:
            return None, None, None, "too little audio"
    else:
        p_sn = float(power[sp].mean())
        noise = np.sort(power[nz])
        noise = noise[: max(1, int(np.ceil(len(noise) * 0.9)))]
    p_n = float(noise.mean())
    if p_n <= 0:
        return None, float(db(p_sn)), None, "noise floor is digital silence"
    active = float(db(p_sn))
    floor = float(db(p_n))
    if p_sn <= p_n:
        return -20.0, round(active, 2), round(floor, 2), "speech not louder than noise (clamped to -20 dB)"
    snr = float(10 * np.log10((p_sn - p_n) / p_n))
    return round(min(snr, 100.0), 2), round(active, 2), round(floor, 2), note


def analyse_speech(x: np.ndarray, sr: int, speech_mask: np.ndarray | None = None,
                   exclude_mask: np.ndarray | None = None, vad_aggressiveness: int = 2,
                   detect_tones: bool = True, transcript_mask: np.ndarray | None = None):
    """Run VAD (unless a mask is supplied), tone detection and SNR on one channel.

    speech_mask:     use this as the speech/pause decision (oracle; mainly for tests)
    transcript_mask: transcript-timestamp mode. Speech = transcript segments;
                     pauses = frames outside segments that the VAD *also* hears
                     as non-speech. Untranscribed audio the VAD hears (hold
                     music, IVR, side talk) is excluded rather than counted as noise.

    Rates other than 8/16/32/48 kHz are resampled to 16 kHz first so every
    mask shares an exact 30 ms grid.

    Returns (SpeechResult, mask, tone_mask, power), where mask is the VAD's
    own decision (in transcript mode too, so it can be cross-checked).
    """
    if sr not in VAD_RATES:
        x = resample(x, sr, 16000)
        sr = 16000
    flen = frame_len(sr)
    frame_s = FRAME_MS / 1000
    power = frame_power(x, flen)
    n = len(power)
    extra_exclude = None
    vad = None
    if transcript_mask is not None:
        vad = _fit(webrtc_vad(x, sr, vad_aggressiveness), n)
        speech_mask = _fit(transcript_mask, n)
        extra_exclude = ~speech_mask & vad
    elif speech_mask is None:
        speech_mask = webrtc_vad(x, sr, vad_aggressiveness)
    speech_mask = _fit(speech_mask, n)
    if vad is None:
        vad = speech_mask
    tones = tone_frames(x, sr) if detect_tones else np.zeros(n, dtype=bool)
    tones = _fit(tones, n)
    exclude = tones.copy()
    if exclude_mask is not None:
        exclude |= _fit(exclude_mask, n)
    if extra_exclude is not None:
        exclude |= extra_exclude
    snr, active, floor, note = snr_from_masks(power, speech_mask, exclude, frame_s)
    silent = power < 10 ** (DIGITAL_SILENCE_DBFS / 10)
    eff_speech = speech_mask & ~exclude
    res = SpeechResult(
        speech_ratio=round(float(eff_speech.mean()) if n else 0.0, 4),
        speech_seconds=round(float(eff_speech.sum()) * frame_s, 2),
        digital_silence_pct=round(100 * float(silent.mean()) if n else 0.0, 2),
        tone_seconds=round(float(tones.sum()) * frame_s, 2),
        active_level_dbfs=active,
        noise_floor_dbfs=floor,
        snr_db=snr,
        snr_note=note,
    )
    return res, vad, tones, power


def _fit(mask: np.ndarray, n: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if len(mask) >= n:
        return mask[:n]
    return np.concatenate([mask, np.zeros(n - len(mask), dtype=bool)])
