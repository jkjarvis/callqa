#!/usr/bin/env python3
"""Validate callqa's SNR estimate against known ground truth using real speech.

Speech is generated with macOS `say` (or pass your own clean speech WAV with
--speech), mixed with white, pink and babble noise at known SNRs, optionally
encoded as G.711 mu-law and 32 kbps MP3, and measured with callqa's default
pipeline (WebRTC VAD + fallback). Prints measured vs true SNR.

Ground truth: SNR = mean power of speech-active frames of the clean signal
divided by mean noise power (the same definition callqa uses).

    python scripts/validate_snr.py
    python scripts/validate_snr.py --speech my_clean_speech_8k.wav
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from callqa.audio import decode
from callqa.frames import db, frame_len, frame_power
from callqa.speech import analyse_speech

SR = 8000
TEXT = (
    "Hello, thank you for calling customer support. How may I help you today? "
    "I would like to check the status of my refund, I raised a request last week and nothing has happened yet. "
    "Okay, let me check that for you. Can you please confirm the registered mobile number? "
    "Thank you for holding. I can see the refund was processed yesterday and should reach your account "
    "in three to five working days. Is there anything else I can help you with? No, that is all, thank you."
)


def tts(tmp: Path) -> np.ndarray:
    if not shutil.which("say"):
        raise SystemExit("`say` not found (macOS only). Pass --speech with a clean speech WAV instead.")
    out = tmp / "speech.wav"
    subprocess.run(["say", "--file-format=WAVE", f"--data-format=LEI16@{SR}", "-o", str(out), TEXT], check=True)
    return decode(str(out), 1, SR)[:, 0]


def write(path: Path, x: np.ndarray) -> None:
    wavfile.write(str(path), SR, np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16))


def encode(tmp: Path, x: np.ndarray, args: list[str], ext: str) -> np.ndarray:
    src, dst = tmp / "mix.wav", tmp / f"mix_enc{ext}"
    write(src, x)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *args, str(dst)], check=True)
    return decode(str(dst), 1, SR)[:, 0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speech", help="clean speech WAV (any rate; resampled to 8 kHz)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        s = decode(a.speech, 1, SR)[:, 0] if a.speech else tts(tmp)
        gap = np.zeros(int(1.2 * SR), np.float32)
        s = np.concatenate([s, gap, s[: len(s) // 2], gap, s[len(s) // 3:]])
        p = frame_power(s, frame_len(SR))
        active = db(p) > db(p.max()) - 45
        ps = p[active].mean()
        other = np.resize(np.roll(s, len(s) // 3), len(s))
        babble = sum(np.roll(other, k * 7919) for k in range(4))
        print(f"{'noise':7} {'true':>6} {'pcm':>7} {'mu-law':>7} {'mp3-32k':>8}  note")
        errs = []
        for kind in ("white", "pink", "babble"):
            for snr in (0, 5, 10, 15, 20, 30):
                if kind == "white":
                    n = rng.standard_normal(len(s))
                elif kind == "pink":
                    w = np.fft.rfft(rng.standard_normal(len(s)))
                    f = np.fft.rfftfreq(len(s))
                    w[1:] /= np.sqrt(f[1:])
                    n = np.fft.irfft(w, len(s))
                else:
                    n = babble.copy()
                n = n.astype(np.float32)
                n *= np.sqrt(ps / 10 ** (snr / 10) / np.mean(n ** 2))
                x = (s + n).astype(np.float32)
                true = 10 * np.log10(ps / np.mean(n ** 2))
                r, *_ = analyse_speech(x, SR)
                rm, *_ = analyse_speech(encode(tmp, x, ["-c:a", "pcm_mulaw"], ".wav"), SR)
                rp, *_ = analyse_speech(encode(tmp, x, ["-b:a", "32k"], ".mp3"), SR)
                errs.append(r.snr_db - true)
                print(f"{kind:7} {true:6.1f} {r.snr_db:7.1f} {rm.snr_db:7.1f} {rp.snr_db:8.1f}  {r.snr_note[:45]}")
        e = np.abs(errs)
        print(f"\nPCM mean absolute error {e.mean():.2f} dB, max {e.max():.2f} dB over {len(e)} mixtures")


if __name__ == "__main__":
    main()
