#!/usr/bin/env python3
"""Generate a small synthetic call dataset to try callqa on (no real data).

Creates OUT/audio/*.wav and OUT/transcripts/*.json with deliberate problems:

  clean_wideband.wav     16 kHz, quiet background                  -> good
  noisy_call.wav         8 kHz, loud background noise               -> low SNR
  upsampled_call.wav     8 kHz call saved as 44.1 kHz               -> band-limited
  clipped_call.wav       8 kHz, gain pushed into clipping           -> clipping
  hold_music_a.wav       8 kHz call containing the same hold music  -> repeated audio
  hold_music_b.wav         ... as this one
  dual_channel.wav       agent left, customer right (stereo)        -> per-channel results
  leaky_transcript.wav   transcript contains an unredacted number   -> PII flag

Speech comes from macOS `say` when available, otherwise a synthetic voice-like
signal is used.

    python scripts/make_demo_data.py demo
    callqa scan demo/audio -t demo/transcripts --mos -o demo/report
"""

from __future__ import annotations

import json
import shutil
import warnings
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly

LINES = [
    ("Agent", "{hello}, thank you for calling about your {topic}. How may I help you today?"),
    ("Customer", "Hi, I want to check the status of my {topic} please."),
    ("Agent", "{ok}, can you confirm the registered mobile number for the {topic}?"),
    ("Customer", "{yes}, it is the number I am calling from, the one ending in {days}."),
    ("Agent", "Thank you. Your {topic} request was processed {when} and will be done in {days} days."),
    ("Customer", "{thanks}, that is all for the {topic}."),
]
WORDS = {
    "yes": ["Yes", "Yeah", "Sure", "Yep", "Of course", "Right", "Okay", "Correct"],
    "hello": ["Good morning", "Hello", "Hi there", "Good afternoon", "Welcome", "Namaste", "Good evening", "Hey"],
    "ok": ["Sure", "Of course", "Certainly", "Alright", "No problem", "Right", "Okay then", "Absolutely"],
    "when": ["yesterday", "this morning", "last week", "on Monday", "an hour ago", "on Friday", "today", "last night"],
    "days": ["three", "five", "two", "seven", "four", "ten", "six", "eight"],
    "thanks": ["Great, thanks", "Perfect", "Thank you so much", "Lovely", "Brilliant", "Super", "Cool, thanks", "Wonderful"],
}


# Pairs of (agent, customer) macOS voices; each call gets its own pair, like
# different agents and callers. Missing voices fall back to the system default.
VOICES = [("Samantha", "Daniel"), ("Karen", "Fred"), ("Moira", "Rishi"), ("Tessa", "Ralph"),
          ("Kathy", "Aman"), ("Shelley", "Reed"), ("Sandy", "Eddy"), ("Tara", "Albert")]


def voice(text: str, sr: int, tmp: Path, idx: int, name: str | None, rate: int = 175) -> np.ndarray:
    if shutil.which("say"):
        out = tmp / f"v{idx}.wav"
        base = ["say", "--file-format=WAVE", f"--data-format=LEI16@{sr}", "-r", str(rate), "-o", str(out)]
        r = subprocess.run(base + (["-v", name] if name else []) + [text], capture_output=True)
        if r.returncode != 0 and name:
            r = subprocess.run(base + [text], capture_output=True)
        if r.returncode == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, x = wavfile.read(out)
            return x.astype(np.float32) / 32768
    return _synthetic(sr, 0.08 * len(text.split()) + 0.6, np.random.default_rng(idx))


def _synthetic(sr, seconds, rng):
    n = int(sr * seconds)
    f0 = rng.uniform(100, 210)
    phase = np.cumsum(np.full(n, f0) / sr)
    pulses = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
    y = np.zeros(n)
    for fc, bw in ((rng.uniform(400, 800), 120), (rng.uniform(1000, 2000), 150), (2600, 250)):
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fc / sr
        y += lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], pulses)
    env = (np.sin(2 * np.pi * rng.uniform(2.5, 4) * np.arange(n) / sr) > -0.2).astype(float)
    y *= env
    return (0.4 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


TOPICS = ["refund", "new SIM card", "bill payment", "plan upgrade", "broadband outage", "address change", "credit card", "insurance claim"]


def conversation(sr, tmp, gap=0.5, stereo=False, rng=None, call=0):
    """One synthetic call. Each `call` index gets its own topic and speaking rate,
    so different calls never share identical audio."""
    rng = rng or np.random.default_rng(call)
    topic = TOPICS[call % len(TOPICS)]
    rate = 150 + (call * 9) % 70
    agent, cust, segs, t = [], [], [], 0.0
    for i, (spk, text) in enumerate(LINES):
        text = text.format(topic=topic, **{k: v[call % len(v)] for k, v in WORDS.items()})
        agent_v, cust_v = VOICES[call % len(VOICES)]
        v = voice(text, sr, tmp, call * 100 + i, agent_v if spk == "Agent" else cust_v, rate=rate)
        silence = np.zeros(len(v), np.float32)
        agent.append(v if spk == "Agent" else silence)
        cust.append(v if spk == "Customer" else silence)
        segs.append({"start": round(t, 2), "end": round(t + len(v) / sr, 2), "speaker": spk, "text": text})
        t += len(v) / sr
        g = np.zeros(int(gap * sr), np.float32)
        agent.append(g)
        cust.append(g)
        t += gap
    a, c = np.concatenate(agent), np.concatenate(cust)
    if stereo:
        return np.stack([a, c], axis=1), segs
    return a + c, segs


def hold_music(sr, seconds=8.0):
    t = np.arange(int(sr * seconds)) / sr
    notes = [262, 330, 392, 523, 392, 330]
    x = np.zeros_like(t)
    for i, f in enumerate(notes * 4):
        s = i * 0.33
        m = (t >= s) & (t < s + 0.3)
        for h, g in ((1, 1.0), (2, 0.5), (3, 0.25)):
            x[m] += g * np.sin(2 * np.pi * f * h * t[m]) * np.exp(-(t[m] - s) * 4)
    return (0.25 * x / np.abs(x).max()).astype(np.float32)


def noise(n, level, rng):
    return (level * rng.standard_normal(n)).astype(np.float32)


def write(path, x, sr):
    wavfile.write(str(path), sr, np.clip(np.round(np.asarray(x) * 32767), -32768, 32767).astype(np.int16))


def main(out: Path):
    rng = np.random.default_rng(1)
    audio, trs = out / "audio", out / "transcripts"
    audio.mkdir(parents=True, exist_ok=True)
    trs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        def save(name, x, sr, segs, extra=None):
            write(audio / f"{name}.wav", x, sr)
            doc = {"duration_sec": round(len(x) / sr, 2), "segments": segs}
            doc.update(extra or {})
            (trs / f"{name}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")

        x, segs = conversation(16000, tmp, call=1)
        save("clean_wideband", x + noise(len(x), 0.001, rng), 16000, segs)

        x, segs = conversation(8000, tmp, call=2)
        save("noisy_call", x + noise(len(x), 0.05, rng), 8000, segs)

        x, segs = conversation(8000, tmp, call=3)
        x = x + noise(len(x), 0.002, rng)
        save("upsampled_call", resample_poly(x, 441, 80).astype(np.float32), 44100, segs)

        x, segs = conversation(8000, tmp, call=4)
        save("clipped_call", np.clip(4.0 * x + noise(len(x), 0.002, rng), -1, 1), 8000, segs)

        music = hold_music(8000)
        for name, at in (("hold_music_a", 0), ("hold_music_b", 1)):
            x, segs = conversation(8000, tmp, call=5 + 3 * at)
            x = x + noise(len(x), 0.002, rng)
            cut = int(len(x) * (0.3 if at == 0 else 0.6))
            x = np.concatenate([x[:cut], music + noise(len(music), 0.002, rng), x[cut:]])
            shift = len(music) / 8000
            for s in segs:
                if s["start"] * 8000 >= cut:
                    s["start"] = round(s["start"] + shift, 2)
                    s["end"] = round(s["end"] + shift, 2)
            save(name, x, 8000, segs)

        x, segs = conversation(8000, tmp, stereo=True, call=6)
        x[:, 1] += noise(len(x), 0.02, rng)  # customer on a noisier line
        x[:, 0] += noise(len(x), 0.001, rng)
        save("dual_channel", x, 8000, segs)

        x, segs = conversation(8000, tmp, call=7)
        segs[3]["text"] = "Yes, it is 98765 43210, the number I am calling from."
        save("leaky_transcript", x + noise(len(x), 0.002, rng), 8000, segs)
    print(f"Demo data written to {out}/audio and {out}/transcripts")
    print(f"Try:  callqa scan {out}/audio -t {out}/transcripts -o {out}/report")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo"))
