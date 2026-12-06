"""Per-file analysis: ties together format, bandwidth, clipping, speech/SNR,
DNSMOS and transcript checks, and assigns flags."""

from __future__ import annotations

import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .audio import ProbeInfo, decode, probe
from .bandwidth import effective_bandwidth
from .clipping import clipping
from .frames import FRAME_MS, ranges_to_mask
from .speech import analyse_speech


@dataclass
class Thresholds:
    snr_poor_db: float = 10.0          # below: noise nearly as loud as the voice
    snr_fair_db: float = 20.0          # below: typical noisy call centre
    clipping_pct: float = 0.1          # above: flag
    speech_ratio_min: float = 0.2      # below: mostly silence / hold
    digital_silence_pct: float = 30.0  # above: long mutes / dead air
    sig_min: float = 2.5               # DNSMOS SIG below: audible distortion
    bak_min: float = 2.5               # DNSMOS BAK below: intrusive background
    unclear_per_100_words: float = 5.0


@dataclass
class Options:
    transcripts_dir: str | None = None
    vad: str = "webrtc"          # webrtc | transcript
    vad_aggressiveness: int = 2
    mos: bool = False
    mos_hop_s: float = 3.0
    exclude_redactions: bool = True
    thresholds: Thresholds = field(default_factory=Thresholds)


def snr_grade(snr: float | None, th: Thresholds) -> str:
    if snr is None:
        return "n/a"
    if snr < th.snr_poor_db:
        return "poor"
    if snr < th.snr_fair_db:
        return "fair"
    if snr < 30:
        return "good"
    return "excellent"


_MOS_CACHE = {}


def _mos_model():
    from .mos import DNSMOS

    if "m" not in _MOS_CACHE:
        _MOS_CACHE["m"] = DNSMOS()
    return _MOS_CACHE["m"]


def analyse_file(path: str, opts: Options, name: str | None = None) -> dict:
    """Analyse one audio file. Never raises; errors are reported in the result.

    `name` identifies the file in reports (scan passes the path relative to the
    scanned folder so same-named files in different folders stay distinct).
    """
    result: dict = {"file": name or Path(path).name, "path": str(path), "error": None, "flags": []}
    try:
        info: ProbeInfo = probe(path)
        result["format"] = info.to_dict()
        x = decode(path, max(1, info.channels))
        sr = info.sample_rate
        result["format"]["decoded_seconds"] = round(len(x) / sr, 3) if sr else 0

        transcript = None
        tqa = None
        if opts.transcripts_dir is not None or opts.vad == "transcript":
            from .transcripts import find_transcript, load_transcript, qa

            tpath = find_transcript(Path(path), Path(opts.transcripts_dir) if opts.transcripts_dir else None)
            if tpath:
                transcript = load_transcript(tpath)
                tqa = qa(transcript, info.duration_s)
                result["transcript"] = {"path": str(tpath), **tqa.to_dict()}
            else:
                result["transcript"] = None

        channels = []
        frame_s = FRAME_MS / 1000
        multi = x.shape[1] > 1
        if multi and transcript is not None:
            # Speaker -> channel mapping is unknown, so segment timestamps can't be
            # applied per channel. Redaction ranges (absolute times) still apply.
            result["transcript_note"] = "multi-channel file: transcript speech masks and VAD cross-checks skipped"
            if opts.vad == "transcript":
                raise ValueError("--vad transcript is not supported for multi-channel files (speaker-to-channel mapping unknown)")
        for ch in range(x.shape[1]):
            sig = x[:, ch]
            n_frames = int(len(sig) / sr / (FRAME_MS / 1000))  # 30 ms grid, by time
            speech_mask = None
            tr_mask = None
            exclude = None
            if transcript is not None and opts.exclude_redactions and transcript.redacted_ranges:
                exclude = ranges_to_mask(transcript.redacted_ranges, n_frames, frame_s)
            if opts.vad == "transcript":
                if transcript is None or not transcript.has_end_times:
                    raise ValueError("--vad transcript needs a JSON transcript with segment start/end times")
                tr_mask = ranges_to_mask([(s.start, s.end) for s in transcript.segments
                                          if s.start is not None and s.end is not None], n_frames, frame_s)
            sp, smask, tones, _ = analyse_speech(sig, sr, speech_mask, exclude, opts.vad_aggressiveness,
                                                 transcript_mask=tr_mask)
            ch_res = {
                "channel": ch,
                "bandwidth": effective_bandwidth(sig, sr).to_dict(),
                "clipping": clipping(sig, codec=info.codec, sr=sr).to_dict(),
                "speech": sp.to_dict(),
                "snr_grade": snr_grade(sp.snr_db, opts.thresholds),
            }
            # Cross-checks against the transcript (independent evidence).
            if transcript is not None and transcript.has_end_times and not multi:
                tmask = ranges_to_mask([(s.start, s.end) for s in transcript.segments
                                        if s.start is not None and s.end is not None], len(smask), frame_s)
                both = smask & tmask
                ch_res["vad_vs_transcript"] = {
                    "transcript_speech_covered_by_vad": round(both.sum() / tmask.sum(), 3) if tmask.sum() else None,
                    "vad_speech_inside_transcript": round(both.sum() / smask.sum(), 3) if smask.sum() else None,
                }
                if transcript.redacted_ranges:
                    rmask = ranges_to_mask(transcript.redacted_ranges, len(tones), frame_s)
                    ch_res["tones_vs_redactions"] = {
                        "redacted_seconds": round(rmask.sum() * frame_s, 2),
                        "redacted_detected_as_tone": round((rmask & tones).sum() / rmask.sum(), 3) if rmask.sum() else None,
                        "tone_seconds_outside_redactions": round((tones & ~rmask).sum() * frame_s, 2),
                    }
            if opts.mos:
                from .mos import MosUnavailable

                try:
                    ch_res["dnsmos"] = _mos_model().score(sig, sr, opts.mos_hop_s).to_dict()
                except MosUnavailable as e:
                    ch_res["dnsmos"] = None
                    ch_res["dnsmos_note"] = str(e)
            channels.append(ch_res)
        result["channels"] = channels
        result["flags"] = flags_for(result, opts.thresholds)
    except Exception as e:  # report, don't crash the batch
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc(limit=3)
    return result


def flags_for(r: dict, th: Thresholds) -> list[str]:
    out = []
    fmt = r.get("format", {})
    dur = fmt.get("decoded_seconds") or 0
    if dur < 1.0:
        out.append(f"empty or too short ({dur:.2f} s)")
    elif all(c["clipping"]["peak_dbfs"] is None for c in r.get("channels", [])):
        out.append("silent file (all samples zero)")
    if not fmt.get("lossless"):
        if fmt.get("companded"):
            out.append(f"companded 8-bit telephony codec ({fmt.get('codec_label')})")
        else:
            out.append(f"lossy codec ({fmt.get('codec_label')}"
                       + (f" {round(fmt['bit_rate'] / 1000)} kbps" if fmt.get("bit_rate") else "") + ")")
    for ch in r.get("channels", []):
        tag = f"ch{ch['channel']}: " if len(r.get("channels", [])) > 1 else ""
        bw = ch["bandwidth"]
        if bw["band_limited"] and bw["effective_hz"]:
            if bw["likely_source_rate"]:
                out.append(f"{tag}band-limited: content stops at ~{bw['effective_hz']:.0f} Hz in a "
                           f"{int(bw['nyquist_hz'] * 2)} Hz file (upsampled from ~{bw['likely_source_rate']} Hz, "
                           f"or a codec low-pass)")
            else:
                out.append(f"{tag}band-limited: content stops at ~{bw['effective_hz']:.0f} Hz, below this "
                           f"file's {bw['nyquist_hz']:.0f} Hz limit (codec low-pass or narrow channel)")
        c = ch["clipping"]
        if c["clipping_rate_pct"] > th.clipping_pct:
            out.append(f"{tag}clipping {c['clipping_rate_pct']:.3f}% of samples ({c['clip_events']} events)")
        sp = ch["speech"]
        if sp["snr_db"] is not None and sp["snr_db"] < th.snr_poor_db:
            out.append(f"{tag}low SNR {sp['snr_db']:.1f} dB")
        if sp["speech_ratio"] < th.speech_ratio_min and dur >= 1.0 and c["peak_dbfs"] is not None:
            out.append(f"{tag}little speech ({sp['speech_ratio'] * 100:.0f}% of duration)")
        if sp["digital_silence_pct"] > th.digital_silence_pct:
            out.append(f"{tag}digital silence {sp['digital_silence_pct']:.0f}% (mute/hold/dead air)")
        m = ch.get("dnsmos")
        if m:
            if m["sig"] < th.sig_min:
                out.append(f"{tag}DNSMOS SIG {m['sig']:.2f} (speech distortion: codec artifacts, packet loss)")
            if m["bak"] < th.bak_min:
                out.append(f"{tag}DNSMOS BAK {m['bak']:.2f} (intrusive background)")
    t = r.get("transcript")
    if t:
        if t["pii_hits"]:
            kinds = sorted({h["type"] for h in t["pii_hits"]})
            out.append(f"possible unredacted PII in transcript: {len(t['pii_hits'])} hit(s) ({', '.join(kinds)})")
        if t["timestamp_errors"]:
            kinds = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in t["timestamp_issues"].items() if v and k != "zero_length")
            out.append(f"transcript timestamp errors: {kinds}")
        if t["unclear_per_100_words"] > th.unclear_per_100_words:
            out.append(f"[unclear] rate {t['unclear_per_100_words']:.1f} per 100 words")
    elif r.get("transcript", "absent") is None:
        out.append("no transcript found")
    return out


def tool_versions() -> dict:
    import scipy

    v = {"callqa": __version__, "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        import webrtcvad  # noqa: F401
        from importlib.metadata import version

        v["webrtcvad"] = version("webrtcvad-wheels")
    except Exception:
        pass
    try:
        import onnxruntime

        v["onnxruntime"] = onnxruntime.__version__
    except Exception:
        pass
    import subprocess

    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()
        v["ffmpeg"] = out[0].split()[2] if out else "?"
    except Exception:
        v["ffmpeg"] = "missing"
    return v


def asdict_safe(o):
    return asdict(o)
