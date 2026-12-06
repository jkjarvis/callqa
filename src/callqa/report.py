"""Batch aggregation and report writing (JSON, CSV, Markdown data-card draft)."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FLAT_FIELDS = [
    ("file", lambda r, c: r["file"]),
    ("channel", lambda r, c: c["channel"]),
    ("codec", lambda r, c: r["format"]["codec_label"]),
    ("sample_rate", lambda r, c: r["format"]["sample_rate"]),
    ("channels", lambda r, c: r["format"]["channels"]),
    ("bit_rate", lambda r, c: r["format"]["bit_rate"]),
    ("bits_per_sample", lambda r, c: r["format"]["bits_per_sample"]),
    ("duration_s", lambda r, c: r["format"]["duration_s"]),
    ("effective_bandwidth_hz", lambda r, c: c["bandwidth"]["effective_hz"]),
    ("band_class", lambda r, c: c["bandwidth"]["band_class"]),
    ("band_limited", lambda r, c: c["bandwidth"]["band_limited"]),
    ("peak_dbfs", lambda r, c: c["clipping"]["peak_dbfs"]),
    ("clipping_rate_pct", lambda r, c: c["clipping"]["clipping_rate_pct"]),
    ("clip_events", lambda r, c: c["clipping"]["clip_events"]),
    ("near_full_scale_pct", lambda r, c: c["clipping"]["near_full_scale_pct"]),
    ("snr_db", lambda r, c: c["speech"]["snr_db"]),
    ("snr_grade", lambda r, c: c["snr_grade"]),
    ("active_level_dbfs", lambda r, c: c["speech"]["active_level_dbfs"]),
    ("noise_floor_dbfs", lambda r, c: c["speech"]["noise_floor_dbfs"]),
    ("speech_ratio", lambda r, c: c["speech"]["speech_ratio"]),
    ("speech_seconds", lambda r, c: c["speech"]["speech_seconds"]),
    ("digital_silence_pct", lambda r, c: c["speech"]["digital_silence_pct"]),
    ("tone_seconds", lambda r, c: c["speech"]["tone_seconds"]),
    ("dnsmos_sig", lambda r, c: (c.get("dnsmos") or {}).get("sig")),
    ("dnsmos_bak", lambda r, c: (c.get("dnsmos") or {}).get("bak")),
    ("dnsmos_ovrl", lambda r, c: (c.get("dnsmos") or {}).get("ovrl")),
    ("repeated_audio_s", lambda r, c: r.get("repeated_audio_s")),
    ("transcript_words", lambda r, c: (r.get("transcript") or {}).get("words")),
    ("transcript_script", lambda r, c: (r.get("transcript") or {}).get("script")),
    ("code_switched_segment_pct", lambda r, c: (r.get("transcript") or {}).get("code_switched_segment_pct")),
    ("unclear_per_100_words", lambda r, c: (r.get("transcript") or {}).get("unclear_per_100_words")),
    ("pii_hits", lambda r, c: len((r.get("transcript") or {}).get("pii_hits", [])) if r.get("transcript") else None),
    ("vad_covers_transcript", lambda r, c: (c.get("vad_vs_transcript") or {}).get("transcript_speech_covered_by_vad")),
    ("redactions_detected_as_tone", lambda r, c: (c.get("tones_vs_redactions") or {}).get("redacted_detected_as_tone")),
    ("flags", lambda r, c: " | ".join(r.get("flags", []))),
]


def rows(results: list[dict]) -> list[dict]:
    out = []
    for r in results:
        if r.get("error"):
            out.append({"file": r["file"], "flags": f"ERROR: {r['error']}"})
            continue
        for c in r["channels"]:
            out.append({k: f(r, c) for k, f in FLAT_FIELDS})
    return out


def dist(values) -> dict | None:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    return {
        "n": int(v.size),
        "mean": round(float(v.mean()), 3),
        "median": round(float(np.median(v)), 3),
        "p10": round(float(np.percentile(v, 10)), 3),
        "p90": round(float(np.percentile(v, 90)), 3),
        "min": round(float(v.min()), 3),
        "max": round(float(v.max()), 3),
    }


def summarize(results: list[dict], meta: dict) -> dict:
    ok = [r for r in results if not r.get("error")]
    rws = [row for row in rows(ok)]
    total_s = sum(r["format"]["duration_s"] for r in ok)
    s = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **meta,
        "files": len(results),
        "files_failed": len(results) - len(ok),
        "total_hours": round(total_s / 3600, 3),
        "codecs": dict(Counter(r["format"]["codec_label"] for r in ok)),
        "sample_rates": dict(Counter(str(r["format"]["sample_rate"]) for r in ok)),
        "channel_layouts": dict(Counter(str(r["format"]["channels"]) for r in ok)),
        "bit_rates_kbps": dict(Counter(str(round((r["format"]["bit_rate"] or 0) / 1000)) for r in ok)),
        "band_classes": dict(Counter(row["band_class"] for row in rws)),
        "band_limited_channels": sum(1 for row in rws if row["band_limited"]),
        "snr_fallback_channels": sum(1 for r in ok for c in r["channels"] if c["speech"]["snr_note"].startswith("few pauses")),
        "snr_grades": dict(Counter(row["snr_grade"] for row in rws)),
        "metrics": {},
        # Files per flag kind (a stereo file with the same flag on both channels counts once).
        "flag_counts": dict(Counter(k for r in results for k in {_flag_kind(f) for f in r.get("flags", [])})),
        "files_with_flags": sum(1 for r in results if r.get("flags")),
    }
    for key in ("effective_bandwidth_hz", "snr_db", "active_level_dbfs", "noise_floor_dbfs",
                "speech_ratio", "digital_silence_pct", "clipping_rate_pct", "near_full_scale_pct",
                "peak_dbfs", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "duration_s",
                "vad_covers_transcript", "redactions_detected_as_tone"):
        d = dist(row.get(key) for row in rws)
        if d:
            s["metrics"][key] = d
    by_ch = {}
    for ch in sorted({row["channel"] for row in rws}):
        sub = [row for row in rws if row["channel"] == ch]
        by_ch[str(ch)] = {k: dist(row.get(k) for row in sub) for k in ("snr_db", "dnsmos_sig", "dnsmos_bak", "clipping_rate_pct")}
    s["per_channel"] = by_ch
    tr = [r["transcript"] for r in ok if r.get("transcript")]
    if tr:
        speakers = Counter()
        tags = Counter()
        for t in tr:
            speakers.update(t["speakers"])
            tags.update(t["redaction_tags"])
        s["transcripts"] = {
            "files_with_transcript": len(tr),
            "files_missing_transcript": sum(1 for r in ok if "transcript" in r and r["transcript"] is None),
            "segments": sum(t["segments"] for t in tr),
            "words": sum(t["words"] for t in tr),
            "speaker_labels": dict(speakers),
            "scripts": dict(Counter(t["script"] for t in tr)),
            "unclear_total": sum(t["unclear_count"] for t in tr),
            "unclear_per_100_words": round(100 * sum(t["unclear_count"] for t in tr) / max(1, sum(t["words"] for t in tr)), 2),
            "redaction_tags": dict(tags.most_common()),
            "redacted_audio_seconds": round(sum(t["redacted_audio_seconds"] for t in tr), 1),
            "pii_hits": sum(len(t["pii_hits"]) for t in tr),
            "files_with_pii_hits": sum(1 for t in tr if t["pii_hits"]),
            "timestamp_errors": sum(t["timestamp_errors"] for t in tr),
            "timestamp_issues": dict(sum((Counter(t.get("timestamp_issues", {})) for t in tr), Counter())),
            "overlap_seconds": round(sum(t["overlap_seconds"] or 0 for t in tr), 1),
            "code_switched_segment_pct": dist(t["code_switched_segment_pct"] for t in tr),
        }
    return s


def _flag_kind(flag: str) -> str:
    f = re.sub(r"^ch\d+: ", "", flag)
    for prefix in ("lossy codec", "companded", "band-limited", "clipping", "low SNR", "little speech",
                   "digital silence", "DNSMOS SIG", "DNSMOS BAK", "possible unredacted PII",
                   "no transcript", "[unclear] rate", "repeated audio", "exact duplicate",
                   "transcript timestamp errors", "empty or too short", "silent file"):
        if f.startswith(prefix):
            return prefix
    return re.sub(r"\d+(\.\d+)?", "N", f.split("(")[0]).strip()


def write_outputs(results: list[dict], summary: dict, dedup: dict | None, outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    p = outdir / "results.json"
    p.write_text(json.dumps(_finite({"summary": summary, "dedup": dedup, "files": results}), indent=2,
                            default=_json_default, allow_nan=False))
    paths["json"] = p
    rws = rows(results)
    p = outdir / "results.csv"
    keys = [k for k, _ in FLAT_FIELDS]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rws:
            w.writerow(row)
    paths["csv"] = p
    p = outdir / "report.md"
    p.write_text(markdown(summary, results, dedup), encoding="utf-8")
    paths["md"] = p
    return paths


def _finite(o):
    """Replace inf/nan floats with None so results.json is strict JSON."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _fmt_dist(d: dict | None, unit: str = "", nd: int = 1) -> str:
    if not d:
        return "n/a"
    f = lambda v: f"{v:.{nd}f}{unit}"  # noqa: E731
    return f"median {f(d['median'])} · mean {f(d['mean'])} · p10 {f(d['p10'])} · p90 {f(d['p90'])} (n={d['n']})"


def markdown(s: dict, results: list[dict], dedup: dict | None) -> str:
    m = s["metrics"]
    L = []
    L.append("# Audio quality report (data card draft)\n")
    found = s.get("files_found", s["files"])
    coverage = (f"**{s['files']} of {found} files analysed** (`--limit`)" if s["files"] < found
                else f"**all {found} files**")
    L.append(f"Generated {s['generated_at']} by callqa {s['tools'].get('callqa')}. "
             f"Input: `{s.get('input')}`. Coverage: {coverage}, {s['total_hours']} h"
             + (f"; {s['files_failed']} failed to decode and are excluded from the statistics" if s["files_failed"] else "") + ".\n")
    L.append("> Sections 1, 5 and 6 of a data card (overview, legal, licence) need human input and are left as TODOs.\n")

    L.append("## 2. Audio format\n")
    L.append(f"- Codecs: {_counts(s['codecs'])}")
    L.append(f"- Bit rates (kbps): {_counts(s['bit_rates_kbps'])}")
    L.append(f"- Sample rates (as written in the file): {_counts(s['sample_rates'])}")
    L.append(f"- Channel layout: {_counts({('mono' if k == '1' else 'stereo / dual-channel' if k == '2' else k + ' ch'): v for k, v in s['channel_layouts'].items()})}")
    L.append(f"- Effective bandwidth: {_fmt_dist(m.get('effective_bandwidth_hz'), ' Hz', 0)}")
    L.append(f"- Bandwidth class: {_counts(s['band_classes'])}")
    L.append(f"- Band-limited (upsampled or codec low-pass): {s['band_limited_channels']} channel(s)")
    L.append("")
    L.append("Suggested label: " + suggest_label(s) + "\n")

    L.append("## 3. Quality metrics\n")
    L.append("| Metric | Distribution | Method |")
    L.append("|---|---|---|")
    redact = " and transcript redaction ranges" if s.get("exclude_redactions") and s.get("transcripts_given") else ""
    L.append(f"| SNR (dB) | {_fmt_dist(m.get('snr_db'))} | WebRTC VAD (30 ms, aggressiveness {s['vad_aggressiveness']}) speech vs pause power; steady tones{redact} excluded |"
             if s.get("vad") == "webrtc" else
             f"| SNR (dB) | {_fmt_dist(m.get('snr_db'))} | transcript segments = speech; pauses = outside segments and silent to the VAD |")
    if s.get("snr_fallback_channels"):
        L.append(f"| SNR fallback | {s['snr_fallback_channels']} channel(s) | VAD found too few pauses: noise = quietest 20% of frames (lower confidence) |")
    L.append(f"| SNR grade | {_counts(s['snr_grades'])} | poor <10, fair 10-20, good 20-30, excellent >=30 dB |")
    L.append(f"| Clipping rate (%) | {_fmt_dist(m.get('clipping_rate_pct'), '', 4)} | samples in runs of >=3 at full scale |")
    L.append(f"| Near full scale (%) | {_fmt_dist(m.get('near_full_scale_pct'), '', 4)} | samples within 1 dB of full scale (supporting indicator on lossy files) |")
    L.append(f"| Peak level (dBFS) | {_fmt_dist(m.get('peak_dbfs'))} | |")
    L.append(f"| Active speech level (dBFS) | {_fmt_dist(m.get('active_level_dbfs'))} | mean power of speech frames |")
    L.append(f"| Noise floor (dBFS) | {_fmt_dist(m.get('noise_floor_dbfs'))} | mean power of pause frames, top 10% trimmed (fallback channels: quietest 20%) |")
    L.append(f"| Speech ratio | {_fmt_dist(m.get('speech_ratio'), '', 2)} | share of duration classified as speech |")
    L.append(f"| Digital silence (%) | {_fmt_dist(m.get('digital_silence_pct'))} | frames below -90 dBFS |")
    if "dnsmos_sig" in m:
        L.append(f"| DNSMOS SIG (1-5) | {_fmt_dist(m.get('dnsmos_sig'), '', 2)} | Microsoft DNSMOS P.835, 9.01 s windows, {s.get('mos_hop_s', 1.0)} s hop |")
        L.append(f"| DNSMOS BAK (1-5) | {_fmt_dist(m.get('dnsmos_bak'), '', 2)} | |")
        L.append(f"| DNSMOS OVRL (1-5) | {_fmt_dist(m.get('dnsmos_ovrl'), '', 2)} | |")
    else:
        L.append("| DNSMOS | not run | use `--mos` |")
    if len(s.get("per_channel", {})) > 1:
        L.append("\nPer channel:\n")
        for ch, d in s["per_channel"].items():
            L.append(f"- Channel {ch}: SNR {_fmt_dist(d.get('snr_db'))}; SIG {_fmt_dist(d.get('dnsmos_sig'), '', 2)}")
    L.append("")
    nf, snr, bak = m.get("noise_floor_dbfs"), m.get("snr_db"), m.get("dnsmos_bak")
    if nf and snr and nf["median"] < -60 and snr["median"] > 35:
        L.append(f"> **Note on SNR:** pauses are near-silent (median noise floor {nf['median']:.0f} dBFS), which is typical of "
                 "VoIP noise suppression / gating in the phone system. Pause-based SNR then measures how quiet the gaps are, "
                 "not the noise *under* speech, and reads high. "
                 + (f"DNSMOS BAK (median {bak['median']:.2f}/5) is the better guide to background noise during speech." if bak
                    else "Run with `--mos` and use DNSMOS BAK to judge background noise during speech.") + "\n")
    L.append("Caveats: any human voice counts as speech for the VAD, so background talkers inflate SNR "
             "(cross-check with DNSMOS BAK). DNSMOS is trained on 16 kHz audio; narrowband files score lower "
             "on SIG/OVRL by construction, so compare like with like. Lossy codecs smear clipped plateaus.\n")

    if dedup is not None:
        L.append("## Duplicates and repeated audio\n")
        L.append(f"- Exact duplicate files (identical decoded audio): {len(dedup['exact_duplicates'])} group(s)")
        L.append(f"- Repeated segments >= {dedup['min_duration_s']} s shared between files: {len(dedup['matches'])} match(es) "
                 f"across {len(dedup['files_with_repeats'])} file(s), {dedup['repeated_seconds_total']:.0f} s of audio involved")
        L.append("- Typical causes: IVR prompts, hold music, re-delivered calls. Review before counting billable hours; "
                 "remove identical recordings, keep scripted-but-live speech (different voices each time).")
        if dedup["matches"]:
            L.append("\n| File A | Span A (s) | File B | Span B (s) | Duration (s) | BER |")
            L.append("|---|---|---|---|---|---|")
            for mt in sorted(dedup["matches"], key=lambda x: -x["duration_s"])[:25]:
                L.append(f"| {mt['file_a']} | {mt['start_a']}-{mt['end_a']} | {mt['file_b']} | {mt['start_b']}-{mt['end_b']} | {mt['duration_s']} | {mt['ber']} |")
            if len(dedup["matches"]) > 25:
                L.append(f"\n({len(dedup['matches']) - 25} more in results.json)")
        L.append("")

    t = s.get("transcripts")
    if t:
        L.append("## 4. Annotation (transcripts)\n")
        L.append(f"- Files with transcript: {t['files_with_transcript']} (missing: {t['files_missing_transcript']})")
        L.append(f"- Segments: {t['segments']}, words: {t['words']}")
        L.append(f"- Speaker labels: {_counts(t['speaker_labels'])}")
        L.append(f"- Script: {_counts(t['scripts'])}; code-switched segments per file: {_fmt_dist(t['code_switched_segment_pct'], '%')}")
        L.append(f"- [unclear]-type tags: {t['unclear_total']} ({t['unclear_per_100_words']} per 100 words)")
        L.append(f"- Redaction tags: {_counts(t['redaction_tags'])}; redacted audio: {t['redacted_audio_seconds']} s")
        L.append(f"- **Possible unredacted PII (pattern scan): {t['pii_hits']} hit(s) in {t['files_with_pii_hits']} file(s)** - review each in results.json")
        ti = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in t.get("timestamp_issues", {}).items() if v) or "none"
        L.append(f"- Timestamp issues: {ti}; cross-speaker overlap in timestamps: {t['overlap_seconds']} s")
        if "vad_covers_transcript" in m:
            L.append(f"- Cross-check: transcript speech also detected by VAD: {_fmt_dist(m['vad_covers_transcript'], '', 2)}")
        if "redactions_detected_as_tone" in m:
            L.append(f"- Cross-check: redacted ranges detected as tones in audio: {_fmt_dist(m['redactions_detected_as_tone'], '', 2)}")
        L.append("- Transcript accuracy (WER/IAA): not measurable without a second, blind transcription. "
                 "Use `callqa iaa` on a random sample.\n")

    L.append("## Flags\n")
    L.append(f"{s['files_with_flags']} of {s['files']} files have at least one flag.\n")
    if s["flag_counts"]:
        L.append("| Flag | Files |")
        L.append("|---|---|")
        for k, v in sorted(s["flag_counts"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {k} | {v} |")
        L.append("")
    worst = [r for r in results if r.get("error") or any(not f.startswith(("lossy codec", "companded")) for f in r.get("flags", []))]
    if worst:
        L.append("Files needing review (excluding codec-only flags):\n")
        for r in worst[:60]:
            msg = f"ERROR {r['error']}" if r.get("error") else "; ".join(f for f in r["flags"] if not f.startswith(("lossy codec", "companded")))
            L.append(f"- `{r['file']}`: {msg}")
        if len(worst) > 60:
            L.append(f"- ... {len(worst) - 60} more in results.csv")
        L.append("")

    L.append("## Methodology and tools\n")
    L.append(f"- Tools: {', '.join(f'{k} {v}' for k, v in s['tools'].items())}")
    L.append(f"- Thresholds: {', '.join(f'{k}={v}' for k, v in s['thresholds'].items())}")
    L.append("- Effective bandwidth: highest frequency where the long-term spectrum (louder half of 32 ms frames) "
             "is within 50 dB of its 100 Hz-4 kHz peak; band-limited if that is <85% of Nyquist and the band above it sits >=30 dB below the octave beneath the edge.")
    L.append("- Reproduce: `" + s.get("command", "callqa scan ...") + "`\n")
    L.append("## TODO (human input)\n")
    L.append("- 1. Overview: domain, languages/accents, speaker counts, date range, region")
    L.append("- 5. Legal: consent wording + dates (customers AND agents; AI training + third-party sharing), "
             "redaction scope, 'PII-redacted / pseudonymized' (not 'anonymized'), provenance")
    L.append("- 6. Licence: exclusive/non-exclusive, term, permitted use, acceptance criteria, evaluation licence for samples")
    return "\n".join(L) + "\n"


def _counts(d: dict) -> str:
    if not d:
        return "n/a"
    return ", ".join(f"{k}: {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


def suggest_label(s: dict) -> str:
    codecs = ", ".join(s["codecs"]) or "?"
    rates = ", ".join(f"{int(r) / 1000:g} kHz" for r in s["sample_rates"])
    bw = s["metrics"].get("effective_bandwidth_hz")
    bw_txt = f"effective bandwidth ~{bw['median']:.0f} Hz" if bw else "bandwidth unknown"
    cls = max(s["band_classes"], key=s["band_classes"].get) if s["band_classes"] else "?"
    layout = ", ".join("mono" if k == "1" else "dual-channel" if k == "2" else f"{k}-channel" for k in s["channel_layouts"])
    rates_kbps = ", ".join(f"{k} kbps" for k in s["bit_rates_kbps"] if k != "0")
    n = sum(s["channel_layouts"].values()) if s["channel_layouts"] else 0
    up = (f" - {s['band_limited_channels']} channel(s) band-limited below the file's limit (upsampled or codec low-pass)"
          if s["band_limited_channels"] else "")
    return f"**{cls.capitalize()} {codecs}{' ' + rates_kbps if rates_kbps else ''}, {rates}, {layout} ({bw_txt}){up}.**"
