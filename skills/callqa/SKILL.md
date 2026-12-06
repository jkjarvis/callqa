---
name: callqa
description: Evaluate the quality of call-centre or conversational speech audio datasets (format, effective bandwidth / upsampling, clipping, SNR, DNSMOS, duplicates, transcript QA and PII leaks, WER/IAA) with the local `callqa` CLI, and explain the results in buyer-ready terms. Use when asked to evaluate, audit, QA or describe an audio sample or delivery, write a data card's quality section, compare transcripts, or check for upsampled, clipped, duplicated or unredacted audio.
---

# callqa: speech dataset quality checks

All analysis runs locally. Never upload, publish or paste customer audio, transcripts or
per-file excerpts anywhere; summarise with aggregate numbers unless the user asks otherwise.

## 1. Check the tool

```bash
callqa doctor            # ffmpeg, webrtcvad, onnxruntime, matplotlib, DNSMOS model
```

If `callqa` is missing: `pipx install "callqa[all] @ git+https://github.com/jkjarvis/callqa"`
(or `pip install` the same spec into a venv). ffmpeg must be on PATH.

## 2. Run the right command

| Goal | Command |
|---|---|
| Whole delivery (default) | `callqa scan AUDIO_DIR -t TRANSCRIPTS_DIR --mos -o OUT_DIR` |
| Quick look | `callqa scan AUDIO_DIR --limit 10 --no-dedup -o OUT_DIR` |
| One file in detail | `callqa inspect FILE -t TRANSCRIPTS_DIR --mos` |
| See bandwidth / upsampling | `callqa spectrogram FILE -o file.png` (then view the PNG) |
| Duplicates only | `callqa dedup AUDIO_DIR` |
| Transcript QA / PII only | `callqa transcripts TRANSCRIPTS_DIR` |
| Transcript accuracy | `callqa wer REF HYP` or `callqa iaa PASS_A_DIR PASS_B_DIR` |

Write OUT_DIR somewhere private (never inside a git repo that could be pushed).
`scan` writes `report.md` (data-card draft), `results.csv` (one row per file/channel),
`results.json` (everything, including dedup matches and PII hits).

## 3. Read the results correctly

- **Sample rate vs effective bandwidth.** The file's rate is what it *could* hold (half of it);
  effective bandwidth is what it *does* hold. `band_limited` + `likely_source_rate` means it
  was upsampled (or a codec low-passed it). Lost bandwidth cannot be recovered.
  Narrowband (~4 kHz) audio is not TTS material.
- **SNR is a loudness ratio** (speech frames vs pause frames). Volume changes do not change it.
  Background voices count as speech and inflate it. If pauses are near-silent (noise floor
  below about -60 dBFS) the phone system is gating/suppressing noise and SNR reads high; use
  DNSMOS **BAK** for background noise during speech. The report adds this note automatically.
- **Clipping** = runs of >= 3 samples stuck at full scale. Lossy codecs smear the flat tops, so
  also look at `near_full_scale_pct`. Clipping is irreversible.
- **DNSMOS**: SIG = distortion of the speech itself (packet loss, codec artifacts), BAK =
  background intrusiveness, OVRL = overall. Narrowband audio scores lower on SIG/OVRL by
  construction; compare like with like.
- **Repeated audio** = identical audio shared between files (hold music, IVR prompts,
  re-delivered calls). Redaction beeps are excluded. Remove repeats from billable hours;
  keep scripted-but-live speech.
- **Transcripts**: PII hits are pattern matches, not proof. Review each hit before
  reporting it. Timestamp issues (out of order, end before start, zero length) break
  segmentation for buyers. WER needs a blind second pass (`callqa iaa`).

## 4. Report to the user

Lead with the one-line label from `report.md` ("Suggested label"), then a short table:
format, effective bandwidth, SNR (median / p10) with the gating caveat if present,
DNSMOS SIG/BAK, clipping, repeats, transcript issues, PII hits. Then name the files that
need action and why. State the method (tool and version, VAD, thresholds, coverage), because
buyers re-measure. Point out what the numbers cannot tell: consent, provenance and licence
(data card sections 1, 5 and 6) need human input.
