# callqa

Quality checks for **call-centre and conversational speech datasets**, the way a buyer's
engineers will check them. Point it at a folder of recordings (and, optionally, their
transcripts) and get a per-file table, a JSON dump, and a **data-card draft** covering
format, effective bandwidth, clipping, SNR, DNSMOS, duplicate audio and transcript QA.

Everything runs locally. Audio never leaves your machine. The only network access is a
one-time download of Microsoft's DNSMOS model (1.2 MB) when you first use `--mos`.

```text
$ callqa scan audio/ -t transcripts/ --mos -o report/
Scanning 8 file(s) from audio with 4 worker(s) · DNSMOS on · duplicate check on
analysing ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8/8 0:00:03
                   8 files · 0.069 h
┏━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃ Metric                   ┃ Median ┃    p10 ┃    p90 ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│ Effective bandwidth (Hz) │   4000 │   3749 │   4675 │
│ SNR (dB)                 │   35.6 │   12.5 │   43.0 │
│ Speech ratio             │   0.83 │   0.42 │   0.89 │
│ Clipping (% samples)     │ 0.0000 │ 0.0000 │ 0.4040 │
│ DNSMOS SIG               │   3.44 │   2.96 │   3.47 │
│ DNSMOS BAK               │   3.17 │   2.37 │   3.82 │
└──────────────────────────┴────────┴────────┴────────┘
Format: PCM 16-bit (8) · 16000 Hz (1), 8000 Hz (6), 44100 Hz (1) · mono (7), 2 ch (1)
SNR grades: excellent 7, fair 1, poor 1
Duplicates: 0 exact group(s); 1 repeated segment(s) across 2 file(s)
Transcripts: 8 found, 633 words, 1 possible PII hit(s) in 1 file(s)
Flags: repeated audio (2), clipping (1), DNSMOS SIG (1), possible unredacted PII (1),
low SNR (1), DNSMOS BAK (1), band-limited (1)
```

```text
$ callqa inspect audio/upsampled_call.wav -t transcripts/
╭─────────── upsampled_call.wav · format ───────────╮
│ Codec        PCM 16-bit @ 706 kbps  (lossless)    │
│ Sample rate  44100 Hz  -> can hold up to 22050 Hz │
╰───────────────────────────────────────────────────╯
╭──────────────────────────────── quality ─────────────────────────────────╮
│ Effective bandwidth  3747 Hz (narrowband) - band-limited: empty band      │
│                      above the edge (51.0 dB down), likely upsampled      │
│                      from ~8000 Hz                                        │
│ SNR                  35.6 dB (excellent)                                  │
│ ...                                                                       │
Flags
  • band-limited: content stops at ~3747 Hz in a 44100 Hz file (upsampled from ~8000 Hz,
    or a codec low-pass)
```

(Output from the synthetic demo set; see "Try it" below.)


## Install

Requirements: Python 3.9+ and **ffmpeg** (`brew install ffmpeg` / `sudo apt install ffmpeg`).

```bash
# recommended: isolated CLI install
pipx install "callqa[all] @ git+https://github.com/jkjarvis/callqa"

# or into a virtualenv
pip install "callqa[all] @ git+https://github.com/jkjarvis/callqa"

callqa doctor        # checks ffmpeg, optional extras and the DNSMOS model
```

Extras: `[mos]` adds DNSMOS (onnxruntime), `[plot]` adds spectrogram images (matplotlib),
`[all]` installs both. The core install (format, bandwidth, clipping, SNR, dedup,
transcripts, WER) needs only numpy, scipy, rich and webrtcvad.

## Try it

```bash
python scripts/make_demo_data.py demo          # 8 synthetic calls with planted problems
callqa scan demo/audio -t demo/transcripts --mos -o demo/report
open demo/report/report.md                     # or any Markdown viewer
```

The demo set contains a clean 16 kHz call, a noisy call, an 8 kHz call saved as 44.1 kHz,
a clipped call, two calls sharing the same hold music, a dual-channel (stereo) call, and a
transcript with an unredacted phone number. callqa should flag each of them. It uses macOS
`say` for voices and falls back to a synthetic voice elsewhere.

## Commands

| Command | What it does |
|---|---|
| `callqa scan DIR [-t TRANSCRIPTS] [--mos] [-o OUT]` | Analyse a whole folder. Writes `report.md`, `results.csv`, `results.json`. |
| `callqa inspect FILE [-t TRANSCRIPTS] [--mos]` | Detailed, explained report for one file. |
| `callqa spectrogram FILE [-o out.png] [--start S --seconds N]` | Spectrogram + long-term spectrum with the measured bandwidth edge. |
| `callqa dedup DIR` | Exact duplicates and audio repeated across files (hold music, IVR prompts). |
| `callqa transcripts DIR` | Transcript QA only: PII scan, tags, scripts, timestamp issues. |
| `callqa wer REF HYP` | Word error rate with S/D/I and a coloured alignment. `--text` for literal strings. |
| `callqa iaa DIR_A DIR_B` | Inter-annotator agreement: WER of a blind second pass against the first. |
| `callqa models download` | Fetch the DNSMOS model ahead of time. |
| `callqa doctor` | Check dependencies. |

Useful options for `scan`:

- `--limit 10`: quick look at the first 10 files.
- `-j N`: worker processes (default: CPUs - 1).
- `--no-dedup`: skip duplicate detection. `--min-repeat 2`: minimum repeated length in seconds.
- `--mos-hop 3`: DNSMOS window hop. Default 3 s. `1` is Microsoft's reference hop and is
  about 3x slower; on calls of several minutes, scores differed by <=0.01. Clips too short
  for 10 windows automatically use 1 s.
- `--vad transcript`: use transcript timestamps as the speech mask (pauses must also be
  silent to the VAD, so untranscribed hold music is not counted as noise).
- `--th-snr-poor-db 10`, `--th-clipping-pct 0.1`, `--th-sig-min 2.5`, ...: flag thresholds.
- `--json` (on `inspect`, `dedup`, `transcripts`, `wer`, `iaa`): machine-readable output on
  stdout. Progress goes to stderr, so it pipes cleanly.

Exit codes: `0` OK, `1` error in an analysed file (inspect) or failed check (doctor),
`2` usage problem (missing ffmpeg, no files, bad path).

## What each metric means

| Metric | Meaning | How it is measured |
|---|---|---|
| **Codec / bit rate / bit depth** | What the file *is* | `ffprobe`. Lossy codecs (MP3, G.729, Opus...) have already thrown detail away; converting them to WAV does not bring it back. |
| **Sample rate** | Highest frequency the file *could* hold (half the rate) | `ffprobe` |
| **Effective bandwidth** | Highest frequency it *does* hold | Long-term spectrum over the louder half of 32 ms frames (steady tones excluded). Edge = highest frequency within 50 dB of the 100 Hz-4 kHz peak. |
| **Band-limited / upsampled** | Content stops well below the file's limit: upsampled from a lower rate, or codec low-pass | Edge < 85% of Nyquist **and** the band above sits >= 30 dB below the octave beneath the edge. Reports the likely source rate (8, 16 kHz...). |
| **Band class** | narrowband <= 4.5 kHz (phone), wideband <= 8.5 kHz (HD Voice), super-wideband <= 16.5 kHz, fullband | From effective bandwidth |
| **Clipping rate** | Share of samples stuck at full scale in runs of >= 3 (flat tops). Single peaks don't count. | Full scale follows the codec (G.711 μ-law/A-law decode below int16 full scale). Flat tops at the file's own peak count as clipping when that peak is within 1 dB of full scale; lower plateaus (clipped, then turned down) are reported separately. `near_full_scale_pct` helps on lossy files, which smear flat tops. |
| **SNR** | Loudness ratio of speech to background: 10·log10((P_speech+noise - P_noise) / P_noise) | WebRTC VAD on 30 ms frames splits speech from pauses; redaction tones and digital silence are excluded; noise = pause frames with the top 10% trimmed. If the VAD finds almost no pauses (loud noise), noise = quietest 20% of frames, marked lower confidence. Turning the volume up does not change SNR. |
| **Speech ratio, digital silence, tones** | Share of the call that is speech, true-zero audio (mute, dead air), and steady beeps | VAD; frames < -90 dBFS; single-sinusoid detector (>= 93% of energy in +/-2 bins, >= 90 ms, stable pitch) |
| **DNSMOS SIG / BAK / OVRL** | Predicted listener scores 1-5: speech distortion / background intrusiveness / overall | Microsoft DNSMOS P.835 (`sig_bak_ovr.onnx`), 16 kHz, 9.01 s windows, reference calibration polynomials. Model SHA-256 is pinned. |
| **Repeated audio** | Identical audio shared between files (hold music, IVR prompts, re-delivered calls) | 32-bit acoustic fingerprints (256 ms frames, 32 ms hop, 300-3400 Hz), Shazam-style offset voting, verified by bit error rate. Redaction beeps are excluded. Also exact duplicates by decoded-PCM hash. |
| **Transcript QA** | Speakers, talk share, words, `[unclear]` rate, redaction tags, script mix (Latin / Devanagari / code-switched), timestamp issues, cross-speaker overlap | Parses the transcript formats below |
| **PII scan** | Things that look unredacted: phone numbers (incl. Indian mobiles), Luhn-valid card numbers, Aadhaar-like and PAN-like IDs, emails, URLs, long digit runs, 6+ spelled-out digits (English and Hindi) | Regex. Matches are leads to review, not proof. |
| **Cross-checks** | Share of transcript speech the VAD also hears; share of redacted ranges detected as tones | Independent agreement between audio and transcript |
| **WER / IAA** | (S + D + I) / reference words. Can exceed 100%. | Levenshtein alignment on normalised words (case, punctuation and `[TAGS]` ignored). Corpus WER = total errors / total reference words. |

## Reading the report

`report.md` follows the data-card layout: **2. Audio format** (with a suggested one-line
label), **3. Quality metrics** (median / mean / p10 / p90 for every metric, with the
method), **Duplicates**, **4. Annotation**, **Flags** (with the files needing review), and
**Methodology** (tool versions, thresholds, the exact command to reproduce). Sections 1,
5 and 6 (overview, legal, licence) need human input and are left as TODOs.

Things to keep in mind when quoting numbers to a buyer:

- **Report distributions, not just averages.** A batch averaging 22 dB SNR can be half 35 dB
  and half 9 dB. The report always shows median, p10 and p90.
- **Near-silent pauses.** Many phone systems suppress or gate noise between words. Then the
  pauses are almost silent and pause-based SNR reads very high (40-50 dB) even when there is
  noise under the speech. The report detects this and adds a note. Use DNSMOS BAK for
  background noise during speech.
- **Babble inflates SNR.** Any human voice counts as speech to a VAD, so background talkers,
  TV or a busy call floor raise the SNR number. Cross-check with DNSMOS BAK.
- **DNSMOS on narrowband.** DNSMOS was trained on 16 kHz audio. 8 kHz calls are upsampled
  before scoring and score lower on SIG/OVRL because their high frequencies are missing.
  Compare narrowband with narrowband.
- **State the method.** Buyers re-measure. Quote the tool and version, VAD settings and
  coverage (`report.md` → Methodology).

## Transcript formats

Transcripts are matched to audio by file stem (`call42.mp3` ↔ `call42.json` / `call42.txt`),
looked up in `-t DIR` and then next to the audio.

```jsonc
// JSON (preferred)
{
  "duration_sec": 302.5,                    // optional
  "segments": [
    {"start": 0.0, "end": 2.3, "speaker": "Agent", "text": "Hello, thank you for calling [ORG_NAME]."},
    {"start": 2.4, "end": 5.1, "speaker": "Customer", "text": "मेरा card block हो गया है"}
  ],
  "redacted_audio_segments": [{"start": 8.7, "end": 10.5}]   // optional: excluded from SNR, checked against detected tones
}
```

Also accepted: a bare list of segments; text files with one `[  12.3] Speaker: text` line
per segment (start times only); plain text (text checks only). Tags like `[PERSON_NAME]`
are counted as redactions; `[unclear]`, `[inaudible]`, `[unintelligible]` and `[crosstalk]`
are counted as unclear.

## Accuracy and validation

The tests (`pytest`, 111 tests) use signals with known ground truth:

- **WER**: textbook examples (including WER > 100%) and 30 randomised comparisons against
  [jiwer](https://github.com/jitsi/jiwer) (identical WER and edit counts).
- **Bandwidth**: 8 kHz and 16 kHz content upsampled with ffmpeg to 44.1/48 kHz is flagged
  with the right source rate; native-rate and full-band audio is not; loud redaction tones
  don't fake a band limit.
- **Clipping**: hard-clipped sine matches the theoretical clipped fraction; single peaks at
  full scale are not counted; clip-then-attenuate is caught as a peak plateau.
- **SNR**: exact to within 0.7 dB with an oracle speech mask at 0-40 dB; invariant to
  volume; digital silence is ignored.
- **Tones, dedup, PII, transcripts, CLI**: synthetic beeps, shared prompts at known offsets,
  unrelated calls (no false matches), identical redaction beeps (not duplicates), and
  PII positives / negatives.

`scripts/validate_snr.py` checks SNR with **real speech** (macOS `say`, or your own clean
recording via `--speech`) mixed with white, pink and babble noise at known SNRs, as PCM,
G.711 μ-law and 32 kbps MP3:

| | Result |
|---|---|
| Mean absolute error, 18 mixtures | **1.5 dB** |
| True SNR >= 10 dB | within **2.2 dB** for all noise types and codecs |
| Worst case | babble at 0 dB: reads 5.4 dB (babble is speech to a VAD) |

On a real 8 kHz call-centre sample (75 calls, 8.3 h), results were cross-checked against
independent evidence:
- VAD speech agreed with the transcript timestamps (median 97% of transcript speech detected).
- Detected tones matched the supplier's redaction ranges (median 100%).
- SNR from the WebRTC VAD and from transcript timestamps agreed within 0.9 dB on average,
  and a third, VAD-free estimator gave the same median noise floor.
- Flagged repeats were confirmed by eye on spectrograms (identical hold music).

Checking against real data also found bugs that synthetic tests missed: redaction beeps
matched as duplicates, and tones skewed the bandwidth. Both are fixed and covered by
regression tests.

A separate, independent code review (reproducing each suspected bug on synthetic files)
found 17 more issues. Each was fixed and given a regression test in
`tests/test_review_regressions.py`. A second pass by the same reviewer confirmed the
fixes and caught four small follow-on issues, which are also fixed and tested. The most serious were:
- an empty file hung `--mos`;
- clipping was never flagged on G.711 files;
- same-named files in different folders collided in duplicate detection;
- transcript cross-checks were wrong on dual-channel files.

## Known limitations

- SNR from a VAD can't separate the target speaker from background talkers. Use DNSMOS
  BAK alongside it.
- Clipping detection on heavily compressed audio is approximate (flat tops get smeared).
- The PII scan is pattern-based: it misses names and addresses spoken in free text, and
  digits split across segments.
- Duplicate detection is all-against-all in memory. It is fine for thousands of hours of
  narrowband audio, but very large corpora should be checked in batches.
- WER can't be computed without a second, independent transcript. `callqa iaa` gives you
  the number once you have one.
- Dual-channel files: transcripts don't say which speaker is on which channel, so per-channel
  transcript cross-checks and `--vad transcript` are skipped for them. Redaction ranges still
  apply to both channels.
- DNSMOS needs at least 1 s of audio. Shorter files get no score (noted in the results).

## Use with Claude Code

`skills/callqa/SKILL.md` is a Claude Code skill that runs these tools and explains the
results. Install it with:

```bash
mkdir -p ~/.claude/skills && cp -r skills/callqa ~/.claude/skills/
```

## Development

```bash
git clone https://github.com/jkjarvis/callqa && cd callqa
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
callqa models download      # enables the DNSMOS test
pytest -q
python scripts/validate_snr.py
```

## Licence

MIT. DNSMOS model © Microsoft, CC BY 4.0, downloaded from
[microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge) at first use and not
redistributed here.
