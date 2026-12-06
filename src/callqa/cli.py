"""callqa command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .analyze import Options, Thresholds, analyse_file, tool_versions
from .audio import AUDIO_EXTENSIONS, ToolMissing, decode, probe, require_ffmpeg

console = Console()
err = Console(stderr=True)


# ------------------------------------------------------------------ helpers
def _audio_files(root: Path, recursive: bool) -> list[Path]:
    if root.is_file():
        return [root]
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith("."))


def _options(a) -> Options:
    th = Thresholds()
    for k in asdict(th):
        v = getattr(a, f"th_{k}", None)
        if v is not None:
            setattr(th, k, v)
    return Options(
        transcripts_dir=a.transcripts,
        vad=a.vad,
        vad_aggressiveness=a.vad_aggressiveness,
        mos=a.mos,
        mos_hop_s=a.mos_hop,
        exclude_redactions=not a.keep_redactions,
        thresholds=th,
    )


def _prepare_mos(opts: Options) -> None:
    if not opts.mos:
        return
    from .mos import MosUnavailable, ensure_model, model_path

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        err.print("[red]DNSMOS needs onnxruntime:[/] pip install 'callqa[mos]'")
        sys.exit(2)
    if not model_path().exists():
        console.print("Downloading DNSMOS model (1.2 MB, Microsoft, CC BY 4.0)...")
    try:
        ensure_model()
    except MosUnavailable as e:
        err.print(f"[red]{e}[/]")
        sys.exit(2)


def _fmt(v, nd=1, unit=""):
    if v is None:
        return "-"
    return f"{v:.{nd}f}{unit}"


def _grade_style(g: str) -> str:
    return {"poor": "red", "fair": "yellow", "good": "green", "excellent": "bold green"}.get(g, "dim")


# ------------------------------------------------------------------ inspect
def cmd_inspect(a) -> int:
    opts = _options(a)
    _prepare_mos(opts)
    with err.status(f"Analysing {Path(a.file).name}..."):
        r = analyse_file(a.file, opts)
    if a.json:
        console.print_json(json.dumps(r, default=str))
        return 1 if r.get("error") else 0
    if r.get("error"):
        err.print(f"[red]Error:[/] {r['error']}")
        return 1
    f = r["format"]
    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    t.add_row("Codec", f"{f['codec_label']}" + (f" @ {round(f['bit_rate'] / 1000)} kbps" if f.get("bit_rate") else "")
              + ("  [green](lossless)[/]" if f["lossless"] else "  [yellow](lossy: detail already discarded)[/]" if not f["companded"] else "  [yellow](companded 8-bit)[/]"))
    t.add_row("Sample rate", f"{f['sample_rate']} Hz  -> can hold up to {f['sample_rate'] // 2} Hz")
    t.add_row("Bit depth", str(f["bits_per_sample"]) if f["bits_per_sample"] else "n/a for lossy codecs")
    t.add_row("Channels", "mono" if f["channels"] == 1 else f"{f['channels']} (dual-channel: per-speaker tracks)" if f["channels"] == 2 else str(f["channels"]))
    t.add_row("Duration", f"{f['duration_s']:.1f} s")
    console.print(Panel(t, title=f"[bold]{r['file']}[/] · format", expand=False))

    for ch in r["channels"]:
        bw, c, sp = ch["bandwidth"], ch["clipping"], ch["speech"]
        g = Table.grid(padding=(0, 2))
        g.add_column(style="bold")
        g.add_column()
        bw_note = ((f"[red]band-limited[/]: empty band above the edge ({bw['ceiling_depth_db']} dB down)"
                   + (f", likely upsampled from ~{bw['likely_source_rate']} Hz" if bw["likely_source_rate"] else ", codec low-pass or narrow channel"))
                   if bw["band_limited"] else "no hard ceiling below Nyquist")
        g.add_row("Effective bandwidth", f"{_fmt(bw['effective_hz'], 0, ' Hz')} ({bw['band_class']}) - {bw_note}")
        g.add_row("SNR", f"[{_grade_style(ch['snr_grade'])}]{_fmt(sp['snr_db'], 1, ' dB')} ({ch['snr_grade']})[/]"
                  + (f"  [dim]{sp['snr_note']}[/]" if sp["snr_note"] != "ok" else ""))
        g.add_row("Levels", f"speech {_fmt(sp['active_level_dbfs'], 1, ' dBFS')}, noise floor {_fmt(sp['noise_floor_dbfs'], 1, ' dBFS')}")
        g.add_row("Speech", f"{sp['speech_ratio'] * 100:.0f}% of duration ({sp['speech_seconds']:.0f} s); "
                  f"digital silence {sp['digital_silence_pct']:.1f}%; tones/beeps {sp['tone_seconds']:.1f} s")
        g.add_row("Clipping", f"{c['clipping_rate_pct']:.4f}% of samples in flat-top runs ({c['clip_events']} events); "
                  f"peak {_fmt(c['peak_dbfs'], 1, ' dBFS')}; within 1 dB of full scale {c['near_full_scale_pct']:.3f}%")
        if ch.get("dnsmos"):
            m = ch["dnsmos"]
            g.add_row("DNSMOS", f"SIG {m['sig']:.2f} (speech distortion) · BAK {m['bak']:.2f} (background) · "
                      f"OVRL {m['ovrl']:.2f}  [dim]{m['windows']} windows[/]")
        if ch.get("vad_vs_transcript"):
            v = ch["vad_vs_transcript"]
            g.add_row("VAD vs transcript", f"{_fmt(v['transcript_speech_covered_by_vad'], 2)} of transcript speech detected; "
                      f"{_fmt(v['vad_speech_inside_transcript'], 2)} of detected speech is inside transcript segments")
        if ch.get("tones_vs_redactions"):
            v = ch["tones_vs_redactions"]
            g.add_row("Redaction tones", f"{_fmt(v['redacted_detected_as_tone'], 2)} of {v['redacted_seconds']} s redacted audio detected as tone")
        title = f"channel {ch['channel']}" if len(r["channels"]) > 1 else "quality"
        console.print(Panel(g, title=title, expand=False))

    tr = r.get("transcript")
    if tr:
        g = Table.grid(padding=(0, 2))
        g.add_column(style="bold")
        g.add_column()
        g.add_row("Segments / words", f"{tr['segments']} / {tr['words']}")
        g.add_row("Speakers", ", ".join(f"{k} {v}" for k, v in tr["speakers"].items()))
        if tr["talk_share"]:
            g.add_row("Talk share", ", ".join(f"{k} {v * 100:.0f}%" for k, v in tr["talk_share"].items()))
        g.add_row("Script", f"{tr['script']} (Devanagari {tr['devanagari_char_share'] * 100:.0f}%), "
                  f"code-switched segments {tr['code_switched_segment_pct']:.0f}%")
        g.add_row(escape("[unclear]"), f"{tr['unclear_count']} ({tr['unclear_per_100_words']} per 100 words)")
        g.add_row("Redaction tags", ", ".join(f"{k} {v}" for k, v in tr["redaction_tags"].items()) or "none")
        ti = {k: v for k, v in tr.get("timestamp_issues", {}).items() if v}
        g.add_row("Timestamps", "[green]consistent[/]" if not ti else "[yellow]" + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in ti.items()) + "[/]")
        pii = tr["pii_hits"]
        g.add_row("PII scan", "[green]no patterns found[/]" if not pii else
                  "[red]" + "; ".join(escape(f"{h['type']}: '{h['match']}'") for h in pii[:5]) + ("..." if len(pii) > 5 else "") + "[/]")
        console.print(Panel(g, title="transcript", expand=False))
    elif "transcript" in r:
        console.print("[yellow]No transcript found for this file.[/]")

    if r["flags"]:
        console.print("[bold]Flags[/]")
        for fl in r["flags"]:
            console.print(f"  [yellow]•[/] {escape(fl)}")
    else:
        console.print("[green]No flags.[/]")
    return 0


# --------------------------------------------------------------------- scan
def _worker_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _rel(f: Path, root: Path) -> str:
    """Report name for a file: path relative to the scanned folder."""
    try:
        return str(f.relative_to(root)) if root.is_dir() else f.name
    except ValueError:
        return f.name


def _analyse_with_fp(path: str, opts: Options, want_fp: bool, name: str | None = None):
    r = analyse_file(path, opts, name)
    fp = None
    if want_fp and not r.get("error"):
        from .dedup import fingerprint

        info = r["format"]
        x = decode(path, max(1, info["channels"]))
        fp = fingerprint(x.mean(axis=1), info["sample_rate"])
    return r, fp


def cmd_scan(a) -> int:
    root = Path(a.path)
    files = _audio_files(root, a.recursive)
    if not files:
        err.print(f"[red]No audio files found in {root}[/] (extensions: {', '.join(sorted(AUDIO_EXTENSIONS))})")
        return 2
    files_found = len(files)
    if a.limit:
        files = files[: a.limit]
    opts = _options(a)
    if opts.transcripts_dir and not Path(opts.transcripts_dir).is_dir():
        err.print(f"[red]Transcripts folder not found:[/] {opts.transcripts_dir}")
        return 2
    _prepare_mos(opts)
    outdir = Path(a.out)
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    want_fp = not a.no_dedup
    console.print(f"Scanning [bold]{len(files)}[/] file(s) from {root} with {workers} worker(s)"
                  + (" · DNSMOS on" if opts.mos else "") + (" · duplicate check on" if want_fp else ""))
    results, prints = [], {}
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=console, transient=False) as prog:
        task = prog.add_task("analysing", total=len(files))
        if workers == 1:
            for f in files:
                r, fp = _analyse_with_fp(str(f), opts, want_fp, _rel(f, root))
                results.append(r)
                if fp is not None:
                    prints[r["file"]] = fp
                prog.advance(task)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
                futs = {ex.submit(_analyse_with_fp, str(f), opts, want_fp, _rel(f, root)): f for f in files}
                for fut in as_completed(futs):
                    r, fp = fut.result()
                    results.append(r)
                    if fp is not None:
                        prints[r["file"]] = fp
                    prog.advance(task)
    results.sort(key=lambda r: r["file"])

    dedup = None
    if want_fp and len(prints) > 1:
        from .dedup import find_repeats, repeated_seconds

        with console.status("Checking for duplicates and repeated audio..."):
            exact, matches = find_repeats(prints, min_duration_s=a.min_repeat)
        rep = repeated_seconds(matches)
        dedup = {
            "min_duration_s": a.min_repeat,
            "exact_duplicates": exact,
            "matches": [m.to_dict() for m in matches],
            "files_with_repeats": sorted(rep),
            "repeated_seconds_total": round(sum(rep.values()), 1),
        }
        for r in results:
            if r["file"] in rep:
                r["repeated_audio_s"] = rep[r["file"]]
                r["flags"].append(f"repeated audio: {rep[r['file']]:.1f} s shared with other file(s)")
        for g in exact:
            for r in results:
                if r["file"] in g:
                    r["flags"].append("exact duplicate of " + ", ".join(x for x in g if x != r["file"]))

    from .report import summarize, write_outputs

    meta = {
        "input": str(root),
        "files_found": files_found,
        "transcripts_given": bool(opts.transcripts_dir),
        "tools": tool_versions(),
        "thresholds": asdict(opts.thresholds),
        "vad": opts.vad,
        "vad_aggressiveness": opts.vad_aggressiveness,
        "exclude_redactions": opts.exclude_redactions,
        "mos_hop_s": opts.mos_hop_s,
        "command": "callqa " + " ".join(shlex.quote(x) for x in sys.argv[1:]),
    }
    summary = summarize(results, meta)
    paths = write_outputs(results, summary, dedup, outdir)
    _print_summary(summary, dedup)
    console.print("\n[bold]Reports written:[/]")
    for k, p in paths.items():
        console.print(f"  {k:5} {p}")
    failed = summary["files_failed"]
    if failed:
        err.print(f"[yellow]{failed} file(s) failed to decode - see results.csv[/]")
    return 0


def _print_summary(s: dict, dedup: dict | None) -> None:
    m = s["metrics"]
    t = Table(title=f"{s['files']} files · {s['total_hours']} h", show_header=True, header_style="bold")
    t.add_column("Metric")
    t.add_column("Median", justify="right")
    t.add_column("p10", justify="right")
    t.add_column("p90", justify="right")

    def row(label, key, nd=1):
        d = m.get(key)
        if d:
            t.add_row(label, f"{d['median']:.{nd}f}", f"{d['p10']:.{nd}f}", f"{d['p90']:.{nd}f}")

    row("Effective bandwidth (Hz)", "effective_bandwidth_hz", 0)
    row("SNR (dB)", "snr_db")
    row("Speech ratio", "speech_ratio", 2)
    row("Clipping (% samples)", "clipping_rate_pct", 4)
    row("Peak (dBFS)", "peak_dbfs")
    row("DNSMOS SIG", "dnsmos_sig", 2)
    row("DNSMOS BAK", "dnsmos_bak", 2)
    row("DNSMOS OVRL", "dnsmos_ovrl", 2)
    console.print(t)
    console.print(f"Format: {', '.join(f'{k} ({v})' for k, v in s['codecs'].items())} · "
                  f"{', '.join(f'{k} Hz ({v})' for k, v in s['sample_rates'].items())} · "
                  f"{', '.join(('mono' if k == '1' else k + ' ch') + f' ({v})' for k, v in s['channel_layouts'].items())} · "
                  f"bandwidth class {', '.join(f'{k} ({v})' for k, v in s['band_classes'].items())}")
    console.print(f"SNR grades: {', '.join(f'{k} {v}' for k, v in s['snr_grades'].items())}")
    if dedup is not None:
        console.print(f"Duplicates: {len(dedup['exact_duplicates'])} exact group(s); "
                      f"{len(dedup['matches'])} repeated segment(s) across {len(dedup['files_with_repeats'])} file(s)")
    tr = s.get("transcripts")
    if tr:
        pii = f"[red]{tr['pii_hits']} possible PII hit(s) in {tr['files_with_pii_hits']} file(s)[/]" if tr["pii_hits"] else "[green]no PII patterns found[/]"
        console.print(f"Transcripts: {tr['files_with_transcript']} found, {tr['words']} words, scripts {tr['scripts']}, {pii}")
    if s["flag_counts"]:
        console.print("Flags: " + ", ".join(escape(f"{k} ({v})") for k, v in sorted(s["flag_counts"].items(), key=lambda kv: -kv[1])))


# -------------------------------------------------------------------- dedup
def cmd_dedup(a) -> int:
    from .dedup import find_repeats, fingerprint, repeated_seconds

    root = Path(a.path)
    files = _audio_files(root, a.recursive)
    if len(files) < 2:
        err.print("[red]Need at least two audio files.[/]")
        return 2
    prints = {}
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), console=err, transient=True) as prog:
        task = prog.add_task("fingerprinting", total=len(files))
        for f in files:
            try:
                info = probe(str(f))
                x = decode(str(f), max(1, info.channels))
                prints[_rel(f, root)] = fingerprint(x.mean(axis=1), info.sample_rate)
            except Exception as e:
                err.print(f"[yellow]skip {f.name}: {e}[/]")
            prog.advance(task)
    exact, matches = find_repeats(prints, min_duration_s=a.min_repeat)
    rep = repeated_seconds(matches)
    if a.json:
        console.print_json(json.dumps({"exact_duplicates": exact, "matches": [m.to_dict() for m in matches],
                                       "repeated_seconds": rep}))
        return 0
    console.print(f"Exact duplicate groups: {len(exact)}")
    for g in exact:
        console.print("  " + " = ".join(g))
    t = Table(title=f"Repeated segments >= {a.min_repeat} s", header_style="bold")
    for c in ("File A", "Span A (s)", "File B", "Span B (s)", "Dur (s)", "BER"):
        t.add_column(c)
    for mt in sorted(matches, key=lambda m: -m.duration_s):
        t.add_row(mt.file_a, f"{mt.start_a}-{mt.end_a}", mt.file_b, f"{mt.start_b}-{mt.end_b}", f"{mt.duration_s}", f"{mt.ber}")
    console.print(t if matches else "[green]No repeated segments found.[/]")
    return 0


# ---------------------------------------------------------------------- wer
def _read_text(arg: str, literal: bool) -> str:
    if literal:
        return arg
    p = Path(arg)
    if p.exists():
        from .transcripts import load_transcript, plain_text

        return plain_text(load_transcript(p))
    err.print(f"[red]File not found:[/] {arg} (use --text to pass literal strings)")
    sys.exit(2)


def cmd_wer(a) -> int:
    from .wer import wer

    ref = _read_text(a.reference, a.text)
    hyp = _read_text(a.hypothesis, a.text)
    r = wer(ref, hyp, lowercase=not a.case_sensitive, strip_punct=not a.keep_punct)
    if a.json:
        console.print_json(json.dumps(r.to_dict(include_ops=a.show_alignment)))
        return 0
    console.print(f"[bold]WER {r.wer * 100:.2f}%[/]  = (S {r.substitutions} + D {r.deletions} + I {r.insertions}) / N {r.ref_words}"
                  f"   [dim]hits {r.hits}, hypothesis words {r.hyp_words}[/]")
    if a.show_alignment or (r.ref_words + r.hyp_words) <= 60:
        parts = []
        for op, rw, hw in r.ops:
            if op == "=":
                parts.append(escape(rw))
            elif op == "S":
                parts.append(f"[yellow]{escape(rw)}→{escape(hw)}[/]")
            elif op == "D":
                parts.append(f"[red]\\[-{escape(rw)}][/]")
            else:
                parts.append(f"[cyan]\\[+{escape(hw)}][/]")
        console.print("Alignment: " + " ".join(parts))
        console.print("[dim]yellow = substitution, red \\[-x] = deletion, cyan \\[+x] = insertion[/]")
    return 0


def cmd_iaa(a) -> int:
    from .transcripts import load_transcript, plain_text
    from .wer import corpus_wer, wer

    da, db = Path(a.reference_dir), Path(a.hypothesis_dir)
    ref_files = {p.stem: p for p in sorted(da.iterdir()) if p.suffix in (".json", ".txt")}
    hyp_files = {p.stem: p for p in sorted(db.iterdir()) if p.suffix in (".json", ".txt")}
    # Prefer JSON when both exist for a stem.
    for d, src in ((ref_files, da), (hyp_files, db)):
        for stem in list(d):
            j = src / f"{stem}.json"
            if j.exists():
                d[stem] = j
    common = sorted(set(ref_files) & set(hyp_files))
    if not common:
        err.print("[red]No matching file names between the two folders.[/]")
        return 2
    pairs, rows = [], []
    for stem in common:
        ref = plain_text(load_transcript(ref_files[stem]))
        hyp = plain_text(load_transcript(hyp_files[stem]))
        r = wer(ref, hyp)
        pairs.append((ref, hyp))
        rows.append((stem, r))
    tot = corpus_wer(pairs)
    if a.json:
        console.print_json(json.dumps({"corpus": tot.to_dict(), "files": {s: r.to_dict() for s, r in rows}}))
        return 0
    t = Table(title="Agreement between transcription passes (WER of B against A)", header_style="bold")
    for c in ("File", "WER %", "S", "D", "I", "Ref words"):
        t.add_column(c, justify="right" if c != "File" else "left")
    for stem, r in rows:
        t.add_row(stem, f"{r.wer * 100:.1f}", str(r.substitutions), str(r.deletions), str(r.insertions), str(r.ref_words))
    console.print(t)
    console.print(f"[bold]Corpus WER {tot.wer * 100:.2f}%[/] over {tot.ref_words} reference words "
                  f"(S {tot.substitutions}, D {tot.deletions}, I {tot.insertions}); "
                  f"{len(set(ref_files) - set(hyp_files))} file(s) only in A, {len(set(hyp_files) - set(ref_files))} only in B.")
    console.print("[dim]For a valid estimate, pass B must be transcribed blind (without seeing A) on a random sample.[/]")
    return 0


# -------------------------------------------------------------- transcripts
def cmd_transcripts(a) -> int:
    from .transcripts import load_transcript, qa

    root = Path(a.path)
    files = sorted(p for p in root.iterdir() if p.suffix in (".json", ".txt"))
    stems = {}
    for p in files:
        if p.stem not in stems or p.suffix == ".json":
            stems[p.stem] = p
    if not stems:
        err.print(f"[red]No .json/.txt transcripts in {root}[/]")
        return 2
    out = {}
    for stem, p in sorted(stems.items()):
        out[stem] = qa(load_transcript(p)).to_dict()
    if a.json:
        console.print_json(json.dumps(out, default=str))
        return 0
    t = Table(title=f"Transcript QA · {len(out)} files", header_style="bold")
    for c in ("File", "Segs", "Words", "Speakers", "Script", "Mixed %", "Unclear/100w", "Tags", "PII hits", "TS err"):
        t.add_column(c)
    pii_total = 0
    for stem, q in out.items():
        pii_total += len(q["pii_hits"])
        t.add_row(stem, str(q["segments"]), str(q["words"]), ",".join(q["speakers"]), q["script"],
                  f"{q['code_switched_segment_pct']:.0f}", f"{q['unclear_per_100_words']:.1f}",
                  str(sum(q["redaction_tags"].values())),
                  f"[red]{len(q['pii_hits'])}[/]" if q["pii_hits"] else "0", str(q["timestamp_errors"]))
    console.print(t)
    if pii_total:
        console.print(f"[red]{pii_total} possible PII pattern(s) found.[/] Details:")
        for stem, q in out.items():
            for h in q["pii_hits"]:
                console.print(escape(f"  {stem} @ {h.get('start')}s [{h.get('speaker')}] {h['type']}: '{h['match']}'"))
    return 0


# -------------------------------------------------------------- spectrogram
def cmd_spectrogram(a) -> int:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        err.print("[red]Needs matplotlib:[/] pip install 'callqa[plot]'")
        return 2
    import numpy as np

    from .bandwidth import effective_bandwidth

    info = probe(a.file)
    x = decode(a.file, max(1, info.channels))
    sr = info.sample_rate
    sig = x[:, a.channel] if a.channel < x.shape[1] else x.mean(axis=1)
    if a.seconds:
        sig = sig[int(a.start * sr): int((a.start + a.seconds) * sr)]
    bw = effective_bandwidth(sig, sr, keep_spectrum=True)
    if bw.effective_hz is None or bw.ltas_db is None:
        err.print("[yellow]No usable audio (silent or too short) - nothing to plot.[/]")
        return 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    nfft = 1 << int(np.ceil(np.log2(0.032 * sr)))
    ax1.specgram(sig + 1e-9, NFFT=nfft, Fs=sr, noverlap=nfft // 2, cmap="magma", vmin=-130)
    ax1.axhline(bw.effective_hz, color="cyan", lw=1, ls="--")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("frequency (Hz)")
    ax1.set_title(f"{Path(a.file).name}: brightness = loudness, height = frequency")
    ax2.plot(bw.ltas_db, bw.ltas_freqs, color="black", lw=1)
    ax2.axhline(bw.effective_hz, color="tab:blue", ls="--", label=f"effective {bw.effective_hz:.0f} Hz")
    ax2.axvline(-50, color="grey", ls=":", lw=1)
    ax2.set_xlabel("level vs peak (dB)")
    ax2.set_ylim(0, sr / 2)
    ax2.set_xlim(-120, 5)
    ax2.set_title("long-term spectrum")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = a.out or str(Path(a.file).with_suffix(".spectrogram.png").name)
    fig.savefig(out, dpi=110)
    console.print(f"Saved {out}  (effective bandwidth {bw.effective_hz:.0f} Hz, {bw.band_class}"
                  + (", band-limited" if bw.band_limited else "") + ")")
    return 0


# ------------------------------------------------------------ models/doctor
def cmd_models(a) -> int:
    from .mos import MosUnavailable, ensure_model

    try:
        p = ensure_model()
    except MosUnavailable as e:
        err.print(f"[red]{e}[/]")
        return 1
    console.print(f"DNSMOS model ready: {p}")
    return 0


def cmd_doctor(a) -> int:
    ok = True
    try:
        require_ffmpeg()
        console.print("[green]✓[/] ffmpeg / ffprobe")
    except ToolMissing as e:
        console.print(f"[red]✗[/] {e}")
        ok = False
    for mod, extra, why in (("webrtcvad", "", "voice activity detection (SNR)"),
                            ("onnxruntime", "[mos]", "DNSMOS scores (--mos)"),
                            ("matplotlib", "[plot]", "spectrogram images")):
        try:
            __import__(mod)
            console.print(f"[green]✓[/] {mod} - {why}")
        except ImportError:
            console.print(f"[yellow]–[/] {mod} not installed - {why}" + (f"; pip install 'callqa{extra}'" if extra else ""))
            ok = ok and bool(extra)
    from .mos import model_path

    mp = model_path()
    console.print(("[green]✓[/] DNSMOS model cached at " if mp.exists() else "[yellow]–[/] DNSMOS model not downloaded yet (auto on first --mos, or `callqa models download`): ") + str(mp))
    return 0 if ok else 1


# --------------------------------------------------------------------- main
def _add_analysis_args(p):
    p.add_argument("--transcripts", "-t", metavar="DIR", help="folder with transcripts named like the audio (<stem>.json or .txt)")
    p.add_argument("--mos", action="store_true", help="also compute DNSMOS SIG/BAK/OVRL (needs callqa[mos]; slower)")
    p.add_argument("--mos-hop", type=float, default=3.0, metavar="S", help="DNSMOS window hop in seconds (default 3; Microsoft's reference uses 1, ~3x slower; on multi-minute calls scores differed by <=0.01; clips too short for 10 windows automatically use 1)")
    p.add_argument("--vad", choices=["webrtc", "transcript"], default="webrtc", help="speech detector for SNR: WebRTC VAD (default) or transcript timestamps")
    p.add_argument("--vad-aggressiveness", type=int, choices=[0, 1, 2, 3], default=2, help="WebRTC VAD aggressiveness 0-3 (default 2)")
    p.add_argument("--keep-redactions", action="store_true", help="do not exclude redacted ranges listed in JSON transcripts from SNR")
    g = p.add_argument_group("thresholds for flags")
    for k, v in asdict(Thresholds()).items():
        g.add_argument(f"--th-{k.replace('_', '-')}", dest=f"th_{k}", type=float, default=None, metavar="X", help=f"default {v}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="callqa",
        description="Quality checks for call-centre / conversational speech datasets.",
        epilog="Examples:\n"
               "  callqa inspect call.wav --transcripts transcripts/\n"
               "  callqa scan audio/ -t transcripts/ --mos -o report/\n"
               "  callqa wer ref.txt hyp.txt\n"
               "  callqa iaa first_pass/ blind_second_pass/\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"callqa {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")

    s = sub.add_parser("inspect", help="detailed report for one audio file")
    s.add_argument("file")
    _add_analysis_args(s)
    s.add_argument("--json", action="store_true", help="print raw JSON")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("scan", help="analyse a folder and write report.md / results.csv / results.json")
    s.add_argument("path", help="folder (or single file)")
    s.add_argument("--out", "-o", default="callqa-report", help="output folder (default: ./callqa-report)")
    s.add_argument("--recursive", "-r", action="store_true", help="include sub-folders")
    s.add_argument("--workers", "-j", type=int, default=0, help="parallel workers (default: CPUs - 1)")
    s.add_argument("--limit", type=int, default=0, help="only the first N files (quick look)")
    s.add_argument("--no-dedup", action="store_true", help="skip duplicate / repeated-audio detection")
    s.add_argument("--min-repeat", type=float, default=2.0, metavar="S", help="minimum repeated segment length in seconds (default 2)")
    _add_analysis_args(s)
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("dedup", help="find duplicate files and audio repeated across files (IVR, hold music)")
    s.add_argument("path")
    s.add_argument("--recursive", "-r", action="store_true")
    s.add_argument("--min-repeat", type=float, default=2.0, metavar="S")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_dedup)

    s = sub.add_parser("transcripts", help="QA a folder of transcripts (PII scan, tags, scripts, timestamps)")
    s.add_argument("path")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_transcripts)

    s = sub.add_parser("wer", help="word error rate between a reference and a hypothesis")
    s.add_argument("reference", help="reference transcript file (or text with --text)")
    s.add_argument("hypothesis", help="hypothesis transcript file (or text with --text)")
    s.add_argument("--text", action="store_true", help="treat arguments as literal text")
    s.add_argument("--case-sensitive", action="store_true")
    s.add_argument("--keep-punct", action="store_true")
    s.add_argument("--show-alignment", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_wer)

    s = sub.add_parser("iaa", help="inter-annotator agreement: WER between two transcript folders")
    s.add_argument("reference_dir", help="pass A (or adjudicated gold)")
    s.add_argument("hypothesis_dir", help="pass B (blind second transcription)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_iaa)

    s = sub.add_parser("spectrogram", help="save a spectrogram + long-term spectrum PNG (needs callqa[plot])")
    s.add_argument("file")
    s.add_argument("--out", "-o")
    s.add_argument("--channel", type=int, default=0)
    s.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    s.add_argument("--seconds", type=float, default=0.0, help="duration to plot (default: whole file)")
    s.set_defaults(func=cmd_spectrogram)

    s = sub.add_parser("models", help="download the DNSMOS model")
    s.add_argument("action", choices=["download"])
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("doctor", help="check that dependencies are installed")
    s.set_defaults(func=cmd_doctor)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if not getattr(a, "func", None):
        parser.print_help()
        return 0
    try:
        return a.func(a) or 0
    except ToolMissing as e:
        err.print(f"[red]{e}[/]")
        return 2
    except KeyboardInterrupt:
        err.print("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
