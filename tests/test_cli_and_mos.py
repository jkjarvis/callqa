import json
import subprocess

import numpy as np
import pytest

from callqa.cli import main
from callqa.mos import model_path

from .conftest import speechlike, write_wav


def _make_dataset(tmp_path):
    rng = np.random.default_rng(5)
    audio = tmp_path / "audio"
    tr = tmp_path / "transcripts"
    audio.mkdir()
    tr.mkdir()
    for i, snr in enumerate([30, 10]):
        s = speechlike(8000, 20)
        n = rng.standard_normal(len(s)).astype(np.float32) * np.sqrt(np.mean(s[s != 0] ** 2) / 10 ** (snr / 10))
        write_wav(audio / f"call{i}.wav", s + n, 8000)
        (tr / f"call{i}.json").write_text(json.dumps({"segments": [
            {"start": 0, "end": 5, "speaker": "Agent", "text": "hello how can I help"},
            {"start": 5, "end": 9, "speaker": "Customer", "text": "my number is 9876543210"},
        ]}))
    # an upsampled copy
    s = speechlike(8000, 20)
    from callqa.audio import resample

    write_wav(audio / "upsampled.wav", resample(s + 0.01 * rng.standard_normal(len(s)).astype(np.float32), 8000, 44100), 44100)
    return audio, tr


def test_scan_writes_reports(tmp_path):
    audio, tr = _make_dataset(tmp_path)
    out = tmp_path / "report"
    code = main(["scan", str(audio), "-t", str(tr), "-o", str(out), "-j", "1"])
    assert code == 0
    data = json.loads((out / "results.json").read_text())
    files = {f["file"]: f for f in data["files"]}
    assert set(files) == {"call0.wav", "call1.wav", "upsampled.wav"}
    assert files["upsampled.wav"]["channels"][0]["bandwidth"]["band_limited"]
    assert any("band-limited" in f for f in files["upsampled.wav"]["flags"])
    assert any("PII" in f for f in files["call0.wav"]["flags"])
    snr0 = files["call0.wav"]["channels"][0]["speech"]["snr_db"]
    snr1 = files["call1.wav"]["channels"][0]["speech"]["snr_db"]
    assert snr0 > snr1 + 10
    md = (out / "report.md").read_text()
    assert "## 3. Quality metrics" in md and "Suggested label" in md
    assert (out / "results.csv").read_text().count("\n") == 4


def test_wer_cli(capsys):
    assert main(["wer", "--text", "a b c", "a x c"]) == 0
    assert "33.33%" in capsys.readouterr().out


def test_console_script_installed():
    out = subprocess.run(["callqa", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and "callqa" in out.stdout


@pytest.mark.skipif(not model_path().exists(), reason="DNSMOS model not downloaded (callqa models download)")
def test_dnsmos_orders_clean_above_noisy():
    from callqa.mos import DNSMOS

    m = DNSMOS()
    rng = np.random.default_rng(0)
    s = speechlike(16000, 12)
    clean = m.score(s + 0.001 * rng.standard_normal(len(s)).astype(np.float32), 16000)
    noisy = m.score(s + 0.1 * rng.standard_normal(len(s)).astype(np.float32), 16000)
    assert 1.0 <= noisy.bak < clean.bak <= 5.0
    assert clean.windows == 3  # reference: int(floor(12) - 9.01) + 1
