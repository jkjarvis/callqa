"""DNSMOS P.835 (Microsoft) non-intrusive quality scores: SIG, BAK, OVRL (1-5).

SIG  - distortion of the speech itself (robotic, metallic, packet loss, codec artifacts)
BAK  - how intrusive the background noise is (roughly what SNR tries to capture)
OVRL - overall impression

The model and calibration follow Microsoft's reference implementation
(github.com/microsoft/DNS-Challenge, DNSMOS/dnsmos_local.py): 16 kHz input,
9.01 s windows, cubic calibration polynomials, mean over windows. The
reference hops 1 s; callqa defaults to 3 s (scores within ~0.01 on calls of
a few minutes) and falls back to 1 s when that would leave fewer than 10
windows. Unlike the reference, callqa does not drop the occasional window
that the reference's integer rounding makes one sample short.
The model file (CC BY 4.0, (c) Microsoft) is downloaded on first use and
verified by SHA-256.

Caveat: DNSMOS was trained on 16 kHz audio. Narrowband (8 kHz) calls are
upsampled before scoring, and their missing high frequencies lower SIG/OVRL.
Compare narrowband files with other narrowband files.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .audio import resample

MODEL_URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
MODEL_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
SR = 16000
INPUT_LENGTH = 9.01
MIN_SECONDS = 1.0

# Calibration polynomials from dnsmos_local.py (non-personalized model).
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


class MosUnavailable(RuntimeError):
    pass


def cache_dir() -> Path:
    if os.environ.get("CALLQA_CACHE"):
        p = Path(os.environ["CALLQA_CACHE"])
    else:
        p = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "callqa"
    p.mkdir(parents=True, exist_ok=True)
    return p


def model_path() -> Path:
    return cache_dir() / "dnsmos_sig_bak_ovr.onnx"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(download: bool = True) -> Path:
    p = model_path()
    if p.exists() and _sha256(p) == MODEL_SHA256:
        return p
    if not download:
        raise MosUnavailable("DNSMOS model not downloaded. Run `callqa models download`.")
    tmp = p.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
    except Exception as e:  # pragma: no cover - network
        raise MosUnavailable(f"could not download DNSMOS model: {e}") from e
    digest = _sha256(tmp)
    if digest != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise MosUnavailable(f"DNSMOS model checksum mismatch ({digest}); refusing to use it.")
    tmp.replace(p)
    return p


@dataclass
class MosResult:
    sig: float
    bak: float
    ovrl: float
    windows: int

    def to_dict(self) -> dict:
        return asdict(self)


class DNSMOS:
    def __init__(self, path: Path | None = None, threads: int = 1):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise MosUnavailable("onnxruntime not installed. Install with: pip install 'callqa[mos]'") from e
        path = path or ensure_model()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def score(self, x: np.ndarray, sr: int, hop_s: float = 3.0) -> MosResult:
        audio = resample(np.asarray(x, dtype=np.float32), sr, SR)
        if len(audio) < MIN_SECONDS * SR:
            raise MosUnavailable(f"audio shorter than {MIN_SECONDS:g} s; DNSMOS not computed")
        len_samples = int(INPUT_LENGTH * SR)
        while len(audio) < len_samples:  # reference behaviour: repeat short clips
            audio = np.append(audio, audio)
        if hop_s > 1.0 and (len(audio) / SR - INPUT_LENGTH) / hop_s < 10:
            hop_s = 1.0  # short clip: use the reference hop so enough windows are scored
        num_hops = int(np.floor(len(audio) / SR) - INPUT_LENGTH) + 1
        hop = int(round(hop_s * SR))
        sig, bak, ovr = [], [], []
        idx = 0
        while True:
            start = idx * hop
            seg = audio[start:start + len_samples]
            if len(seg) < len_samples or (hop_s == 1.0 and idx >= num_hops):
                break
            raw = self.sess.run(None, {"input_1": seg.astype(np.float32)[np.newaxis, :]})[0][0]
            s_raw, b_raw, o_raw = (float(v) for v in raw)
            sig.append(P_SIG(s_raw))
            bak.append(P_BAK(b_raw))
            ovr.append(P_OVR(o_raw))
            idx += 1
        if not sig:
            raise MosUnavailable("audio too short for DNSMOS")
        return MosResult(
            sig=round(float(np.mean(sig)), 3),
            bak=round(float(np.mean(bak)), 3),
            ovrl=round(float(np.mean(ovr)), 3),
            windows=len(sig),
        )
