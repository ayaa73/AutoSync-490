"""(21 Nov) Sound cleaning in front of SyncNet's audio encoder.

Step 19z showed that, on GRID Val in video-only mode, loud noise alone drops Acc@1f from 0.970 to 0.667 and
room echo alone to 0.773, while the video damages cost far less. This module puts a PRETRAINED speech
enhancer between the (damaged) audio and SyncNet's MFCCs:

    audio file -> [enhancer] -> MFCC -> SyncNet audio encoder -> (search, head, calibration: unchanged)

Methods (pick with --enhance in evaluate.py, cache_embeddings.py and autosync_sync.py; default "none"):
  none            nothing changes (every earlier result stays exactly as it was)
  dfn             DeepFilterNet3 (noise; runs at 48 kHz, so the audio is resampled 16 -> 48 -> 16 kHz). Uses the official
                  `deepfilternet` package when it imports, else `dfnstream-py` (the same DeepFilterNet3 C runtime in
                  a wheel that works on Colab's Python 3.13, where deepfilterlib cannot be built)
  metricgan       SpeechBrain MetricGAN+ (VoiceBank-DEMAND, 16 kHz; noise; backup if DeepFilterNet won't install)
  wpe             WPE dereverberation (nara_wpe, classical signal processing, no training; echo)
  wpe+dfn, wpe+metricgan   echo first, then noise

Timing safety: an enhancer can delay its output by a few samples or frames, and in a SYNC tool that would
move every answer. calibrate() runs the enhancer on clean speech once, measures the delay by
cross-correlation, and every later call shifts the output back by it, so input and output stay aligned.
scripts/enhance_check.py checks this before anything else is run.

Only the audio that SyncNet embeds is cleaned. The VAD channel of the head, GCC-PHAT and the second expert
keep the original audio, so nothing else changes.
"""
from __future__ import annotations

import sys
import types
from math import gcd
from typing import Optional

import numpy as np
from scipy.signal import correlate, resample_poly

from .. import constants as C

METHODS = ("none", "dfn", "metricgan", "wpe", "wpe+dfn", "wpe+metricgan")


def estimate_lag(ref: np.ndarray, y: np.ndarray, max_lag_s: float = 0.1, sr: int = C.SR) -> int:
    """Samples by which y is LATE relative to ref (positive = y delayed), from the cross-correlation peak
    within +-max_lag_s."""
    n = min(len(ref), len(y))
    if n < 2:
        return 0
    a = np.asarray(ref[:n], np.float64)
    b = np.asarray(y[:n], np.float64)
    a, b = a - a.mean(), b - b.mean()
    m = min(int(round(max_lag_s * sr)), n - 1)
    xc = correlate(b, a, mode="full", method="fft")      # index i <-> lag i - (n - 1)
    mid = n - 1
    return int(np.argmax(xc[mid - m: mid + m + 1])) - m


def shift_back(y: np.ndarray, lag: int, n: int) -> np.ndarray:
    """Undo a delay of `lag` samples and return exactly n samples (zero-padded at the edges)."""
    y = np.asarray(y, np.float32)
    if lag > 0:
        y = y[lag:]
    elif lag < 0:
        y = np.r_[np.zeros(-lag, np.float32), y]
    if len(y) >= n:
        return y[:n]
    return np.r_[y, np.zeros(n - len(y), np.float32)]


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio (dB); higher = closer to the clean speech."""
    n = min(len(ref), len(est))
    r = np.asarray(ref[:n], np.float64) - np.mean(ref[:n])
    e = np.asarray(est[:n], np.float64) - np.mean(est[:n])
    s = (e @ r) / (r @ r + 1e-12) * r
    return float(10 * np.log10((s @ s + 1e-12) / ((e - s) @ (e - s) + 1e-12)))


def _torchaudio_shim() -> None:
    """DeepFilterNet 0.5.x imports torchaudio.backend.common.AudioMetaData, which newer torchaudio versions
    removed. AutoSync never uses that class (it does not load files through DeepFilterNet), so a stand-in
    module is enough to let `import df.enhance` succeed."""
    try:
        import torchaudio.backend.common  # noqa: F401
        return
    except Exception:
        pass
    try:
        import torchaudio
    except Exception:
        return
    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = getattr(torchaudio, "AudioMetaData", type("AudioMetaData", (), {}))
    backend = sys.modules.get("torchaudio.backend") or types.ModuleType("torchaudio.backend")
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common


def wpe_dereverb(x: np.ndarray, taps: int = 10, delay: int = 3, iterations: int = 3,
                 size: int = 512, shift: int = 128) -> np.ndarray:
    from nara_wpe.utils import istft, stft
    from nara_wpe.wpe import wpe
    Y = stft(np.asarray(x, np.float64)[None], size=size, shift=shift).transpose(2, 0, 1)   # (F, D=1, T)
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations, statistics_mode="full")
    z = istft(Z.transpose(1, 2, 0), size=size, shift=shift)[0]
    return shift_back(z, 0, len(x))


class SpeechEnhancer:
    """Callable: enhancer(audio_16k_float) -> cleaned audio, same length, delay-corrected."""

    def __init__(self, method: str = "dfn", device: Optional[str] = None):
        if method not in METHODS:
            raise ValueError(f"unknown --enhance {method!r}; choose one of {METHODS}")
        self.method = method
        parts = method.split("+")
        self.use_wpe = "wpe" in parts
        self.lag = 0
        self._dfn = self._mg = None
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device
        self._dfn_stream = None
        if "dfn" in parts:
            try:                                   # the official package (needs deepfilterlib: no Python 3.13 build)
                _torchaudio_shim()
                from df.enhance import enhance, init_df
                try:
                    res = init_df(log_level="WARNING")
                except TypeError:
                    res = init_df()
                self._dfn = (res[0], res[1], enhance)
                self._dfn_sr = int(res[1].sr())
            except ImportError:
                # (21 Nov) Colab runs Python 3.13, where deepfilterlib cannot be built. dfnstream-py wraps the official
                # DeepFilterNet3 C runtime in a Python-version-independent wheel (pip install dfnstream-py).
                from dfnstream_py import DeepFilterNetStreaming
                self._dfn_stream = DeepFilterNetStreaming
                probe = DeepFilterNetStreaming()
                self._dfn_sr = int(getattr(probe, "sample_rate", 48000) or 48000)
                probe.close()
        if "metricgan" in parts:
            try:
                from speechbrain.inference.enhancement import SpectralMaskEnhancement
            except ImportError:                                    # speechbrain < 1.0
                from speechbrain.pretrained import SpectralMaskEnhancement
            self._mg = SpectralMaskEnhancement.from_hparams(
                source="speechbrain/metricgan-plus-voicebank", savedir="/content/pretrained/metricgan",
                run_opts={"device": device})

    # -- the raw chain, without delay correction --
    def _run_dfn(self, x: np.ndarray) -> np.ndarray:
        g = gcd(self._dfn_sr, C.SR)
        up, down = self._dfn_sr // g, C.SR // g
        x48 = resample_poly(x, up, down).astype(np.float32)
        if self._dfn_stream is not None:           # C runtime: one fresh processor per file (no state carried over)
            proc = self._dfn_stream(compensate_delay=True)
            try:
                head = np.asarray(proc.process_chunk(x48), np.float32).reshape(-1)
                tail = proc.finalize()
                tail = np.zeros(0, np.float32) if tail is None else np.asarray(tail, np.float32).reshape(-1)
            finally:
                try:
                    proc.close()
                except Exception:
                    pass
            y48 = np.r_[head, tail]
        else:
            import torch
            model, state, enhance = self._dfn
            with torch.no_grad():
                y48 = enhance(model, state, torch.from_numpy(x48)[None], pad=True)
            y48 = y48.detach().cpu().numpy().reshape(-1)
        return resample_poly(y48, down, up).astype(np.float32)

    def _run_mg(self, x: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            y = self._mg.enhance_batch(torch.from_numpy(x.astype(np.float32))[None].to(self.device),
                                       lengths=torch.tensor([1.0]))
        return y.detach().cpu().numpy().reshape(-1).astype(np.float32)

    def raw(self, x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, np.float32)
        if self.method == "none":
            return y.copy()
        if self.use_wpe:
            y = wpe_dereverb(y)
        if self._dfn is not None or self._dfn_stream is not None:
            y = self._run_dfn(y)
        if self._mg is not None:
            y = self._run_mg(y)
        return y

    def calibrate(self, clean_speech: np.ndarray) -> int:
        """Measure the enhancer's own delay on clean speech (samples at 16 kHz) and correct it from now on."""
        if self.method == "none":
            self.lag = 0
            return 0
        x = np.asarray(clean_speech, np.float32)
        self.lag = estimate_lag(x, self.raw(x))
        return self.lag

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.method == "none" or len(x) == 0:
            return x
        y = shift_back(self.raw(x), self.lag, len(x))
        return np.clip(y, -1.0, 1.0).astype(np.float32)


class EnhancedNet:
    """Wraps a FrozenSyncNet (or anything with embed_video / embed_audio): embed_audio sees cleaned audio,
    everything else is passed through unchanged. evaluate.py, cache_embeddings.py and autosync_sync.py only
    swap `net` for this wrapper, so training and testing clean the audio in exactly the same way."""

    def __init__(self, net, enhancer):
        self.net = net
        self.enhancer = enhancer

    def embed_video(self, *args, **kwargs):
        return self.net.embed_video(*args, **kwargs)

    def embed_audio(self, audio, *args, **kwargs):
        return self.net.embed_audio(self.enhancer(audio), *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.net, name)


def wrap(net, method: str, calibration_audio: Optional[np.ndarray] = None, device: Optional[str] = None):
    """net unchanged for method 'none'; else EnhancedNet with the delay measured on calibration_audio."""
    if method == "none" or net is None:
        return net
    enh = SpeechEnhancer(method, device)
    lag = enh.calibrate(calibration_audio) if calibration_audio is not None else 0
    print(f"sound cleaner {method}: built-in delay {lag} samples ({lag / C.SR * 1000:.2f} ms), corrected", flush=True)
    return EnhancedNet(net, enh)
