"""Lever 2 (audio): augmentation that imitates real recording chains (plan v6, sections 01 and 04).

The one rule every function here obeys: augmentation must never move the audio in
time, because the offset label is computed before augmentation. So
- filters are zero-phase (filtfilt / sosfiltfilt),
- room impulse responses are trimmed so the direct path is at sample 0,
- codec round trips (MP3/AAC) are re-aligned to the input, since encoders add
  priming delay, and the measured delay is checked,
- every output has exactly the input's length.
test_augment_audio.py checks this with GCC-PHAT on every function.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import butter, fftconvolve, filtfilt, resample_poly, sosfiltfilt

from .. import constants as C


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def loop_to(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random excerpt of noise, looped if it is shorter than n."""
    if len(noise) < n:
        noise = np.tile(noise, n // len(noise) + 2)
    s = int(rng.integers(0, len(noise) - n + 1))
    return noise[s:s + n]


def add_noise_snr(x: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add noise scaled so that 10 log10(P_signal / P_noise) == snr_db exactly."""
    nz = loop_to(noise, len(x), rng).astype(np.float64)
    nz *= rms(x) / rms(nz) * 10 ** (-snr_db / 20)
    return (x + nz).astype(np.float32)


def gain_db(x: np.ndarray, db: float) -> np.ndarray:
    return (x * 10 ** (db / 20)).astype(np.float32)


def bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int = C.SR, order: int = 4) -> np.ndarray:
    """Zero-phase band-pass (camera mic, telephone-like band-limiting)."""
    hi_hz = min(hi_hz, 0.45 * sr)
    sos = butter(order, [lo_hz, hi_hz], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def high_shelf(x: np.ndarray, db: float, fc: float = 3000.0, sr: int = C.SR) -> np.ndarray:
    """Zero-phase high-shelf EQ (RBJ cookbook biquad). filtfilt applies it twice,
    so each pass uses half the gain."""
    A = 10 ** ((db / 2) / 40)
    w0 = 2 * np.pi * fc / sr
    alpha = np.sin(w0) / 2 * np.sqrt(2)
    cw = np.cos(w0)
    b = np.array([A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * alpha),
                  -2 * A * ((A - 1) + (A + 1) * cw),
                  A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * alpha)])
    a = np.array([(A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * alpha,
                  2 * ((A - 1) - (A + 1) * cw),
                  (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * alpha])
    return filtfilt(b / a[0], a / a[0], x).astype(np.float32)


# ---------------------------------------------------------------------------- reverb

def synthetic_rir(rng: np.random.Generator, rt60_s: float, distance_m: float = 1.0,
                  sr: int = C.SR, critical_distance_m: float = 1.0) -> np.ndarray:
    """Exponentially decaying noise tail behind a unit direct path at sample 0.

    RT60 sets the decay (60 dB in rt60_s). Distance sets the direct-to-reverberant
    ratio with a simple critical-distance model, DRR = 20 log10(d_c / d): 0 dB at 1 m,
    about -6 dB at 2 m and -10 to -16 dB at 3-6 m. Used when the RIRS_NOISES set isn't
    available, and in tests.
    """
    n = int(max(rt60_s, 0.05) * sr)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / max(rt60_s, 1e-3))
    tail[: int(0.002 * sr)] = 0.0           # first reflections arrive after ~2 ms
    drr_db = 20 * np.log10(critical_distance_m / max(distance_m, 1e-3))
    tail *= 1.0 / (np.sqrt(np.sum(tail ** 2)) + 1e-12) * 10 ** (-drr_db / 20)
    h = tail
    h[0] = 1.0
    return h.astype(np.float32)


def align_rir(h: np.ndarray) -> np.ndarray:
    """Cut everything before the direct path (largest peak), so convolution adds no delay."""
    return h[int(np.argmax(np.abs(h))):].astype(np.float32)


def apply_rir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolve with a direct-path-aligned RIR, keep length and loudness."""
    h = align_rir(h)
    y = fftconvolve(x, h)[: len(x)]
    return (y * rms(x) / rms(y)).astype(np.float32)


# ---------------------------------------------------------------------------- codecs, resampling, dynamics

def _ffmpeg_roundtrip(x: np.ndarray, sr: int, codec: str, kbps: int) -> np.ndarray:
    ext, args = {"mp3": ("mp3", ["-c:a", "libmp3lame"]), "aac": ("m4a", ["-c:a", "aac"])}[codec]
    with tempfile.TemporaryDirectory() as d:
        src, enc = os.path.join(d, "in.wav"), os.path.join(d, f"enc.{ext}")
        import soundfile as sf  # local import: only needed for codecs
        sf.write(src, np.clip(x, -1, 1), sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, *args, "-b:a", f"{kbps}k", enc], check=True)
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", enc, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                             check=True, capture_output=True).stdout
    return np.frombuffer(out, np.float32).copy()


def measure_delay(ref: np.ndarray, y: np.ndarray, max_lag: int) -> int:
    """Integer lag (samples) of y relative to ref, by cross-correlation within +-max_lag."""
    n = min(len(ref), len(y))
    from ..baselines.gcc_phat import gcc_phat
    lag, _ = gcc_phat(ref[:n], y[:n], max_lag=max_lag, min_lag=-max_lag, interp=False)
    return int(round(lag))


def codec_roundtrip(x: np.ndarray, codec: str = "mp3", kbps: int = 32, sr: int = C.SR,
                    max_delay_s: float = 0.1) -> np.ndarray:
    """Encode and decode with ffmpeg, then remove the encoder delay so timing is unchanged."""
    y = _ffmpeg_roundtrip(x, sr, codec, kbps)
    d = measure_delay(x, y, int(max_delay_s * sr))
    if d > 0:
        y = y[d:]
    elif d < 0:
        y = np.pad(y, (-d, 0))
    return fit_length(y, len(x)).astype(np.float32)


def resample_roundtrip(x: np.ndarray, via_sr: int, sr: int = C.SR) -> np.ndarray:
    """Imitate a 44.1 or 48 kHz original: up to via_sr and back (zero-phase polyphase)."""
    g = np.gcd(via_sr, sr)
    y = resample_poly(x, via_sr // g, sr // g)
    y = resample_poly(y, sr // g, via_sr // g)
    return fit_length(y, len(x)).astype(np.float32)


def soft_clip(x: np.ndarray, drive_db: float) -> np.ndarray:
    """Light clipping: tanh saturation, loudness restored."""
    g = 10 ** (drive_db / 20)
    peak = np.max(np.abs(x)) + 1e-9
    y = np.tanh(g * x / peak) * peak / np.tanh(g)
    return y.astype(np.float32)


def compress(x: np.ndarray, threshold_db: float = -20, ratio: float = 4.0, sr: int = C.SR) -> np.ndarray:
    """Static compressor on a zero-phase smoothed envelope (a gain change, no delay)."""
    env = np.abs(x)
    sos = butter(2, 20, fs=sr, output="sos")
    env = np.maximum(sosfiltfilt(sos, env), 1e-6)
    lvl = 20 * np.log10(env / (np.max(env) + 1e-9))
    over = np.maximum(0, lvl - threshold_db)
    g = 10 ** (-(over - over / ratio) / 20)
    y = x * g
    return (y * rms(x) / rms(y)).astype(np.float32)


# ---------------------------------------------------------------------------- noise and RIR banks

def _read_wavs(paths: Sequence[Path], sr: int, max_files: int, rng) -> List[np.ndarray]:
    import soundfile as sf
    out = []
    paths = list(paths)
    rng.shuffle(paths)
    for p in paths[:max_files]:
        y, s = sf.read(str(p), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if s != sr:
            g = np.gcd(s, sr)
            y = resample_poly(y, sr // g, s // g).astype(np.float32)
        out.append(y)
    return out


@dataclass
class NoiseBank:
    """Noise sources by type. Fill from MUSAN (noise/, music/, speech/ for babble) and
    RIRS_NOISES; falls back to synthetic noise and synthetic RIRs when a type is empty.
    For babble, pass utterances from the SAME split as the clip (leakage rule)."""
    noise: List[np.ndarray] = field(default_factory=list)
    music: List[np.ndarray] = field(default_factory=list)
    speech: List[np.ndarray] = field(default_factory=list)
    rirs: List[np.ndarray] = field(default_factory=list)

    @classmethod
    def from_dirs(cls, musan_dir: Optional[str] = None, rir_dir: Optional[str] = None,
                  max_files: int = 300, seed: int = 0, sr: int = C.SR) -> "NoiseBank":
        rng = np.random.default_rng(seed)
        b = cls()
        if musan_dir:
            m = Path(musan_dir)
            b.noise = _read_wavs(sorted((m / "noise").rglob("*.wav")), sr, max_files, rng)
            b.music = _read_wavs(sorted((m / "music").rglob("*.wav")), sr, max_files, rng)
        if rir_dir:
            b.rirs = [align_rir(h) for h in _read_wavs(sorted(Path(rir_dir).rglob("*.wav")), sr, max_files, rng)]
        return b

    def get(self, kind: str, rng: np.random.Generator, n: int) -> np.ndarray:
        if kind == "babble":
            if len(self.speech) >= 3:
                k = int(rng.integers(3, 7))
                idx = rng.choice(len(self.speech), size=min(k, len(self.speech)), replace=False)
                return np.sum([loop_to(self.speech[i], n, rng) for i in idx], axis=0)
            kind = "noise"
        pool = {"noise": self.noise, "music": self.music}[kind]
        if pool:
            return loop_to(pool[int(rng.integers(len(pool)))], n, rng)
        # synthetic fallback: pink-ish noise (or a chord-like tone mix for music)
        if kind == "music":
            t = np.arange(n) / C.SR
            f0 = rng.uniform(110, 440)
            return np.sum([np.sin(2 * np.pi * f0 * r * t + rng.uniform(0, 6.28)) for r in (1, 1.25, 1.5, 2)], axis=0)
        w = np.fft.rfft(rng.standard_normal(n))
        w /= np.sqrt(np.arange(1, len(w) + 1))
        return np.fft.irfft(w, n)

    def rir(self, rng: np.random.Generator, rt60_s: float, distance_m: float) -> np.ndarray:
        """A real RIR when available (RT60 not controlled), else a synthetic one with the
        requested RT60 and distance. Level presets need controlled RT60, so they ask
        for synthetic=True through rir_for_level."""
        if self.rirs:
            return self.rirs[int(rng.integers(len(self.rirs)))]
        return synthetic_rir(rng, rt60_s, distance_m)


# ---------------------------------------------------------------------------- strong training augmentation

@dataclass(frozen=True)
class TrainAugConfig:
    """Section 04 'Audio augmentation' (training only). Probabilities per step."""
    p_noise: float = 0.6
    snr_db: tuple = (-5.0, 20.0)
    p_music: float = 0.3
    music_snr_db: tuple = (0.0, 20.0)
    p_rir: float = 0.5
    p_codec: float = 0.3
    kbps: tuple = (32, 128)
    p_bandlimit: float = 0.3
    p_resample: float = 0.3
    gain_db: tuple = (-10.0, 10.0)
    p_clip: float = 0.1
    p_compress: float = 0.2


def augment_audio_train(x: np.ndarray, rng: np.random.Generator, bank: NoiseBank,
                        cfg: TrainAugConfig = TrainAugConfig(), allow_codec: bool = True):
    """Random recording chain. Returns (augmented audio, params dict for logging)."""
    p: Dict[str, object] = {}
    y = x.astype(np.float32)
    if rng.random() < cfg.p_resample:
        p["resample_via"] = int(rng.choice([44100, 48000]))
        y = resample_roundtrip(y, p["resample_via"])
    if rng.random() < cfg.p_rir:
        p["rt60"], p["dist"] = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.5, 6.0))
        y = apply_rir(y, bank.rir(rng, p["rt60"], p["dist"]))
    if rng.random() < cfg.p_noise:
        p["noise"] = str(rng.choice(["noise", "babble"]))
        p["snr"] = float(rng.uniform(*cfg.snr_db))
        y = add_noise_snr(y, bank.get(p["noise"], rng, len(y)), p["snr"], rng)
    if rng.random() < cfg.p_music:
        p["music_snr"] = float(rng.uniform(*cfg.music_snr_db))
        y = add_noise_snr(y, bank.get("music", rng, len(y)), p["music_snr"], rng)
    if rng.random() < cfg.p_bandlimit:
        p["band"] = (float(rng.uniform(80, 300)), float(rng.uniform(3400, 7500)))
        y = bandpass(y, *p["band"])
    if rng.random() < cfg.p_compress:
        y = compress(y, float(rng.uniform(-30, -10)), float(rng.uniform(2, 8)))
        p["compress"] = True
    if rng.random() < cfg.p_clip:
        p["clip_drive"] = float(rng.uniform(3, 12))
        y = soft_clip(y, p["clip_drive"])
    p["gain"] = float(rng.uniform(*cfg.gain_db))
    y = gain_db(y, p["gain"])
    if allow_codec and rng.random() < cfg.p_codec:
        p["codec"] = str(rng.choice(["mp3", "aac"]))
        p["kbps"] = int(rng.choice([32, 48, 64, 96, 128]))
        y = codec_roundtrip(y, p["codec"], p["kbps"])
    return y, p
