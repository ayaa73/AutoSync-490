"""Embedding cache for M1 (frozen SyncNet + head), plan v6 sections 00b and 04.

Per source clip we store SyncNet embeddings of several degraded / augmented versions:
  v/<level>/<ver>     video windows of the face crops at level C0/C1/C2      [Tv, 1024]
  a/base/<ver>        recorder base track (CAM mode: recorder isn't degraded)  [Na, 1024]
  a/<level>/<ver>     recorder degraded at the level (VID mode)              [Na, 1024]
  vad/<same keys>     recorder voice activity per audio window               [Na]
  face                face-detection confidence per video window              [Tv]
The recorder audio is the clip's audio surrounded by pad_s seconds of same-split
speech (shifts.pad_with_context), so audio window pad_frames lines up with video window 0.

Storage: embedding directions are stored as int8 (per-vector scale). The cosine error this
adds is at most about 2e-3 (tests/test_cache_and_training.py), far below the differences the head uses, and it
cuts storage 4x against fp32. Per 3-s clip with 2 versions per level this is about 1.5 MB,
so start with the plan's fallback of 300 GRID sentences per speaker and scale up if Drive allows.

After caching, pack_split() concatenates a split into one memory-mapped array so training
reads from disk instead of holding everything in Colab RAM.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import constants as C
from ..augment import audio as A
from ..augment import video as V
from . import conditions as CO
from .shifts import pad_with_context


def quantize(x: np.ndarray) -> np.ndarray:
    """Per-vector int8: scale so the largest component is 127. Only the direction is
    kept (dequantize re-normalises), which is all cosine similarity needs."""
    x = x / (np.abs(x).max(axis=1, keepdims=True) + 1e-12)
    return np.clip(np.round(x * 127), -127, 127).astype(np.int8)


def dequantize(q: np.ndarray) -> np.ndarray:
    x = q.astype(np.float32) / 127.0
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def vad_per_window(audio: np.ndarray, n_windows: int, sr: int = C.SR, aggressiveness: int = 2) -> np.ndarray:
    """Fraction of voiced 10 ms frames inside each audio window (MFCC frames 4j..4j+19).
    Uses WebRTC VAD when installed, otherwise an energy threshold."""
    hop = int(C.MFCC_HOP_S * sr)
    n10 = len(audio) // hop
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    try:
        import webrtcvad
        vad = webrtcvad.Vad(aggressiveness)
        voiced = np.array([vad.is_speech(pcm[i * hop:(i + 1) * hop].tobytes(), sr) for i in range(n10)], np.float32)
    except ImportError:
        e = np.array([np.mean(audio[i * hop:(i + 1) * hop] ** 2) for i in range(n10)])
        voiced = (10 * np.log10(e + 1e-12) > 10 * np.log10(np.max(e) + 1e-12) - 30).astype(np.float32)
    c = np.concatenate([[0], np.cumsum(voiced)])
    out = np.zeros(n_windows, np.float32)
    for j in range(n_windows):
        s, e = 4 * j, min(4 * j + C.AUDIO_WIN_MFCC, n10)
        out[j] = (c[e] - c[s]) / max(1, e - s)
    return out


@dataclass(frozen=True)
class CacheConfig:
    video_versions: int = 2       # per level
    audio_versions: int = 2       # per level (VID); base track gets base_versions
    base_versions: int = 1
    pad_s: float = 2.5            # >= (wrong_pos_max + 15) frames of context; 2.5 s = 62 frames
    train_extra_aug: bool = True  # versions >= 1 of the train split add the strong random chain
    use_ffmpeg: bool = True


def build_clip_cache(frames_bgr: np.ndarray, audio: np.ndarray, rng: np.random.Generator,
                     fillers: Sequence[np.ndarray], bank: A.NoiseBank, net, split: str,
                     cfg: CacheConfig = CacheConfig(), face_conf: Optional[np.ndarray] = None,
                     video_from: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """Embed every version of one clip. `net` is a FrozenSyncNet (or anything with
    embed_video / embed_audio). fillers must come from the clip's own split.
    video_from (22 Nov, 20e-4): an earlier cache of the same clip; its video embeddings and face mask are copied
    and only the audio is embedded again (the video side does not change when only the sound is cleaned)."""
    train = split == "train"
    out: Dict[str, np.ndarray] = {}
    params: Dict[str, object] = {}
    padded, pad_frames = pad_with_context(audio, rng, fillers, cfg.pad_s)
    out["pad_frames"] = np.array(pad_frames)
    if video_from is not None:
        for k, val in video_from.items():
            if k.startswith("v/") or k == "face":
                out[k] = val
        try:
            old = json.loads(str(video_from["params"]))
            params.update({k: v for k, v in old.items() if k.startswith("v/")})
        except (KeyError, ValueError):
            pass
    for lvl in (C.LEVELS if video_from is None else ()):
        for ver in range(cfg.video_versions if train else 1):
            # frames are BGR for SyncNet; augmentations are colour-order agnostic except jitter, which is mild
            f, p, occ = CO.build_video_condition(frames_bgr, lvl, rng, cfg.use_ffmpeg)
            if train and ver >= 1 and cfg.train_extra_aug:
                f, p2, occ2 = V.augment_video_train(f, rng, allow_ffmpeg=cfg.use_ffmpeg)
                p = {"level": p, "train_aug": p2}
                occ = occ | occ2
            out[f"v/{lvl}/{ver}"] = quantize(net.embed_video(f))
            params[f"v/{lvl}/{ver}"] = p
    n_v = C.n_video_windows(len(frames_bgr))
    if "face" not in out:
        out["face"] = (np.ones(n_v, np.float32) if face_conf is None else face_conf[:n_v]).astype(np.float16)
    for ver in range(cfg.base_versions):
        rec, p = CO.recorder_base(padded, rng, bank)
        if train and ver >= 1 and cfg.train_extra_aug:
            rec, p2 = A.augment_audio_train(rec, rng, bank, allow_codec=cfg.use_ffmpeg)
            p = {"base": p, "train_aug": p2}
        e = net.embed_audio(rec)
        out[f"a/base/{ver}"], out[f"vad/base/{ver}"] = quantize(e), vad_per_window(rec, len(e)).astype(np.float16)
        params[f"a/base/{ver}"] = p
    for lvl in C.LEVELS:
        for ver in range(cfg.audio_versions if train else 1):
            _, rec, p = CO.build_audio_condition(padded, "VID", lvl, rng, bank, cfg.use_ffmpeg)
            if train and ver >= 1 and cfg.train_extra_aug:
                rec, p2 = A.augment_audio_train(rec, rng, bank, allow_codec=cfg.use_ffmpeg)
                p = {"level": p, "train_aug": p2}
            e = net.embed_audio(rec)
            out[f"a/{lvl}/{ver}"], out[f"vad/{lvl}/{ver}"] = quantize(e), vad_per_window(rec, len(e)).astype(np.float16)
            params[f"a/{lvl}/{ver}"] = p
    out["params"] = np.array(json.dumps(params, default=str))
    return out


def build_noise_cache(rng: np.random.Generator, bank: A.NoiseBank, net, n: int = 20, seconds: float = 8.0):
    """Noise- or music-only recorder audio, for the 'wrong audio: noise/music only' negatives."""
    out = {}
    for i in range(n):
        kind = "music" if i % 2 else "noise"
        x = bank.get(kind, rng, int(seconds * C.SR)).astype(np.float32)
        x = 0.05 * x / (np.max(np.abs(x)) + 1e-9)
        e = net.embed_audio(x)
        out[f"a/noise/{i}"], out[f"vad/noise/{i}"] = quantize(e), vad_per_window(x, len(e)).astype(np.float16)
    return out


def save_clip_cache(d: Dict[str, np.ndarray], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k.replace("/", "|"): v for k, v in d.items()})


def load_clip_cache(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k.replace("|", "/"): z[k] for k in z.files}


def npz_shapes(path: Path) -> Dict[str, tuple]:
    """Array shapes stored in an .npz, read from the headers without loading the data."""
    import zipfile
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                major, _ = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
                shape, _, _ = read(f)
            out[name[:-4].replace("|", "/")] = shape
    return out


def pack_split(cache_files: Sequence[Path], meta: Sequence[Dict[str, str]], out_dir: Path,
               shapes: Optional[Sequence[Optional[Dict]]] = None, io_threads: int = 1) -> None:
    """Concatenate per-clip caches into windows.npy (int8 [N, dim]), side.npy (fp16 [M]: face/vad)
    and index.json. meta[i] carries clip_id, speaker, sentence, split for cache_files[i].
    shapes[i] (optional): npz_shapes(cache_files[i]) already known (19 Nov: saved by the check), so the headers
    of thousands of Drive files are not read a second time."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # sizes from the .npy headers inside each .npz, so the (slow, Drive-mounted) files are read in full only once
    total_w, total_s, dim = 0, 0, None
    need = sum(1 for i in range(len(cache_files)) if not (shapes and shapes[i]))
    if need:
        print(f"  reading the sizes of {need} files first", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(max_workers=max(1, io_threads))   # (20 Nov) parallel Drive reads (latency-bound)
    known = ex.map(lambda ip: shapes[ip[0]] if shapes and shapes[ip[0]] else npz_shapes(ip[1]), enumerate(cache_files))
    for i, sh in enumerate(known):
        if i and i % 500 == 0 and need:
            print(f"  sizes {i} / {len(cache_files)}", flush=True)
        for k, shape in sh.items():
            if k.startswith(("v/", "a/")):
                total_w += shape[0]
                dim = dim or shape[1]
            elif k.startswith(("vad/", "face")):
                total_s += shape[0]
    W = np.lib.format.open_memmap(out_dir / "windows.npy", "w+", np.int8, (total_w, dim))
    Sd = np.lib.format.open_memmap(out_dir / "side.npy", "w+", np.float16, (max(1, total_s),))
    index: List[Dict[str, object]] = []
    wi = si = 0
    def _loaded():                                  # read up to 4*io_threads files ahead, in order (bounded memory)
        step = 4 * max(1, io_threads)
        for start in range(0, len(cache_files), step):
            yield from ex.map(load_clip_cache, cache_files[start:start + step])

    for q, (d, m) in enumerate(zip(_loaded(), meta)):
        if q and q % 500 == 0:
            print(f"  packed {q} / {len(cache_files)}", flush=True)
        entry = {**m, "pad_frames": int(d["pad_frames"]), "w": {}, "s": {}}
        for k, v in d.items():
            if k.startswith(("v/", "a/")):
                W[wi:wi + len(v)] = v
                entry["w"][k] = [wi, len(v)]
                wi += len(v)
            elif k.startswith(("vad/", "face")):
                Sd[si:si + len(v)] = v
                entry["s"][k] = [si, len(v)]
                si += len(v)
        index.append(entry)
    ex.shutdown()
    W.flush()
    Sd.flush()
    with open(out_dir / "index.json", "w") as f:
        json.dump(index, f)
