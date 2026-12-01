"""End to end on synthetic data: cache -> pack -> head examples -> a few training steps.

A fake 'SyncNet' maps audio energy and video brightness into the same space, so the
offset is learnable. No licensed media and no SyncNet weights are needed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from autosync import constants as C
from autosync.augment.audio import NoiseBank
from autosync.data.cache import CacheConfig, build_clip_cache, build_noise_cache, dequantize, pack_split, quantize, save_clip_cache
from autosync.data.sampler import ExampleSpec, MixConfig
from autosync.models.head import MatchOffsetHead, head_loss
from autosync.train.head_data import HeadDataset, PackedSplit, collate, make_example
from conftest import speechlike

P = np.random.default_rng(7).standard_normal((5, 64))


def _emb(x5):
    x5 = x5 - x5.mean(1, keepdims=True)
    return x5 @ P


class FakeNet:
    def embed_audio(self, audio):
        e = np.log(np.add.reduceat(audio[: len(audio) // 640 * 640] ** 2, np.arange(0, len(audio) // 640 * 640, 640)) + 1e-6)
        n = len(e) - 4
        return _emb(np.stack([e[j:j + 5] for j in range(n)]))

    def embed_video(self, frames):
        b = np.log(frames.reshape(len(frames), -1).mean(1) / 255.0 * 1e-1 + 1e-6)
        n = len(b) - 4
        return _emb(np.stack([b[t:t + 5] for t in range(n)]))


def frames_from_audio(audio):
    e = np.add.reduceat(audio ** 2, np.arange(0, len(audio), 640))[: len(audio) // 640]
    lvl = (e / e.max()) * 250 + 2
    return np.broadcast_to(lvl[:, None, None, None], (len(lvl), 32, 32, 3)).astype(np.uint8).copy()


def test_quantization_error_small(rng):
    x = rng.standard_normal((400, 1024)).astype(np.float32)
    y = 0.5 * x + rng.standard_normal((400, 1024)).astype(np.float32)      # correlated pairs
    cos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    err = np.abs(cos(dequantize(quantize(x)), dequantize(quantize(y))) - cos(x, y)).max()
    assert err < 2e-3          # worst case over 400 pairs; typical error is ~3e-4


def test_end_to_end(tmp_path, rng):
    net, bank = FakeNet(), NoiseBank()
    cfg = CacheConfig(video_versions=1, audio_versions=1, use_ffmpeg=False, train_extra_aug=False)
    files, meta = [], []
    clips = [speechlike(rng, 4.0) for _ in range(12)]
    for i, a in enumerate(clips):
        fillers = [c for j, c in enumerate(clips) if j != i]
        bank.speech = fillers
        d = build_clip_cache(frames_from_audio(a), a, rng, fillers, bank, net, "train", cfg)
        assert d["v/C0/0"].shape[0] == 100 - 4
        assert int(d["pad_frames"]) == 62
        f = tmp_path / f"c{i}.npz"
        save_clip_cache(d, f)
        files.append(f)
        meta.append({"clip_id": f"c{i}", "speaker": f"s{i % 4}", "sentence": str(i), "split": "train"})
    nz = tmp_path / "noise.npz"
    save_clip_cache({"pad_frames": np.array(0), **build_noise_cache(rng, bank, net, n=2, seconds=5)}, nz)
    pack_split(files + [nz], meta + [{"clip_id": "n", "speaker": "__noise__", "sentence": "", "split": "train"}],
               tmp_path / "packed")
    ps = PackedSplit(tmp_path / "packed")
    assert len(ps.clips) == 12 and len(ps.noise) == 1
    # (20 Nov) parallel Drive reads give byte-identical packed files, in the same order
    pack_split(files + [nz], meta + [{"clip_id": "n", "speaker": "__noise__", "sentence": "", "split": "train"}],
               tmp_path / "packed8", io_threads=8)
    for n in ("windows.npy", "side.npy", "index.json"):
        assert (tmp_path / "packed" / n).read_bytes() == (tmp_path / "packed8" / n).read_bytes()

    # the true class must be the peak of the similarity channels for a clean in-sync example
    spec = ExampleSpec("shifted", 5, 1, 20, None, "C0", "CAM")
    x, m, c, y, info = make_example(ps, 0, spec, rng)
    assert x.shape[0] == 33 and int(np.argmax(x[:31, m].mean(1))) == 20

    ds = HeadDataset(tmp_path / "packed", 256, MixConfig(), seed=0)
    batch = collate([ds[i] for i in range(64)])
    model = MatchOffsetHead()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = None
    for _ in range(60):
        loss, _ = head_loss(*model(batch[0], batch[1]), batch[2], batch[3])
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < 0.5 * first


def test_reuse_video_embeds_only_the_sound(tmp_path, rng):
    """(22 Nov, 20e-4) with video_from, the video side is copied and never recomputed; the audio uses the new net."""
    from autosync.data.cache import load_clip_cache
    cfg = CacheConfig(video_versions=1, audio_versions=1, use_ffmpeg=False, train_extra_aug=False)
    a = speechlike(rng, 4.0)
    bank = NoiseBank()
    bank.speech = [speechlike(rng, 4.0)]
    d = build_clip_cache(frames_from_audio(a), a, rng, bank.speech, bank, FakeNet(), "train", cfg)
    save_clip_cache(d, tmp_path / "c.npz")
    old = dict(load_clip_cache(tmp_path / "c.npz"))

    class CleanNet(FakeNet):
        def embed_video(self, frames):
            raise AssertionError("video must not be embedded again")

        def embed_audio(self, audio):
            return FakeNet.embed_audio(self, audio * 0.5)
    frames = np.zeros(len(old["face"]) + 4, np.uint8)
    d2 = build_clip_cache(frames, a[:len(frames) * 640], rng, bank.speech, bank, CleanNet(), "train", cfg, video_from=old)
    for k in d:
        if k.startswith("v/") or k == "face":
            assert np.array_equal(d2[k], old[k])
    assert {k for k in d if k.startswith("a/")} == {k for k in d2 if k.startswith("a/")}
    assert d2["a/C0/0"].shape == d["a/C0/0"].shape
    import json
    assert any(k.startswith("v/") for k in json.loads(str(d2["params"])))
