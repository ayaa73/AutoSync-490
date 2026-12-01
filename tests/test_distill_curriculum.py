"""24 Nov (steps 20j / 20k): small distilled head, focal loss, curriculum learning."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from autosync.augment.audio import NoiseBank
from autosync.data.cache import CacheConfig, build_clip_cache, build_noise_cache, pack_split, save_clip_cache
from autosync.models.head import MatchOffsetHead, count_parameters, distill_loss, head_from_checkpoint, head_loss
from conftest import speechlike
from test_cache_and_training import FakeNet, frames_from_audio

ROOT = Path(__file__).resolve().parents[1]


def test_small_head_is_under_50k_parameters():
    assert count_parameters(MatchOffsetHead()) == 107553
    assert count_parameters(MatchOffsetHead(hidden=64)) < 50000


def test_focal_loss_with_gamma_zero_is_cross_entropy():
    g = torch.Generator().manual_seed(0)
    off, mt = torch.randn(8, 31, generator=g), torch.randn(8, generator=g)
    c, y = torch.tensor([0, 3, -1, 30, 15, -1, 2, 7]), torch.tensor([1, 1, 0, 1, 1, 0, 1, 1])
    a, _ = head_loss(off, mt, c, y)
    b, _ = head_loss(off, mt, c, y, focal_gamma=0.0)
    f, _ = head_loss(off, mt, c, y, focal_gamma=2.0)
    assert torch.isclose(a, b) and f < a           # focal down-weights every example (p_true > 0)


def test_distill_loss_is_smallest_when_the_student_copies_the_teacher():
    g = torch.Generator().manual_seed(1)
    t_off, t_mt = torch.randn(6, 31, generator=g), torch.randn(6, generator=g)
    c = torch.tensor([1, 2, 3, -1, 5, 6])
    same = distill_loss(t_off, t_mt, t_off, t_mt, c)
    other = distill_loss(torch.randn(6, 31, generator=g), torch.randn(6, generator=g), t_off, t_mt, c)
    assert same < other


def _packed(tmp_path):
    rng = np.random.default_rng(3)
    net, bank = FakeNet(), NoiseBank()
    cfg = CacheConfig(video_versions=1, audio_versions=1, use_ffmpeg=False, train_extra_aug=False)
    clips = [speechlike(rng, 4.0) for _ in range(10)]
    files, meta = [], []
    for i, a in enumerate(clips):
        bank.speech = [c for j, c in enumerate(clips) if j != i]
        d = build_clip_cache(frames_from_audio(a), a, rng, bank.speech, bank, net, "train", cfg)
        f = tmp_path / f"c{i}.npz"
        save_clip_cache(d, f)
        files.append(f)
        meta.append({"clip_id": f"c{i}", "speaker": f"s{i % 4}", "sentence": str(i), "split": "train"})
    nz = tmp_path / "noise.npz"
    save_clip_cache({"pad_frames": np.array(0), **build_noise_cache(rng, bank, net, n=2, seconds=5)}, nz)
    pack_split(files + [nz], meta + [{"clip_id": "n", "speaker": "__noise__", "sentence": "", "split": "train"}],
               tmp_path / "packed")
    return tmp_path / "packed"


def test_train_teacher_then_distilled_curriculum_focal_student(tmp_path):
    pk = _packed(tmp_path)
    common = ["--train", str(pk), "--val", str(pk), "--n-per-epoch", "128", "--n-val-per-level", "16",
              "--workers", "0", "--batch", "32", "--allow-cpu"]
    py, th = sys.executable, str(ROOT / "scripts/train_head.py")
    subprocess.run([py, th, *common, "--out", str(tmp_path / "teacher"), "--epochs", "1"], check=True, capture_output=True)
    r = subprocess.run([py, th, *common, "--out", str(tmp_path / "student"), "--epochs", "3", "--hidden", "64",
                        "--teacher", str(tmp_path / "teacher/best.pt"), "--curriculum", "3", "--focal-gamma", "2"],
                       check=True, capture_output=True, text=True)
    assert "knowledge distillation" in r.stdout and "curriculum epoch 0: levels ('C0',)" in r.stdout
    ck = torch.load(tmp_path / "student/best.pt", map_location="cpu")
    model = head_from_checkpoint(ck)
    assert count_parameters(model) < 50000
    # an old checkpoint without 'hidden' in its config still loads as the 128-wide head
    old = {"model": MatchOffsetHead().state_dict(), "config": {}}
    assert count_parameters(head_from_checkpoint(old)) == 107553


def test_transformer_head_shapes_mask_and_checkpoint(tmp_path):
    """(24 Nov, 20t) the attention head: same in/out as the CNN head, padded steps do not change the answer."""
    from autosync.models.head import TemporalTransformerHead, make_head
    torch.manual_seed(0)
    m = make_head("transformer").eval()
    x = torch.randn(3, 33, 40)
    mask = torch.ones(3, 40, dtype=torch.bool)
    mask[1, 30:] = False
    mask[2, :] = False                                   # fully padded row must not give NaN
    off, mt = m(x, mask)
    assert off.shape == (3, 31) and mt.shape == (3,) and torch.isfinite(off).all()
    x2 = x.clone()
    x2[1, :, 30:] = 99.0                                 # junk in the padded part
    assert torch.allclose(m(x2, mask)[0][1], off[1], atol=1e-4)
    ck = {"model": m.state_dict(), "config": {"arch": "transformer", "hidden": 128, "layers": 2, "heads": 4}}
    assert isinstance(head_from_checkpoint(ck), TemporalTransformerHead)


def test_train_transformer_head(tmp_path):
    pk = _packed(tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train_head.py"), "--train", str(pk), "--val", str(pk),
                        "--n-per-epoch", "128", "--n-val-per-level", "16", "--workers", "0", "--batch", "32",
                        "--allow-cpu", "--out", str(tmp_path / "t"), "--epochs", "1", "--arch", "transformer"],
                       check=True, capture_output=True, text=True)
    assert "head architecture: transformer" in r.stdout
    from autosync.models.head import TemporalTransformerHead
    assert isinstance(head_from_checkpoint(torch.load(tmp_path / "t/best.pt", map_location="cpu")), TemporalTransformerHead)
