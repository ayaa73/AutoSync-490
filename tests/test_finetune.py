"""M2 fine-tuning: the loss on hand-made embeddings, and a smoke run of the script with a tiny
stand-in for SyncNet's network S (same interface: forward_lip, forward_aud)."""
import csv
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from autosync.models.syncnet import load_syncnet
from autosync.train.finetune import K, pm_loss
from conftest import speechlike
from test_cache_and_training import frames_from_audio

ROOT = Path(__file__).resolve().parents[1]

TINY_S = '''
import torch, torch.nn as nn
class S(nn.Module):
    def __init__(self, num_layers_in_fc_layers=1024):
        super().__init__()
        self.netcnnlip = nn.Sequential(nn.Conv3d(3, 4, (5, 3, 3), stride=(1, 4, 4)), nn.BatchNorm3d(4), nn.ReLU(),
                                       nn.AdaptiveAvgPool3d(1))
        self.netfclip = nn.Linear(4, num_layers_in_fc_layers)
        self.netcnnaud = nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.netfcaud = nn.Linear(4, num_layers_in_fc_layers)
    def forward_lip(self, x):
        return self.netfclip(self.netcnnlip(x / 255.0).flatten(1))
    def forward_aud(self, x):
        return self.netfcaud(self.netcnnaud(x).flatten(1))
'''


def test_pm_loss_prefers_in_sync_window():
    torch.manual_seed(0)
    a = torch.randn(200, 32)
    cand = torch.stack([torch.arange(t - K, t + K + 1) for t in (20, 60, 120, 170)])
    clip_of = torch.tensor([0, 0, 1, 2])
    v = a[cand[:, K]].clone()                      # video embedding equals its in-sync audio
    loss, acc = pm_loss(v, a, clip_of, cand, torch.tensor(20.0))
    assert acc == 1.0 and loss < 0.5
    shifted = a[cand[:, K + 3]].clone()            # video equal to audio 3 windows late: wrong
    _, acc2 = pm_loss(shifted, a, clip_of, cand, torch.tensor(20.0))
    assert acc2 == 0.0


@pytest.fixture
def tiny_syncnet(tmp_path):
    d = tmp_path / "syncnet"
    (d / "data").mkdir(parents=True)
    (d / "SyncNetModel.py").write_text(TINY_S)
    sys.path.insert(0, str(d))
    from SyncNetModel import S
    torch.manual_seed(0)
    torch.save(S().state_dict(), d / "data" / "syncnet_v2.model")
    yield d
    sys.path.remove(str(d))
    sys.modules.pop("SyncNetModel", None)


def test_finetune_script_runs_and_resumes(tmp_path, rng, tiny_syncnet, monkeypatch):
    import cv2
    rows = []
    for spk, split in (("s1", "train"), ("s3", "train"), ("s5", "val")):
        for k in range(3):
            sid = f"grid_{spk}_c{k}"
            audio = speechlike(rng, 3.0)
            frames = np.repeat(np.repeat(frames_from_audio(audio), 2, 1), 2, 2)
            crop, wav = tmp_path / f"{sid}.avi", tmp_path / f"{sid}.wav"
            vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
            for f in frames:
                vw.write(f)
            vw.release()
            sf.write(wav, audio, 16000)
            rows.append({"source_id": sid, "speaker": spk, "split": split, "status": "ok", "crop_path": crop,
                         "audio_path": wav, "face_coverage": 1.0})
    pre = tmp_path / "pre.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "m2"
    args = ["finetune_syncnet.py", "--pre", pre, "--syncnet", tiny_syncnet, "--out", out, "--clips-per-batch", 2,
            "--steps-per-epoch", 3, "--epochs", 2, "--n-val", 2, "--workers", 0, "--allow-cpu"]
    monkeypatch.setattr(sys, "argv", [str(x) for x in args])
    runpy.run_path(str(ROOT / "scripts" / "finetune_syncnet.py"), run_name="__main__")
    curves = list(csv.DictReader(open(out / "curves.csv")))
    assert [r["epoch"] for r in curves] == ["-1", "0", "1"]          # pretrained first, then 2 epochs
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    net = load_syncnet(str(tiny_syncnet), str(out / "best.pt"))      # loads like syncnet_v2.model
    assert net.forward_aud(torch.zeros(1, 1, 13, 20)).shape == (1, 1024)
    # rerun with more epochs resumes after epoch 1 instead of starting over
    monkeypatch.setattr(sys, "argv", [str(x) for x in args[:-7]] + ["--epochs", "3", "--n-val", "2", "--workers", "0", "--allow-cpu"])
    runpy.run_path(str(ROOT / "scripts" / "finetune_syncnet.py"), run_name="__main__")
    assert [r["epoch"] for r in csv.DictReader(open(out / "curves.csv"))] == ["-1", "0", "1", "2"]


def test_pm_loss_gradients_are_finite():
    """Regression (13 Nov): scale * -inf gave the temperature a NaN gradient, so on the GPU the
    GradScaler skipped every step and fine-tuning never changed the weights."""
    import torch
    from autosync.train import finetune as FT
    torch.manual_seed(0)
    v = torch.randn(8, 16, requires_grad=True)
    a = torch.randn(200, 16, requires_grad=True)
    clip_of = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    cand = torch.stack([torch.arange(20 * i, 20 * i + 31) for i in range(8)])
    s = FT.init_scale()
    loss, _ = FT.pm_loss(v, a, clip_of, cand, s.exp().clamp(max=100))
    loss.backward()
    for g in (s.grad, v.grad, a.grad):
        assert torch.isfinite(g).all()


def test_pm_loss_in_clip_only():
    import torch
    from autosync.train import finetune as FT
    torch.manual_seed(0)
    v = torch.randn(8, 16, requires_grad=True)
    a = torch.randn(200, 16)
    clip_of = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    cand = torch.stack([torch.arange(20 * i, 20 * i + 31) for i in range(8)])
    s = FT.init_scale()
    full, acc_full = FT.pm_loss(v, a, clip_of, cand, s.exp())
    own, acc_own = FT.pm_loss(v, a, clip_of, cand, s.exp(), in_clip_only=True)
    assert own < full and acc_own == acc_full          # fewer negatives, same in-clip accuracy
    own.backward()
    assert torch.isfinite(s.grad) and torch.isfinite(v.grad).all()


def test_partial_finetune_only_changes_fc_layers(tmp_path, rng, tiny_syncnet, monkeypatch):
    """--train-only fc (17 Nov): the convolution layers stay exactly as pretrained."""
    import cv2
    rows = []
    for spk, split in (("s1", "train"), ("s3", "train"), ("s5", "val")):
        for k in range(2):
            sid = f"grid_{spk}_c{k}"
            audio = speechlike(rng, 3.0)
            frames = np.repeat(np.repeat(frames_from_audio(audio), 2, 1), 2, 2)
            crop, wav = tmp_path / f"{sid}.avi", tmp_path / f"{sid}.wav"
            vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
            for f in frames:
                vw.write(f)
            vw.release()
            sf.write(wav, audio, 16000)
            rows.append({"source_id": sid, "speaker": spk, "split": split, "status": "ok", "crop_path": crop,
                         "audio_path": wav, "face_coverage": 1.0})
    pre = tmp_path / "pre.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "m2fc"
    args = ["finetune_syncnet.py", "--pre", pre, "--syncnet", tiny_syncnet, "--out", out, "--clips-per-batch", 2,
            "--steps-per-epoch", 3, "--epochs", 1, "--n-val", 2, "--workers", 0, "--allow-cpu", "--train-only", "fc",
            "--lr", "1e-2"]
    monkeypatch.setattr(sys, "argv", [str(x) for x in args])
    runpy.run_path(str(ROOT / "scripts" / "finetune_syncnet.py"), run_name="__main__")
    before = load_syncnet(str(tiny_syncnet)).state_dict()
    after = torch.load(out / "last.pt", map_location="cpu")["model"]
    for k, v in before.items():
        if k.startswith(("netcnnlip", "netcnnaud")):
            assert torch.equal(v, after[k]), k
    assert any(not torch.equal(v, after[k]) for k, v in before.items() if k.startswith(("netfclip", "netfcaud")))
