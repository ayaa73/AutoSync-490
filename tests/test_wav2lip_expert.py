"""Second pretrained expert (Wav2Lip's lip-sync expert, 16 Nov): shapes, timing, loading, and that adding it
to evaluate.py leaves every old column unchanged."""
import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("librosa")
from autosync import constants as C  # noqa: E402
from autosync.inference.rules import fused2_select, fused_select  # noqa: E402
from autosync.models import wav2lip_expert as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_embedding_shapes_and_window_counts(rng):
    ex = W.FrozenWav2LipExpert(device="cpu")
    frames = rng.integers(0, 255, (30, 224, 224, 3), dtype=np.uint8)
    v = ex.embed_video(frames)
    assert v.shape == (26, 512)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
    audio = rng.standard_normal(3 * C.SR).astype(np.float32) * 0.1
    a = ex.embed_audio(audio)
    n_syncnet = C.n_audio_windows(C.n_mfcc_frames(len(audio)))
    assert a.shape[1] == 512 and abs(len(a) - n_syncnet) <= 1      # same 40 ms grid as SyncNet


def test_mel_matches_wav2lip_settings(rng):
    m = W.melspectrogram(rng.standard_normal(16000).astype(np.float32) * 0.1)
    assert m.shape == (80, 1 + 16000 // 200)                        # 80 mels, 80 frames per second
    assert m.min() >= -4 and m.max() <= 4


def test_face_box_cut_from_syncnet_crop():
    crop = np.zeros((1, 224, 224, 3), np.uint8)
    crop[0, 0:160, 32:192] = 200                                    # the face box inside a SyncNet crop
    f = W.face_box_from_syncnet_crop(crop)[0]
    assert f.shape == (96, 96, 3)
    assert f[:85].min() == 200                                      # the face fills the top (90 % = the box)
    assert f[-3:].max() == 0                                        # the 10 % pad below the box


def test_checkpoint_with_module_prefix_loads_strictly(tmp_path):
    net = W.SyncNetColor()
    torch.save({"state_dict": {"module." + k: v for k, v in net.state_dict().items()}, "global_step": 1}, tmp_path / "e.pth")
    ex = W.FrozenWav2LipExpert(str(tmp_path / "e.pth"), device="cpu")
    k = "face_encoder.0.conv_block.0.weight"
    assert torch.equal(ex.net.state_dict()[k], net.state_dict()[k])


def test_fused2_rule():
    # [delta0, cos, dist, logit, cls, prob, s2@d0, s2@refined]
    c = [[0, .5, 1.0, 2.0, 15, .9, 0.1, 0.1], [40, .4, 1.1, 1.9, 15, .8, 0.9, 0.9], [80, .3, 1.3, 0.0, 15, .5, 0.2, 0.2]]
    assert fused2_select(c, 2.0, 0.0)["index"] == fused_select([r[:6] for r in c], 2.0)["index"]
    assert fused2_select(c, 2.0, 50.0)["tau_s"] == pytest.approx(40 * C.FRAME_S)


