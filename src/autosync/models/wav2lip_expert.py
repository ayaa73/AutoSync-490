"""Second pretrained lip-sync expert (16 Nov, professor allowed combining SyncNet with another
pretrained lip model): the "expert lip-sync discriminator" of Wav2Lip (Prajwal et al., ACM MM 2020),
trained on LRS2 (BBC TV: many people, real lighting), i.e. on DIFFERENT data than SyncNet (BBC news).
Frozen, inference only. Licence: research / non-commercial (fine for a course project; cite it).

Weights: lipsync_expert.pth (~197 MB with optimizer state), e.g. the mirror
  https://huggingface.co/Nekochu/Wav2Lip/resolve/main/lipsync_expert.pth
  sha256 9b9936c721696446eeed353032cab242a8cf0eed8c46cde540366f6ae5493be5

Input conventions copied from Wav2Lip's color_syncnet_train.py / audio.py / hparams.py:
- video: face crops resized to 96 x 96 (BGR, as cv2 reads them), values / 255, LOWER HALF only
  (rows 48..95), 5 consecutive frames stacked on the channel axis -> [B, 15, 48, 96]
- audio: 16 kHz, pre-emphasis 0.97, STFT n_fft 800 / hop 200 / win 800 (80 mel frames per second),
  80 mels 55..7600 Hz, dB - 20, normalised to [-4, 4]; window for video frame t = mel frames
  int(80 * t / 25) .. +16 (0.2 s) -> [B, 1, 80, 16]
- output: L2-normalised 512-d embeddings; in sync <=> high cosine similarity.
Window t of the video and window t of the audio both start at t x 40 ms, exactly as for SyncNet, so the
same offset index delta (audio window t + delta pairs with video window t) and the same search code apply.

Face box: Wav2Lip's crops are the S3FD face box with 10 px extra at the bottom. Our crops are SyncNet
crops (run_pipeline geometry, constants.SYNCNET_CROP_SCALE = 0.4): the face box of half-size bs fills
rows 0 .. 2bs and columns 0.4bs .. 2.4bs of a 2.8bs square, i.e. rows 0..160 and columns 32..192 of the
224 px crop. `face_box_from_syncnet_crop` cuts that box (+10 % at the bottom) back out.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import constants as C

W2L_IMG = 96
W2L_MEL_STEP = 16          # mel frames per window (0.2 s)
W2L_MEL_PER_S = 80.0       # hop 200 samples at 16 kHz
W2L_DIM = 512


class Conv2d(nn.Module):
    """Wav2Lip's conv block: Conv2d + BatchNorm2d (+ residual) + ReLU."""

    def __init__(self, cin, cout, kernel_size, stride, padding, residual=False):
        super().__init__()
        self.conv_block = nn.Sequential(nn.Conv2d(cin, cout, kernel_size, stride, padding), nn.BatchNorm2d(cout))
        self.act = nn.ReLU()
        self.residual = residual

    def forward(self, x):
        out = self.conv_block(x)
        if self.residual:
            out = out + x
        return self.act(out)


class SyncNetColor(nn.Module):
    """Wav2Lip models/syncnet.py SyncNet_color (same layer names, so its checkpoint loads strictly)."""

    def __init__(self):
        super().__init__()
        self.face_encoder = nn.Sequential(
            Conv2d(15, 32, kernel_size=(7, 7), stride=1, padding=3),
            Conv2d(32, 64, kernel_size=5, stride=(1, 2), padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(512, 512, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(512, 512, kernel_size=3, stride=2, padding=1),
            Conv2d(512, 512, kernel_size=3, stride=1, padding=0),
            Conv2d(512, 512, kernel_size=1, stride=1, padding=0))
        self.audio_encoder = nn.Sequential(
            Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 64, kernel_size=3, stride=(3, 1), padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 128, kernel_size=3, stride=3, padding=1),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 256, kernel_size=3, stride=(3, 2), padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 512, kernel_size=3, stride=1, padding=0),
            Conv2d(512, 512, kernel_size=1, stride=1, padding=0))

    def embed_face(self, x):
        return F.normalize(self.face_encoder(x).flatten(1), p=2, dim=1)

    def embed_audio(self, x):
        return F.normalize(self.audio_encoder(x).flatten(1), p=2, dim=1)


def load_state(path: str, device: str = "cpu") -> dict:
    ck = torch.load(path, map_location=device, weights_only=False)
    s = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    return {k.replace("module.", "", 1): v for k, v in s.items()}


def melspectrogram(audio: np.ndarray, sr: int = C.SR) -> np.ndarray:
    """[80, N] normalised log-mel exactly as Wav2Lip's audio.melspectrogram (hparams defaults)."""
    import librosa
    from scipy import signal
    x = np.asarray(audio, dtype=np.float32)
    if np.issubdtype(np.asarray(audio).dtype, np.integer):
        x = x / 32768.0
    x = signal.lfilter([1, -0.97], [1], x)
    D = librosa.stft(y=x, n_fft=800, hop_length=200, win_length=800)
    mel = librosa.filters.mel(sr=sr, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    S = np.dot(mel, np.abs(D))
    min_level = np.exp(-100 / 20 * np.log(10))
    S = 20 * np.log10(np.maximum(min_level, S)) - 20
    return np.clip((2 * 4.0) * ((S - (-100)) / 100) - 4.0, -4.0, 4.0).astype(np.float32)


def n_audio_windows(n_mel: int, n_max: Optional[int] = None) -> int:
    """Windows j with int(80 * j / 25) + 16 <= n_mel."""
    n = 0
    while int(W2L_MEL_PER_S * n / C.FPS) + W2L_MEL_STEP <= n_mel:
        n += 1
        if n_max is not None and n >= n_max:
            break
    return n


def face_box_from_syncnet_crop(frames_bgr: np.ndarray, bottom_pad: float = 0.10) -> np.ndarray:
    """[T, 224, 224, 3] SyncNet crops -> [T, 96, 96, 3] Wav2Lip-style face crops (see module doc)."""
    import cv2
    H = frames_bgr.shape[1]
    s = H / (2 * (1 + C.SYNCNET_CROP_SCALE))            # bs in crop pixels (80 for 224)
    r1 = int(round(min(H, 2 * s * (1 + bottom_pad))))
    c0, c1 = int(round(C.SYNCNET_CROP_SCALE * s)), int(round((2 + C.SYNCNET_CROP_SCALE) * s))
    return np.stack([cv2.resize(f[:r1, c0:c1], (W2L_IMG, W2L_IMG)) for f in frames_bgr])


class FrozenWav2LipExpert:
    def __init__(self, weights: Optional[str] = None, device: Optional[str] = None, net: Optional[nn.Module] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net or SyncNetColor()
        if weights:
            self.net.load_state_dict(load_state(weights, "cpu"), strict=True)
        self.net = self.net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def embed_video(self, frames_bgr: np.ndarray, batch: int = 128) -> np.ndarray:
        """frames_bgr: uint8 [T, 224, 224, 3] SyncNet crops. Returns [T - 4, 512] (window t = frames t..t+4)."""
        n = C.n_video_windows(len(frames_bgr))
        if n == 0:
            return np.zeros((0, W2L_DIM), np.float32)
        low = face_box_from_syncnet_crop(frames_bgr)[:, W2L_IMG // 2:]          # [T, 48, 96, 3]
        x = torch.from_numpy(np.ascontiguousarray(low.transpose(0, 3, 1, 2))).float() / 255.0   # [T, 3, 48, 96]
        out = []
        for i in range(0, n, batch):
            b = torch.stack([x[t:t + C.VIDEO_WIN_FRAMES].reshape(-1, *x.shape[2:]) for t in range(i, min(n, i + batch))])
            out.append(self.net.embed_face(b.to(self.device)).float().cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def embed_audio(self, audio: np.ndarray, batch: int = 256) -> np.ndarray:
        """audio: 16 kHz mono. Returns [Na, 512] (window j = mel frames int(3.2 j) .. +16)."""
        m = torch.from_numpy(melspectrogram(audio))                                # [80, N]
        n = n_audio_windows(m.shape[1])
        out = []
        for i in range(0, n, batch):
            b = torch.stack([m[:, int(W2L_MEL_PER_S * j / C.FPS):int(W2L_MEL_PER_S * j / C.FPS) + W2L_MEL_STEP]
                             for j in range(i, min(n, i + batch))])
            out.append(self.net.embed_audio(b.unsqueeze(1).to(self.device)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, W2L_DIM), np.float32)
