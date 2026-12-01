"""Lever 3: the trained part of M1, the match-and-offset head (plan v6, section 04).

Input: one coarse candidate at a time, x [B, 33, T] with mask [B, T]
  (31 similarity channels for k = -15..+15, face confidence, recorder VAD).
Layers: Conv1d(33->128, k5, p2) + ReLU, Conv1d(128->128, k5, p2) + ReLU,
  attention pooling over unmasked t, dropout 0.2,
  Linear(128->31) offset-class logits and Linear(128->1) match logit.
The SyncNet encoders that produce the similarities are frozen and not part of this module.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import constants as C


class MatchOffsetHead(nn.Module):
    def __init__(self, in_ch: int = C.N_HEAD_CHANNELS, hidden: int = 128, n_classes: int = C.N_OFFSET_CLASSES,
                 dropout: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, hidden, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, stride=1, padding=2)
        self.att = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.offset = nn.Linear(hidden, n_classes)
        self.match = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """x [B, 33, T], mask [B, T] (True = valid). Returns (offset_logits [B, 31], match_logit [B])."""
        m = mask.unsqueeze(1).to(x.dtype)
        h = F.relu(self.conv1(x * m))
        h = F.relu(self.conv2(h * m))           # [B, 128, T]
        h = h.transpose(1, 2)                   # [B, T, 128]
        a = self.att(h).squeeze(-1)             # [B, T]
        a = a.masked_fill(~mask, torch.finfo(a.dtype).min)
        w = torch.softmax(a, dim=1)
        w = w * mask.to(w.dtype)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        z = self.drop(torch.einsum("bt,btd->bd", w, h))
        return self.offset(z), self.match(z).squeeze(-1)


class TemporalTransformerHead(nn.Module):
    """(24 Nov, step 20t) the same input and outputs as MatchOffsetHead, but after one Conv1d (33 -> hidden, k5)
    a small Transformer encoder lets every time step look at the WHOLE window (self-attention over t), instead of
    the CNN's 9-step receptive field. Sinusoidal position encoding, padded steps are masked, then the same
    attention pooling and the two output layers."""

    def __init__(self, in_ch: int = C.N_HEAD_CHANNELS, hidden: int = 128, n_classes: int = C.N_OFFSET_CLASSES,
                 dropout: float = 0.2, layers: int = 2, heads: int = 4):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, hidden, kernel_size=5, stride=1, padding=2)
        enc = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden, dropout=0.1,
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.att = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.offset = nn.Linear(hidden, n_classes)
        self.match = nn.Linear(hidden, 1)
        self.hidden = hidden

    def _pos(self, T: int, device, dtype):
        pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
        i = torch.arange(0, self.hidden, 2, device=device, dtype=torch.float32)
        ang = pos / torch.pow(10000.0, i / self.hidden)
        pe = torch.zeros(T, self.hidden, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
        return pe.to(dtype)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        mask = mask.clone()
        mask[~mask.any(1), 0] = True               # a fully padded row would give NaN in attention
        m = mask.unsqueeze(1).to(x.dtype)
        h = F.relu(self.conv1(x * m)).transpose(1, 2)          # [B, T, hidden]
        h = h + self._pos(h.shape[1], h.device, h.dtype)
        h = self.encoder(h, src_key_padding_mask=~mask)
        a = self.att(h).squeeze(-1)
        a = a.masked_fill(~mask, torch.finfo(a.dtype).min)
        w = torch.softmax(a, dim=1) * mask.to(h.dtype)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        z = self.drop(torch.einsum("bt,btd->bd", w, h))
        return self.offset(z), self.match(z).squeeze(-1)


def make_head(arch: str = "cnn", hidden: int = 128, layers: int = 2, heads: int = 4) -> nn.Module:
    if arch == "transformer":
        return TemporalTransformerHead(hidden=hidden, layers=layers, heads=heads)
    if arch != "cnn":
        raise ValueError(f"unknown head architecture {arch}")
    return MatchOffsetHead(hidden=hidden)


def head_loss(offset_logits, match_logit, offset_class, match, w_offset: float = 1.0, w_match: float = 1.0,
              focal_gamma: float = 0.0):
    """L = CE(offset logits, c*) on matching examples + BCE(match logit, y) on all examples.
    offset_class is -1 where there is no offset loss (wrong file or |k*| > 15).
    focal_gamma > 0 (24 Nov, step 20k): focal loss on the offset classes, (1 - p_true)^gamma * CE, so the
    examples the head already gets right count less and the hard ones more."""
    bce = F.binary_cross_entropy_with_logits(match_logit, match.float())
    has = offset_class >= 0
    if not has.any():
        ce = offset_logits.sum() * 0.0
    elif focal_gamma > 0:
        logp = F.log_softmax(offset_logits[has], dim=-1).gather(1, offset_class[has].unsqueeze(1)).squeeze(1)
        ce = (-(1 - logp.exp()).pow(focal_gamma) * logp).mean()
    else:
        ce = F.cross_entropy(offset_logits[has], offset_class[has])
    return w_offset * ce + w_match * bce, {"ce": float(ce.detach()), "bce": float(bce.detach())}


def distill_loss(s_off, s_match, t_off, t_match, offset_class, T: float = 2.0):
    """(24 Nov, step 20j) knowledge distillation: the student copies the teacher's soft outputs.
    KL(teacher || student) on the offset classes at temperature T (matching examples), scaled by T^2,
    + BCE of the student's match logit against the teacher's match probability (all examples)."""
    has = offset_class >= 0
    if has.any():
        kl = F.kl_div(F.log_softmax(s_off[has] / T, -1), F.softmax(t_off[has] / T, -1), reduction="batchmean") * T * T
    else:
        kl = s_off.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(s_match, torch.sigmoid(t_match))
    return kl + bce


def head_from_checkpoint(ck: dict, device="cpu") -> nn.Module:
    """Build the head with the width it was trained with (config 'hidden', 128 for every model before 24 Nov)."""
    if "members" in ck:                           # (25 Nov, 20u) an ensemble file made by scripts/make_ensemble.py
        return EnsembleHead([head_from_checkpoint(m, device).eval() for m in ck["members"]]).to(device)
    cfg = ck.get("config") or {}
    model = make_head(cfg.get("arch") or "cnn", int(cfg.get("hidden") or 128), int(cfg.get("layers") or 2),
                      int(cfg.get("heads") or 4)).to(device)
    model.load_state_dict(ck["model"])
    return model


class EnsembleHead(nn.Module):
    """(25 Nov, step 20u) several trained heads, one answer: the offset logits and the match logits of the members
    are averaged. Averaging logits equals multiplying the members' softmax probabilities (a product of experts), so a
    class that every member finds likely stays likely. No new training: the members are heads that already exist."""

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        outs = [h(x, mask) for h in self.heads]
        return (torch.stack([o for o, _ in outs]).mean(0), torch.stack([m for _, m in outs]).mean(0))


def load_head(spec: str, device="cpu") -> nn.Module:
    """spec = one checkpoint path, or several separated by commas (an ensemble of heads, step 20u)."""
    paths = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not paths:
        raise ValueError("no checkpoint given")
    heads = [head_from_checkpoint(torch.load(p, map_location=device), device).eval() for p in paths]
    return heads[0] if len(heads) == 1 else EnsembleHead(heads).to(device).eval()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def decode(offset_logits: torch.Tensor, match_logit: torch.Tensor, delta0: torch.Tensor):
    """Per candidate: tau_hat (s) = (delta0 + c_hat - 15) * 40 ms, plus match probability."""
    c = offset_logits.argmax(dim=-1)
    tau = (delta0 + c - C.K_MAX).to(torch.float32) * C.FRAME_S
    return tau, torch.sigmoid(match_logit)
