"""Dual-tower concept slots: head MLP + MaxSim alignment + diversity loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotHead(nn.Module):
    """Small MLP that extracts one concept slot from a global feature."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.net(x)


def _normalize(x, dim=-1, eps=1e-6):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def slot_maxsim_similarity(image_slots, text_slots):
    """Bidirectional MaxSim. image_slots/text_slots: [B, K, D] -> [B1, B2]."""
    img = _normalize(image_slots.float())
    txt = _normalize(text_slots.float())
    pair = torch.einsum("akd,bld->abkl", img, txt)
    i2t = pair.max(dim=-1).values.mean(dim=-1)
    t2i = pair.max(dim=-2).values.mean(dim=-1)
    return 0.5 * (i2t + t2i)


def slot_diversity_loss(slots):
    """Push different slots apart. slots: [B, K, D]."""
    s = _normalize(slots.float())
    gram = torch.einsum("bkd,bld->bkl", s, s)
    k = slots.shape[1]
    eye = torch.eye(k, device=slots.device, dtype=gram.dtype).unsqueeze(0)
    return ((gram - eye) ** 2).mean()


def info_nce_from_logits(logits):
    labels = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
