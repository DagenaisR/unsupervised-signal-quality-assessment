"""
NT-Xent (SimCLR) contrastive loss + a minimal "how to use in your pipeline" example.

This is the "other part" after you have:
  d1, d2 = augmenter(ppg_batch)          # both [B,1,T] dPPG views
and you have an encoder that returns latent codes:
  z = encoder(d)                        # [B,D] (or [B,*,*] -> flattened)

You can then compute:
  loss_c = ntxent_loss(z1, z2, tau)
and combine with your reconstruction losses:
  loss_total = loss_recon + alpha * loss_c
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2_normalize(z: torch.Tensor, dim: int = 1, eps: float = 1e-12) -> torch.Tensor:
    return z / (z.norm(p=2, dim=dim, keepdim=True) + eps)


def ntxent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """
    NT-Xent loss used in SimCLR.

    z1, z2: [B, D] embeddings for two augmented views of the same batch.
    Returns a scalar loss.

    Notes:
    - This implementation uses in-batch negatives.
    - Batch size should ideally be >= 64 for stable training.
    """
    if z1.ndim != 2 or z2.ndim != 2:
        raise ValueError(f"Expected z1,z2 as [B,D]. Got {tuple(z1.shape)} and {tuple(z2.shape)}")
    if z1.shape != z2.shape:
        raise ValueError(f"z1 and z2 must have same shape. Got {tuple(z1.shape)} vs {tuple(z2.shape)}")

    B, D = z1.shape

    # Normalize embeddings (cosine similarity)
    z1 = l2_normalize(z1, dim=1)
    z2 = l2_normalize(z2, dim=1)

    # Concatenate for 2B samples
    z = torch.cat([z1, z2], dim=0)  # [2B, D]

    # Similarity matrix
    sim = (z @ z.t()) / temperature  # [2B, 2B]

    # Mask out self-similarity
    self_mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(self_mask, float("-inf"))

    # Positive for i is i+B (mod 2B)
    targets = torch.arange(2 * B, device=z.device)
    targets = (targets + B) % (2 * B)

    # Cross-entropy over each row (each sample chooses its positive among 2B-1 candidates)
    loss = F.cross_entropy(sim, targets)
    return loss


def flatten_latent(z: torch.Tensor) -> torch.Tensor:
    """
    If your encoder returns [B,D] you're done.
    If it returns [B,C,L] or [B,C,1], flatten to [B, C*L].
    """
    if z.ndim == 2:
        return z
    return z.flatten(start_dim=1)


# -------------------------
# Minimal example encoder (replace with yours)
# -------------------------
class ExampleEncoder(nn.Module):
    """
    Simple 1D CNN encoder that maps [B,1,T] -> [B,D].
    Replace with your actual encoder (or ae.encoder).
    """
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        h = self.pool(h).squeeze(-1)  # [B,64]
        return self.fc(h)             # [B,D]


# -------------------------
# How you'd use it in your pipeline
# -------------------------
@dataclass
class ContrastiveConfig:
    alpha: float = 0.1          # weight on contrastive vs recon
    temperature: float = 0.2


def contrastive_step_only(
    encoder: nn.Module,
    d1: torch.Tensor,
    d2: torch.Tensor,
    cfg: ContrastiveConfig = ContrastiveConfig(),
) -> torch.Tensor:
    """
    Compute only contrastive loss given two dPPG views.

    d1, d2: [B,1,T]
    """
    z1 = flatten_latent(encoder(d1))
    z2 = flatten_latent(encoder(d2))
    return ntxent_loss(z1, z2, temperature=cfg.temperature)


# -------------------------
# Demo main (runs standalone)
# -------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, D = 64, 100, 16

    # Mock dPPG views (in your real code: d1,d2 come from your PPG augmenter)
    d1 = torch.randn(B, 1, T, device=device)
    d2 = torch.randn(B, 1, T, device=device)

    encoder = ExampleEncoder(latent_dim=D).to(device)
    cfg = ContrastiveConfig(alpha=0.1, temperature=0.2)

    loss_c = contrastive_step_only(encoder, d1, d2, cfg=cfg)
    print("Contrastive loss:", float(loss_c.detach().cpu()))

    # Example combined loss (pseudo):
    # loss_recon = ... (your AE reconstruction loss: MSE(dPPG) + lam*MSE(cumsum))
    # loss_total = loss_recon + cfg.alpha * loss_c

if __name__ == "__main__":
    main()
