"""
PPG→Augment→dPPG view generator (contrastive-ready) with a demo "main" that:
- Generates mock PPG pulses
- Produces MANY augmented views (N) from ONE base pulse
- Visualizes:
    1) Base PPG + N augmented PPG curves
    2) Base dPPG (stable) + N augmented dPPG curves (stable derivative)

And shows the actual pipeline usage:
    d1, d2 = augmenter(ppg_batch)  # two dPPG views for contrastive learning
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, List

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


# -----------------------------
# Mock data generation (demo only)
# -----------------------------
def mock_ppg_pulse(T: int = 100, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T)

    # Main systolic bump (gamma-like)
    a1 = rng.uniform(1.8, 3.0)
    b1 = rng.uniform(6.0, 10.0)
    main = (t**a1) * np.exp(-b1 * t)
    main /= (main.max() + 1e-12)

    # Reflected wave (smaller, later)
    delay = rng.uniform(0.18, 0.35)
    width = rng.uniform(0.03, 0.08)
    refl_amp = rng.uniform(0.10, 0.30)
    refl = refl_amp * np.exp(-0.5 * ((t - (delay + 0.35)) / width) ** 2)

    # Decay component
    decay = rng.uniform(0.05, 0.15) * np.exp(-rng.uniform(2.0, 5.0) * t)

    ppg = main + refl + decay

    # Optional subtle notch-like dip
    if rng.random() < 0.6:
        notch_t = rng.uniform(0.45, 0.65)
        notch_w = rng.uniform(0.015, 0.035)
        notch_a = rng.uniform(0.02, 0.07)
        ppg -= notch_a * np.exp(-0.5 * ((t - notch_t) / notch_w) ** 2)

    ppg = np.clip(ppg, 0, None)
    ppg /= (ppg.max() + 1e-12)
    return ppg


# -----------------------------
# View generator
# -----------------------------
@dataclass
class PPGAugmentConfig:
    # PPG augmentations
    max_shift: int = 2
    p_shift: float = 0.8

    max_warp: float = 0.02
    p_warp: float = 0.2
    warp_knots: int = 4

    p_smooth: float = 0.6
    smooth_kernel: int = 7
    smooth_sigma: float = 1.2

    p_noise: float = 0.4
    noise_std: float = 0.002

    # Output normalization
    renorm_ppg_max1: bool = True

    # dPPG computation
    dppg_smooth_before_diff: bool = True
    dppg_smooth_kernel: int = 7
    dppg_smooth_sigma: float = 1.2

    # Robust scaling (avoid max-abs spikes)
    dppg_robust_q: float = 0.98

    eps: float = 1e-8


class PPGContrastiveViewGenerator:
    """
    Generates contrastive-ready dPPG views by augmenting PPG (physically consistent),
    then computing a stable dPPG (smooth + central diff + robust scaling).
    """

    def __init__(self, cfg: PPGAugmentConfig):
        self.cfg = cfg
        if cfg.smooth_kernel % 2 == 0 or cfg.dppg_smooth_kernel % 2 == 0:
            raise ValueError("Smooth kernel sizes must be odd.")

    @staticmethod
    def _ensure_b1t(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x.unsqueeze(1)
        if x.ndim == 3:
            return x
        raise ValueError(f"Expected [B,T] or [B,1,T], got {tuple(x.shape)}")

    def _per_sample_max1(self, x: torch.Tensor) -> torch.Tensor:
        x = self._ensure_b1t(x)
        m = x.amax(dim=-1, keepdim=True)
        return x / (m + self.cfg.eps)

    def _robust_scale_abs(self, x: torch.Tensor, q: float) -> torch.Tensor:
        x = self._ensure_b1t(x)
        s = torch.quantile(x.abs(), q, dim=-1, keepdim=True)
        return x / (s + self.cfg.eps)

    def _shift_replicate(self, x: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return x
        B, C, T = x.shape
        if shift > 0:
            pad = x[..., :1].repeat(1, 1, shift)
            return torch.cat([pad, x[..., : T - shift]], dim=-1)
        s = -shift
        pad = x[..., -1:].repeat(1, 1, s)
        return torch.cat([x[..., s:], pad], dim=-1)

    def _gaussian_kernel1d(self, k: int, sigma: float, device, dtype) -> torch.Tensor:
        half = k // 2
        xs = torch.arange(-half, half + 1, device=device, dtype=dtype)
        kern = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
        kern = kern / kern.sum()
        return kern.view(1, 1, -1)

    def _gaussian_smooth(self, x: torch.Tensor, k: int, sigma: float) -> torch.Tensor:
        w = self._gaussian_kernel1d(k, sigma, x.device, x.dtype)
        pad = k // 2
        return F.conv1d(F.pad(x, (pad, pad), mode="replicate"), w)

    def _time_warp_piecewise_linear(self, x: torch.Tensor, max_warp: float, n_knots: int) -> torch.Tensor:
        if max_warp <= 0:
            return x
        B, C, T = x.shape
        device, dtype = x.device, x.dtype

        knots = torch.linspace(0, 1, n_knots, device=device, dtype=dtype)  # [K]
        offsets = (torch.rand(B, n_knots, device=device, dtype=dtype) * 2 - 1) * max_warp
        offsets[:, 0] = 0.0
        offsets[:, -1] = 0.0
        warped_knots = (knots.unsqueeze(0) + offsets).clamp(0.0, 1.0)
        warped_knots, _ = torch.sort(warped_knots, dim=1)

        t = torch.linspace(0, 1, T, device=device, dtype=dtype).unsqueeze(0)  # [1,T]
        cmp = (knots.view(1, -1, 1) <= t.view(1, 1, -1))  # [1,K,T]
        seg_left = cmp.sum(dim=1).clamp(min=1, max=n_knots - 1) - 1  # [1,T]
        seg_left = seg_left.expand(B, -1)  # [B,T]
        seg_right = seg_left + 1

        kL = knots[seg_left]
        kR = knots[seg_right]
        wL = warped_knots.gather(1, seg_left)
        wR = warped_knots.gather(1, seg_right)

        denom = (kR - kL).clamp(min=self.cfg.eps)
        a = (t.expand(B, -1) - kL) / denom
        u = wL + a * (wR - wL)  # [B,T]

        x2 = x.unsqueeze(2)  # [B,C,1,T]
        gx = u * 2 - 1
        gy = torch.zeros_like(gx)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [B,1,T,2]
        y2 = F.grid_sample(x2, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return y2.squeeze(2)

    def augment_ppg(self, ppg_batch: torch.Tensor) -> torch.Tensor:
        """
        Return ONE augmented PPG batch. ppg_batch: [B,T] or [B,1,T] -> [B,1,T]
        """
        cfg = self.cfg
        x = self._ensure_b1t(ppg_batch)

        if cfg.renorm_ppg_max1:
            x = self._per_sample_max1(x)

        if cfg.max_shift > 0 and torch.rand(1, device=x.device).item() < cfg.p_shift:
            s = int(torch.randint(-cfg.max_shift, cfg.max_shift + 1, (1,), device=x.device).item())
            x = self._shift_replicate(x, s)

        if cfg.max_warp > 0 and torch.rand(1, device=x.device).item() < cfg.p_warp:
            x = self._time_warp_piecewise_linear(x, max_warp=cfg.max_warp, n_knots=cfg.warp_knots)

        if cfg.smooth_kernel > 1 and torch.rand(1, device=x.device).item() < cfg.p_smooth:
            x = self._gaussian_smooth(x, k=cfg.smooth_kernel, sigma=cfg.smooth_sigma)

        if cfg.noise_std > 0 and torch.rand(1, device=x.device).item() < cfg.p_noise:
            x = x + torch.randn_like(x) * cfg.noise_std

        x = torch.clamp(x, min=0.0)
        if cfg.renorm_ppg_max1:
            x = self._per_sample_max1(x)

        return x

    def stable_dppg_from_ppg(self, ppg_batch: torch.Tensor) -> torch.Tensor:
        """
        Compute stable dPPG from (possibly augmented) PPG batch.
        """
        cfg = self.cfg
        x = self._ensure_b1t(ppg_batch)

        if cfg.dppg_smooth_before_diff and cfg.dppg_smooth_kernel > 1:
            x = self._gaussian_smooth(x, k=cfg.dppg_smooth_kernel, sigma=cfg.dppg_smooth_sigma)

        # central difference kernel [-0.5, 0, 0.5]
        k = torch.tensor([[-0.5, 0.0, 0.5]], device=x.device, dtype=x.dtype).view(1, 1, 3)
        xpad = F.pad(x, (1, 1), mode="replicate")
        d = F.conv1d(xpad, k)

        d = self._robust_scale_abs(d, q=cfg.dppg_robust_q)
        return d

    def __call__(self, ppg_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Your actual contrastive pipeline call:
          d1, d2 = augmenter(ppg_batch)  -> both [B,1,T]
        """
        v1 = self.augment_ppg(ppg_batch)
        v2 = self.augment_ppg(ppg_batch)
        return self.stable_dppg_from_ppg(v1), self.stable_dppg_from_ppg(v2)

    def make_many_views(self, ppg_batch: torch.Tensor, n_views: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Create N augmented PPG views and their stable dPPG. Returns lists of length n_views.
        Each element is [B,1,T].
        """
        ppg_views = []
        dppg_views = []
        for _ in range(n_views):
            v = self.augment_ppg(ppg_batch)
            ppg_views.append(v)
            dppg_views.append(self.stable_dppg_from_ppg(v))
        return ppg_views, dppg_views


# -----------------------------
# Demo main: MANY examples + pipeline usage
# -----------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T = 100

    # One base pulse for visualization (B=1)
    base_np = mock_ppg_pulse(T=T, seed=3)
    base = torch.tensor(base_np, dtype=torch.float32, device=device).unsqueeze(0)  # [1,T]

    cfg = PPGAugmentConfig(
        max_shift=2, # Set to 0 to have every waveform start at the same place
        p_shift=0.8,
        max_warp=0.02, p_warp=0.2,         # set p_warp=0.0 to disable at first if you want
        p_smooth=0.6, smooth_kernel=7, smooth_sigma=1.2,
        p_noise=0.4, noise_std=0.002,
        dppg_smooth_before_diff=True,
        dppg_smooth_kernel=7, dppg_smooth_sigma=1.2,
        dppg_robust_q=0.98,
    )
    augmenter = PPGContrastiveViewGenerator(cfg)

    # Create MANY views for visualization
    N = 12
    ppg_views, dppg_views = augmenter.make_many_views(base, n_views=N)

    base_ppg = base[0].detach().cpu().numpy()
    base_dppg = augmenter.stable_dppg_from_ppg(base)[0, 0].detach().cpu().numpy()

    # Plot PPG: base + N views
    plt.figure(figsize=(10, 4.8))
    plt.plot(base_ppg, label="Base PPG", linewidth=2)
    for i, v in enumerate(ppg_views):
        plt.plot(v[0, 0].detach().cpu().numpy(), alpha=0.75, label=f"Aug PPG {i+1}")
    plt.title(f"PPG: base + {N} augmented views")
    plt.xlabel("Sample index")
    plt.ylabel("Amplitude (max=1)")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.show()

    # Plot dPPG: base + N views (stable)
    plt.figure(figsize=(10, 4.8))
    plt.plot(base_dppg, label="Base dPPG (stable)", linewidth=2)
    for i, d in enumerate(dppg_views):
        plt.plot(d[0, 0].detach().cpu().numpy(), alpha=0.75, label=f"Aug dPPG {i+1}")
    plt.title(f"dPPG (stable): base + {N} views (smooth + central diff + robust scaling)")
    plt.xlabel("Sample index")
    plt.ylabel("Amplitude (robust scaled)")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.show()

    # --- Example usage in your actual pipeline with a real batch ---
    # Suppose ppg_batch is [B,T] (B>1). You do:
    #
    # d1, d2 = augmenter(ppg_batch)     # both [B,1,T] ready for encoder
    # z1 = encoder(d1); z2 = encoder(d2)
    # loss_contrast = NTXent(z1, z2)
    #
    # This print is just to show shapes.
    B = 64
    ppg_batch = torch.tensor(
        np.stack([mock_ppg_pulse(T=T, seed=100+i) for i in range(B)], axis=0),
        dtype=torch.float32,
        device=device
    )  # [B,T]
    d1, d2 = augmenter(ppg_batch)
    print("Example pipeline shapes:")
    print("ppg_batch:", tuple(ppg_batch.shape), "-> d1:", tuple(d1.shape), "d2:", tuple(d2.shape))


if __name__ == "__main__":
    main()
