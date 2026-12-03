"""Cross-modal optical-SAR spatial registration via whitened phase correlation and residual refinement."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F



def _sobel_mag(x: torch.Tensor) -> torch.Tensor:
    """Compute Sobel gradient magnitude for a (B, 1, H, W) tensor."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def build_alignment_cues(
    opt_ndwi: torch.Tensor,
    sar_vv_db: torch.Tensor,
    opt_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct speckle-damped structural shoreline/gradient cues for optical-SAR phase correlation.

    Args:
        opt_ndwi: (B, 1, H, W) pre-event normalized difference water index (or optical structure).
        sar_vv_db: (B, 1, H, W) post-event SAR VV backscatter in dB (or pre/post water proxy).
        opt_valid: Optional (B, 1, H, W) clear-sky validity mask in [0, 1].
    """
    def cue(x, observed, polarity, min_std):
        x = x.float()
        observed = observed & torch.isfinite(x)
        x = torch.where(observed, x, 0.0)
        # A Sobel edge on a 3x3 average depends on a 5x5 input neighbourhood.
        invalid = F.pad((~observed).float(), (2, 2, 2, 2), mode="replicate")
        support = F.max_pool2d(invalid, 5, stride=1) == 0
        count = support.sum((-2, -1), keepdim=True).clamp_min(1)
        smooth = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)

        def standardize(t):
            centred = torch.where(support, t - (t * support).sum((-2, -1), keepdim=True) / count, 0.0)
            std = (centred.square().sum((-2, -1), keepdim=True) / count).sqrt()
            return centred / std.clamp_min(1e-4), std

        intensity, raw_std = standardize(smooth)
        edge, _ = standardize(_sobel_mag(smooth))
        usable = (raw_std > min_std) & (count >= 9)
        return torch.where(usable, 0.65 * edge + polarity * 0.35 * intensity, 0.0)

    clear = torch.ones_like(opt_ndwi, dtype=torch.bool) if opt_valid is None else opt_valid > 0.5
    return cue(opt_ndwi, clear, 1, 1e-5), cue(sar_vv_db, torch.isfinite(sar_vv_db), -1, 1e-4)


class PhaseCorrAlign(nn.Module):
    """Band-limited whitened phase correlation with sub-pixel parabolic peak estimation."""

    def __init__(self, max_shift: int = 8, eps_rel: float = 0.05) -> None:
        super().__init__()
        if max_shift < 0 or not math.isfinite(eps_rel) or eps_rel <= 0:
            raise ValueError("Phase correlation requires nonnegative search radius and positive damping")
        self.max_shift = int(max_shift)
        self.eps_rel = float(eps_rel)

    @torch.no_grad()
    def estimate_shift(
        self,
        opt_cue: torch.Tensor,
        sar_cue: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate (dx_px, dy_px) of opt_cue relative to sar_cue plus peak confidence r in [0, 1].

        Positive dx_px means opt_cue is shifted right relative to sar_cue;
        warping opt by (-dx_px, -dy_px) brings it back into alignment with sar_cue.
        """
        if opt_cue.shape != sar_cue.shape or opt_cue.ndim != 4 or opt_cue.shape[1] != 1:
            raise ValueError("Expected equally shaped Bx1xHxW cues")
        b, _, h, w = opt_cue.shape
        device = opt_cue.device
        zeros = torch.zeros(b, device=device, dtype=torch.float32)
        if min(h, w) < 6 or self.max_shift == 0:
            return zeros.clone(), zeros.clone(), zeros
        usable = torch.ones(b, device=device, dtype=torch.bool)
        for cue in (opt_cue, sar_cue):
            usable &= torch.isfinite(cue).all(dim=(1, 2, 3)) & (cue.float().std(dim=(1, 2, 3), unbiased=False) > 1e-6)
        if not usable.any():
            return zeros.clone(), zeros.clone(), zeros

        win_y = torch.hann_window(h, device=device, dtype=torch.float32)
        win_x = torch.hann_window(w, device=device, dtype=torch.float32)
        win = (win_y[:, None] * win_x[None, :]).view(1, 1, h, w)

        opt_w = (opt_cue.float() - opt_cue.float().mean(dim=(-2, -1), keepdim=True)) * win
        sar_w = (sar_cue.float() - sar_cue.float().mean(dim=(-2, -1), keepdim=True)) * win

        f_opt = torch.fft.rfft2(opt_w.squeeze(1))
        f_sar = torch.fft.rfft2(sar_w.squeeze(1))

        cross = f_sar * torch.conj(f_opt)
        mag = torch.abs(cross)
        # Damped whitening prevents pure high-frequency SAR speckle amplification
        eps = self.eps_rel * mag.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        cross_norm = cross / (mag + eps)

        # Mild Gaussian low-pass weighting in frequency space
        fy = torch.fft.fftfreq(h, device=device)[:, None]
        fx = torch.fft.rfftfreq(w, device=device)[None, :]
        lpf = torch.exp(-0.5 * ((fy / 0.25) ** 2 + (fx / 0.25) ** 2))
        cc = torch.fft.irfft2(cross_norm * lpf.unsqueeze(0), s=(h, w))
        cc = torch.fft.fftshift(cc, dim=(-2, -1))

        cy, cx = h // 2, w // 2
        m = min(self.max_shift, cy - 2, cx - 2)
        sub = cc[:, cy - m : cy + m + 1, cx - m : cx + m + 1]  # (B, 2m+1, 2m+1)
        win_side = 2 * m + 1

        flat_idx = sub.reshape(b, -1).argmax(dim=-1)
        iy = flat_idx // win_side
        ix = flat_idx % win_side

        dx_out = torch.zeros(b, device=device, dtype=torch.float32)
        dy_out = torch.zeros(b, device=device, dtype=torch.float32)
        conf_out = torch.zeros(b, device=device, dtype=torch.float32)

        for i in range(b):
            if not usable[i] or not torch.isfinite(sub[i]).all() or sub[i].amax() - sub[i].amin() <= 1e-8:
                continue
            yi = int(iy[i].item())
            xi = int(ix[i].item())
            peak = sub[i, yi, xi]

            # Parabolic sub-pixel interpolation clamped to [-0.5, 0.5]
            sub_x = 0.0
            if 0 < xi < win_side - 1:
                l_val = sub[i, yi, xi - 1]
                r_val = sub[i, yi, xi + 1]
                denom = l_val - 2.0 * peak + r_val
                if torch.abs(denom) > 1e-8:
                    sub_x = float(torch.clamp(0.5 * (l_val - r_val) / denom, -0.5, 0.5).item())

            sub_y = 0.0
            if 0 < yi < win_side - 1:
                u_val = sub[i, yi - 1, xi]
                d_val = sub[i, yi + 1, xi]
                denom = u_val - 2.0 * peak + d_val
                if torch.abs(denom) > 1e-8:
                    sub_y = float(torch.clamp(0.5 * (u_val - d_val) / denom, -0.5, 0.5).item())

            dx_out[i] = -(float(xi - m) + sub_x)
            dy_out[i] = -(float(yi - m) + sub_y)

            # Compute PSR over the full correlation plane outside a 5x5 peak neighborhood
            gy = cy - m + yi
            gx = cx - m + xi
            plane = cc[i]
            mask = torch.ones_like(plane, dtype=torch.bool)
            mask[max(0, gy - 2) : min(h, gy + 3), max(0, gx - 2) : min(w, gx + 3)] = False
            bg = plane[mask]
            bg_mean = bg.mean()
            bg_std = bg.std(unbiased=False).clamp_min(1e-6)
            psr = (peak - bg_mean) / bg_std
            conf_out[i] = torch.sigmoid((psr - 4.0) * 0.4)

        return dx_out, dy_out, conf_out

    def forward(
        self,
        opt_tensor: torch.Tensor,
        opt_cue: torch.Tensor,
        sar_cue: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate optical-SAR offset and unwarp opt_tensor in a single batched grid_sample."""
        dx_hat, dy_hat, conf = self.estimate_shift(opt_cue, sar_cue)
        w_align = ((conf - 0.45) / 0.25).clamp(0.0, 1.0)

        b, _, h, w = opt_tensor.shape
        device = opt_tensor.device
        dtype = opt_tensor.dtype

        tx = (2.0 * (-w_align * dx_hat) / float(w)).view(b, 1, 1)
        ty = (2.0 * (-w_align * dy_hat) / float(h)).view(b, 1, 1)

        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (2.0 / h) - 1.0
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (2.0 / w) - 1.0
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([grid_x.unsqueeze(0) - tx, grid_y.unsqueeze(0) - ty], dim=-1)

        aligned = F.grid_sample(
            opt_tensor.float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).to(dtype=dtype)
        return aligned, dx_hat, dy_hat, conf
