"""Model architectures and overlap-stitched whole-tile inference for fair registration attribution."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .alignment import PhaseCorrAlign, build_alignment_cues
from .data import ChannelNormalizer
from .shift_sim import shift_optical_with_mask


class ConvBlock(nn.Module):
    """Two-layer Conv-BN-GELU block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactUNet(nn.Module):
    """Shared lightweight 4-level U-Net decoder/encoder."""

    def __init__(self, in_ch: int, num_classes: int = 3, base_ch: int = 24) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.enc1 = ConvBlock(in_ch, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bottleneck = ConvBlock(c3, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 + c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 + c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 + c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class SAROnlyUNet(nn.Module):
    """SAR-only baseline supporting either Post-S1 only (sar_ch=2) or Pre+Post S1 (sar_ch=4)."""

    def __init__(self, sar_ch: int = 2, dem_ch: int = 0, num_classes: int = 3, base_ch: int = 24) -> None:
        super().__init__()
        self.unet = CompactUNet(sar_ch + dem_ch, num_classes=num_classes, base_ch=base_ch)

    def forward(
        self,
        sar: torch.Tensor,
        dem: torch.Tensor | None = None,
        opt: torch.Tensor | None = None,
        opt_valid: torch.Tensor | None = None,
        opt_ndwi: torch.Tensor | None = None,
        sar_vv_db: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = torch.cat([sar, dem], dim=1) if (dem is not None and dem.shape[1] > 0) else sar
        logits = self.unet(x)
        b = sar.shape[0]
        zeros = torch.zeros(b, device=sar.device, dtype=torch.float32)
        ones = torch.ones(b, device=sar.device, dtype=torch.float32)
        return logits, {"dx_hat": zeros, "dy_hat": zeros, "align_conf": ones}


class NaiveFusionUNet(nn.Module):
    """Direct input concatenation baseline without gated alignment."""

    def __init__(
        self,
        sar_ch: int = 2,
        opt_ch: int = 6,
        dem_ch: int = 0,
        num_classes: int = 3,
        base_ch: int = 24,
    ) -> None:
        super().__init__()
        self.unet = CompactUNet(sar_ch + opt_ch + 1 + dem_ch, num_classes=num_classes, base_ch=base_ch)

    def forward(
        self,
        sar: torch.Tensor,
        dem: torch.Tensor | None,
        opt: torch.Tensor,
        opt_valid: torch.Tensor,
        opt_ndwi: torch.Tensor | None = None,
        sar_vv_db: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = [sar, opt * opt_valid, opt_valid]
        if dem is not None and dem.shape[1] > 0:
            parts.append(dem)
        logits = self.unet(torch.cat(parts, dim=1))
        b = sar.shape[0]
        zeros = torch.zeros(b, device=sar.device, dtype=torch.float32)
        ones = torch.ones(b, device=sar.device, dtype=torch.float32)
        return logits, {"dx_hat": zeros, "dy_hat": zeros, "align_conf": ones}


class DualStreamFloodNet(nn.Module):
    """Unified dual-stream architecture for controlled 2x2 (Align ON/OFF x Jitter ON/OFF) attribution."""

    def __init__(
        self,
        sar_ch: int = 2,
        opt_ch: int = 6,
        dem_ch: int = 0,
        num_classes: int = 3,
        base_ch: int = 24,
        max_shift: int = 8,
        enable_align: bool = True,
    ) -> None:
        super().__init__()
        self.enable_align = enable_align
        self.aligner = PhaseCorrAlign(max_shift=max_shift)
        self.sar_stem = nn.Sequential(
            nn.Conv2d(sar_ch + dem_ch, base_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch // 2),
            nn.GELU(),
        )
        self.opt_stem = nn.Sequential(
            nn.Conv2d(opt_ch + 1, base_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch // 2),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(base_ch + 1, base_ch // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_ch // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.unet = CompactUNet(base_ch, num_classes=num_classes, base_ch=base_ch)

    def forward(
        self,
        sar: torch.Tensor,
        dem: torch.Tensor | None,
        opt: torch.Tensor,
        opt_valid: torch.Tensor,
        opt_ndwi: torch.Tensor,
        sar_vv_db: torch.Tensor,
        precomputed_align: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        use_gate_Warp_override: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        do_align = self.enable_align if use_gate_Warp_override is None else use_gate_Warp_override
        b = sar.shape[0]
        opt_aligned, valid_aligned = opt, opt_valid
        if precomputed_align is not None:
            dx_hat, dy_hat, align_conf = precomputed_align
        elif do_align:
            cues = build_alignment_cues(opt_ndwi, sar_vv_db, opt_valid=opt_valid)
            dx_hat, dy_hat, align_conf = self.aligner.estimate_shift(*cues)
        else:
            dx_hat = torch.zeros(b, device=sar.device, dtype=torch.float32)
            dy_hat = torch.zeros_like(dx_hat)
            align_conf = torch.ones_like(dx_hat)
        if do_align:
            w_align = ((align_conf - 0.45) / 0.25).clamp(0.0, 1.0)
            pairs = [shift_optical_with_mask(opt[i], opt_valid[i], -float(w_align[i] * dx_hat[i]),
                                             -float(w_align[i] * dy_hat[i])) for i in range(b)]
            opt_aligned = torch.stack([p[0] for p in pairs])
            valid_aligned = torch.stack([p[1] for p in pairs])

        sar_in = torch.cat([sar, dem], dim=1) if (dem is not None and dem.shape[1] > 0) else sar
        f_sar = self.sar_stem(sar_in)
        f_opt = self.opt_stem(torch.cat([opt_aligned * valid_aligned, valid_aligned], dim=1))
        conf_map = align_conf.view(-1, 1, 1, 1).expand(-1, 1, sar.shape[2], sar.shape[3])
        gate_w = self.gate(torch.cat([f_sar, f_opt, conf_map], dim=1)) * valid_aligned
        logits = self.unet(torch.cat([f_sar, f_opt * gate_w], dim=1))
        return logits, {"dx_hat": dx_hat, "dy_hat": dy_hat, "align_conf": align_conf}


# Backwards-compatible aliases
RegCalFloodNet = DualStreamFloodNet


class GatedNoAlignUNet(DualStreamFloodNet):
    def __init__(self, sar_ch: int = 2, opt_ch: int = 6, dem_ch: int = 0, num_classes: int = 3, base_ch: int = 24) -> None:
        super().__init__(sar_ch=sar_ch, opt_ch=opt_ch, dem_ch=dem_ch, num_classes=num_classes, base_ch=base_ch, enable_align=False)


class ResNet34UNet(nn.Module):
    """Heavyweight ResNet-34 encoder baseline for Colab Pro benchmarking."""

    def __init__(self, sar_ch: int = 2, opt_ch: int = 6, dem_ch: int = 0, num_classes: int = 3) -> None:
        super().__init__()
        from torchvision.models import resnet34

        enc = resnet34(weights=None)
        in_ch = sar_ch + opt_ch + 1 + dem_ch
        self.full_stem = ConvBlock(in_ch, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, stride=2, padding=1, bias=False),
            enc.bn1,
            enc.relu,
        )
        self.layer1 = enc.layer1
        self.layer2 = enc.layer2
        self.layer3 = enc.layer3
        self.layer4 = enc.layer4
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(
        self,
        sar: torch.Tensor,
        dem: torch.Tensor | None,
        opt: torch.Tensor,
        opt_valid: torch.Tensor,
        opt_ndwi: torch.Tensor | None = None,
        sar_vv_db: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = [sar, opt * opt_valid, opt_valid]
        if dem is not None and dem.shape[1] > 0:
            parts.append(dem)
        x = torch.cat(parts, dim=1)
        e0 = self.full_stem(x)
        e1 = self.layer1(self.stem(x))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)
        d4 = self.dec4(torch.cat([self.up4(e4), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e0], dim=1))
        logits = self.head(d1)
        b = sar.shape[0]
        zeros = torch.zeros(b, device=sar.device, dtype=torch.float32)
        ones = torch.ones(b, device=sar.device, dtype=torch.float32)
        return logits, {"dx_hat": zeros, "dy_hat": zeros, "align_conf": ones}


def _cosine_window_2d(ps: int) -> np.ndarray:
    w1 = np.hanning(ps + 2)[1:-1].astype(np.float32)
    w2 = np.outer(w1, w1)
    return np.maximum(w2, 1e-3).astype(np.float32)


@torch.no_grad()
def predict_whole_tile_stitched(
    model: nn.Module,
    tile: dict[str, Any],
    normalizer: ChannelNormalizer,
    device: torch.device,
    dx_inject: float = 0.0,
    dy_inject: float = 0.0,
    align_mode: str = "model_default",
    patch_size: int = 256,
    stride: int = 192,
    batch_size: int = 8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run whole-tile alignment + overlap-stitched 1024x1024 inference with zero gaps.

    align_mode:
        - "model_default": uses model.enable_align (whole-tile PhaseCorrAlign if True)
        - "force_align_on": forces whole-tile PhaseCorrAlign warp regardless of model.enable_align
        - "force_align_on_conf1": forces whole-tile PhaseCorrAlign warp with gate confidence locked to 1.0
        - "force_align_off": disables warp even if model.enable_align is True
        - "known_inverse": warps optical by exact (-dx_inject, -dy_inject) (alias: "oracle_inverse")
    """
    from .shift_sim import apply_whole_tile_optical_shift

    if align_mode == "oracle_inverse":
        align_mode = "known_inverse"

    if not (0 < stride <= patch_size) or batch_size <= 0:
        raise ValueError("Require positive batch size and 0 < stride <= patch size")
    factor = 16 if isinstance(model, ResNet34UNet) else 8 if isinstance(
        model, (DualStreamFloodNet, SAROnlyUNet, NaiveFusionUNet)) else 1
    if patch_size % factor:
        raise ValueError(f"This model requires patch sizes divisible by {factor}")
    model.eval()
    sar_n, opt_n, dem_n = normalizer.transform_arrays(tile["sar"], tile["opt"], tile.get("dem"))
    _, height, width = sar_n.shape
    if min(height, width) <= 0:
        raise ValueError("Cannot stitch an empty tile")

    opt_t = torch.from_numpy(opt_n).unsqueeze(0).to(device)
    ov_t = torch.from_numpy(tile["opt_valid"]).unsqueeze(0).to(device)
    ndwi_t = torch.from_numpy(tile["opt_ndwi"]).unsqueeze(0).to(device)
    vv_t = torch.from_numpy(tile["sar_vv_db"]).unsqueeze(0).to(device)

    if dx_inject != 0.0 or dy_inject != 0.0:
        opt_t, ov_t, ndwi_t = apply_whole_tile_optical_shift(opt_t, ov_t, ndwi_t, dx_inject, dy_inject)

    dx_hat_f, dy_hat_f, conf_f = 0.0, 0.0, 1.0
    applied_dx, applied_dy = 0.0, 0.0

    aligner = getattr(model, "aligner", None)
    if aligner is not None:
        oc, sc = build_alignment_cues(ndwi_t, vv_t, opt_valid=ov_t)
        dx_est, dy_est, cf_est = aligner.estimate_shift(oc, sc)
        dx_hat_f = float(dx_est.item())
        dy_hat_f = float(dy_est.item())
        conf_f = float(cf_est.item())

    do_warp = False
    if align_mode == "model_default":
        do_warp = bool(getattr(model, "enable_align", False))
    elif align_mode in ("force_align_on", "force_align_on_conf1", "known_inverse"):
        do_warp = True
    elif align_mode == "force_align_off":
        do_warp = False
    else:
        raise ValueError(f"Unknown align_mode: {align_mode}")

    if do_warp:
        if align_mode == "known_inverse":
            applied_dx, applied_dy = -float(dx_inject), -float(dy_inject)
            conf_used = 1.0
        elif align_mode == "force_align_on_conf1":
            w_a = float(min(1.0, max(0.0, (conf_f - 0.45) / 0.25)))
            applied_dx, applied_dy = -w_a * dx_hat_f, -w_a * dy_hat_f
            conf_used = 1.0
        else:
            w_a = float(min(1.0, max(0.0, (conf_f - 0.45) / 0.25)))
            applied_dx, applied_dy = -w_a * dx_hat_f, -w_a * dy_hat_f
            conf_used = conf_f
        opt_t, ov_t, ndwi_t = apply_whole_tile_optical_shift(opt_t, ov_t, ndwi_t, applied_dx, applied_dy)
    else:
        conf_used = conf_f if getattr(model, "enable_align", False) else 1.0

    opt_w = opt_t.squeeze(0).cpu().numpy()
    ov_w = ov_t.squeeze(0).cpu().numpy()
    ndwi_w = ndwi_t.squeeze(0).cpu().numpy()

    h, w = max(height, patch_size), max(width, patch_size)
    vv_w = tile["sar_vv_db"]
    if (h, w) != (height, width):
        pad = ((0, 0), (0, h - height), (0, w - width))
        sar_n = np.pad(sar_n, pad, mode="edge")
        vv_w = np.pad(vv_w, pad, mode="edge")
        if dem_n is not None:
            dem_n = np.pad(dem_n, pad, mode="edge")
        opt_w, ov_w, ndwi_w = (np.pad(x, pad) for x in (opt_w, ov_w, ndwi_w))

    ys = list(range(0, h - patch_size + 1, stride))
    if ys[-1] != h - patch_size:
        ys.append(h - patch_size)
    xs = list(range(0, w - patch_size + 1, stride))
    if xs[-1] != w - patch_size:
        xs.append(w - patch_size)

    coords = [(y0, x0) for y0 in ys for x0 in xs]
    win_wt = _cosine_window_2d(patch_size)
    logits_acc = np.zeros((3, h, w), dtype=np.float32)
    weight_acc = np.zeros((1, h, w), dtype=np.float32)

    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i : i + batch_size]
        sar_b = torch.from_numpy(np.stack([sar_n[:, y : y + patch_size, x : x + patch_size] for y, x in batch_coords])).to(device)
        opt_b = torch.from_numpy(np.stack([opt_w[:, y : y + patch_size, x : x + patch_size] for y, x in batch_coords])).to(device)
        ov_b = torch.from_numpy(np.stack([ov_w[:, y : y + patch_size, x : x + patch_size] for y, x in batch_coords])).to(device)
        ndwi_b = torch.from_numpy(np.stack([ndwi_w[:, y : y + patch_size, x : x + patch_size] for y, x in batch_coords])).to(device)
        vv_b = torch.from_numpy(np.stack([vv_w[:, y : y + patch_size, x : x + patch_size] for y, x in batch_coords])).to(device)
        dem_b = (
            torch.from_numpy(np.stack([dem_n[:, y : y + patch_size, x : x + patch_size] for y, x in batch_coords])).to(device)
            if dem_n is not None
            else None
        )

        if isinstance(model, DualStreamFloodNet):
            b_cur = sar_b.shape[0]
            precomp = (
                torch.zeros(b_cur, device=device, dtype=torch.float32),
                torch.zeros(b_cur, device=device, dtype=torch.float32),
                torch.full((b_cur,), conf_used, device=device, dtype=torch.float32),
            )
            # Optical tensor was already warped/kept at whole-tile level above; pass use_gate_Warp_override=False
            lg, _ = model(sar_b, dem_b, opt_b, ov_b, ndwi_b, vv_b, precomputed_align=precomp, use_gate_Warp_override=False)
        else:
            lg, _ = model(sar_b, dem_b, opt_b, ov_b, ndwi_b, vv_b)

        lg_np = lg.cpu().numpy()
        for k_idx, (y, x) in enumerate(batch_coords):
            logits_acc[:, y : y + patch_size, x : x + patch_size] += lg_np[k_idx] * win_wt[None, :, :]
            weight_acc[:, y : y + patch_size, x : x + patch_size] += win_wt[None, :, :]

    if not np.all(weight_acc > 0):
        raise RuntimeError("Uncovered pixels in overlap stitching")
    logits_full = (logits_acc / weight_acc)[:, :height, :width]
    if not np.isfinite(logits_full).all():
        raise ValueError("Non-finite stitched logits")
    return logits_full, {
        "dx_hat": dx_hat_f,
        "dy_hat": dy_hat_f,
        "align_conf": conf_f,
        "applied_dx": applied_dx,
        "applied_dy": applied_dy,
    }
