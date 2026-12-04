"""Simulate optical displacements with balanced opposite direction pairs and optical validity masking."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

OPPOSITE_DIRECTION_PAIRS_DEG = (30.0, 210.0, 120.0, 300.0)


def get_direction_vectors(
    mag_px: float,
    dirs_deg: tuple[float, ...] = OPPOSITE_DIRECTION_PAIRS_DEG,
) -> list[tuple[float, float, float]]:
    """Return list of (angle_deg, dx_px, dy_px); returns single zero vector when mag_px == 0."""
    if mag_px == 0.0:
        return [(0.0, 0.0, 0.0)]
    out: list[tuple[float, float, float]] = []
    for deg in dirs_deg:
        rad = math.radians(float(deg))
        out.append((float(deg), float(mag_px * math.cos(rad)), float(mag_px * math.sin(rad))))
    return out


def get_multidir_shift(mag_px: float, tile_idx: int) -> tuple[float, float]:
    """Deterministic single-direction helper for a tile index (not used in reported multi-direction runs)."""
    if mag_px == 0.0:
        return 0.0, 0.0
    ang = math.radians(OPPOSITE_DIRECTION_PAIRS_DEG[tile_idx % len(OPPOSITE_DIRECTION_PAIRS_DEG)])
    return float(mag_px * math.cos(ang)), float(mag_px * math.sin(ang))


def apply_optical_shift(
    tensor: torch.Tensor,
    dx_px: float,
    dy_px: float,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Shift a 3D (C, H, W) or 4D (B, C, H, W) tensor by (+dx_px, +dy_px) pixels."""
    if tensor.ndim not in (3, 4) or min(tensor.shape[-2:]) < 1:
        raise ValueError("Expected a nonempty CHW or BCHW grid")
    if not math.isfinite(dx_px) or not math.isfinite(dy_px):
        raise ValueError("Shift must be finite")
    if not tensor.is_floating_point() and mode != "nearest":
        raise ValueError("Continuous interpolation requires a floating point tensor")
    if dx_px == 0.0 and dy_px == 0.0:
        return tensor.clone()

    squeeze = False
    if tensor.ndim == 3:
        x = tensor.unsqueeze(0)
        squeeze = True
    elif tensor.ndim == 4:
        x = tensor
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")

    b, _, h, w = x.shape
    dtype = x.dtype
    device = x.device

    tx = 2.0 * float(dx_px) / float(w)
    ty = 2.0 * float(dy_px) / float(h)

    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (2.0 / h) - 1.0
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (2.0 / w) - 1.0
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([grid_x - tx, grid_y - ty], dim=-1).unsqueeze(0).expand(b, h, w, 2)

    out = F.grid_sample(
        x.float(),
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    ).to(dtype=dtype)

    return out.squeeze(0) if squeeze else out


def apply_whole_tile_optical_shift(
    opt: torch.Tensor,
    opt_valid: torch.Tensor,
    opt_ndwi: torch.Tensor,
    dx_px: float,
    dy_px: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shift full-tile optical imagery and mark out-of-footprint border pixels invalid (zeros)."""
    features = torch.cat([opt, opt_ndwi], dim=-3)
    shifted, valid = shift_optical_with_mask(features, opt_valid, dx_px, dy_px)
    return shifted[..., :-1, :, :], valid, shifted[..., -1:, :, :]


def shift_optical_with_mask(features, valid, dx_px, dy_px):
    """Require every contributing bilinear neighbour to be inside and observed."""
    mask = valid > 0.5
    clean = torch.where(mask, features, 0.0)
    out = apply_optical_shift(clean, dx_px, dy_px, padding_mode="zeros")
    for axis, delta in ((-1, dx_px), (-2, dy_px)):
        if delta == 0:
            continue
        n = mask.shape[axis]
        idx = torch.arange(n, device=mask.device)
        lo = idx - math.ceil(delta)
        hi = idx - math.floor(delta)
        inside = (lo >= 0) & (hi < n)
        shape = [1] * mask.ndim
        shape[axis] = n
        keep = mask.index_select(axis, lo.clamp(0, n - 1))
        if math.ceil(delta) != math.floor(delta):
            keep &= mask.index_select(axis, hi.clamp(0, n - 1))
        mask = keep & inside.view(shape)
    return torch.where(mask, out, 0.0), mask.to(features.dtype)


def apply_synthetic_cloud_block(
    s2_tensor: torch.Tensor,
    valid_mask: torch.Tensor,
    cloud_frac: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Occlude rectangular cloud patches on pre-event optical imagery and update optical validity mask."""
    if cloud_frac <= 0.0:
        return s2_tensor, valid_mask

    b, _, h, w = s2_tensor.shape
    mask = valid_mask.clone()
    total_area = h * w
    target_area = int(round(float(cloud_frac) * total_area))

    for i in range(b):
        covered = 0
        attempts = 0
        while covered < target_area and attempts < 20:
            attempts += 1
            patch_h = int(torch.randint(max(16, h // 8), max(17, h // 2), (1,), generator=generator).item())
            patch_w = int(torch.randint(max(16, w // 8), max(17, w // 2), (1,), generator=generator).item())
            y0 = int(torch.randint(0, max(1, h - patch_h + 1), (1,), generator=generator).item())
            x0 = int(torch.randint(0, max(1, w - patch_w + 1), (1,), generator=generator).item())
            mask[i, 0, y0 : y0 + patch_h, x0 : x0 + patch_w] = 0.0
            covered = int((mask[i, 0] == 0.0).sum().item())

    return s2_tensor * mask, mask
