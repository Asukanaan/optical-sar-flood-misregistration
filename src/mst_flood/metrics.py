"""Euclidean boundary F1, shoreline distance-band FP decomposition, and snapshot/component aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

PIXEL_AREA_KM2_10M = 1e-4
DISTANCE_TOL_M = 1e-4  # Allow sub-millimetre roundoff in nominal grid spacing.

DISTANCE_BANDS_M = (
    ("0_10m", 0.0, 10.0),
    ("10_20m", 10.0, 20.0),
    ("20_30m", 20.0, 30.0),
    ("30_40m", 30.0, 40.0),
    ("40_50m", 40.0, 50.0),
    ("50_60m", 50.0, 60.0),
    ("gt60m", 60.0, float("inf")),
)


def _extract_interior_boundary(mask: np.ndarray, valid_inner: np.ndarray) -> np.ndarray:
    """Extract class boundaries strictly inside valid pixels, excluding nodata/border edges."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=1)
    return mask & (~eroded) & valid_inner


@dataclass(frozen=True)
class _ReferenceBoundary:
    mask: np.ndarray
    within_tolerance: np.ndarray | None


def _prepare_boundary(
    true_bin: np.ndarray, valid_inner: np.ndarray, tol_m: float, gsd_m: float,
) -> _ReferenceBoundary:
    mask = _extract_interior_boundary(true_bin, valid_inner)
    near = (distance_transform_edt(~mask) * gsd_m <= tol_m + DISTANCE_TOL_M) if mask.any() else None
    return _ReferenceBoundary(mask, near)


def _score_boundary(
    pred_bin: np.ndarray, valid_inner: np.ndarray, reference: _ReferenceBoundary,
    tol_m: float, gsd_m: float,
) -> tuple[float, bool]:
    pred_boundary = _extract_interior_boundary(pred_bin, valid_inner)
    has_prediction = pred_boundary.any()
    if reference.within_tolerance is None:
        return (0.0, False) if has_prediction else (float("nan"), True)
    if not has_prediction:
        return 0.0, False
    dist_to_prediction = distance_transform_edt(~pred_boundary) * gsd_m
    prec = float(reference.within_tolerance[pred_boundary].mean())
    rec = float((dist_to_prediction[reference.mask] <= tol_m + DISTANCE_TOL_M).mean())
    f1 = 0.0 if (prec + rec) == 0.0 else float(2.0 * prec * rec / (prec + rec))
    return f1, False


def compute_euclidean_boundary_f1(
    pred_bin: np.ndarray,
    true_bin: np.ndarray,
    valid_mask: np.ndarray,
    tol_m: float = 30.0,
    gsd_m: float = 10.0,
) -> tuple[float, bool]:
    """Exact metric Euclidean boundary F1 excluding nodata edges; returns NaN on double-empty."""
    if not np.isfinite(gsd_m) or gsd_m <= 0 or not np.isfinite(tol_m) or tol_m < 0:
        raise ValueError("Invalid boundary scale or tolerance")
    if pred_bin.shape != true_bin.shape or pred_bin.shape != valid_mask.shape:
        raise ValueError("Boundary masks must share a grid")
    valid_inner = binary_erosion(valid_mask, structure=np.ones((3, 3), bool), border_value=0)
    reference = _prepare_boundary(true_bin & valid_mask, valid_inner, tol_m, gsd_m)
    return _score_boundary(pred_bin & valid_mask, valid_inner, reference, tol_m, gsd_m)


@dataclass(frozen=True)
class MechanismReference:
    """Reference-only masks and boundaries shared by predictions of the same tile."""

    labels: np.ndarray
    margin: int
    valid: np.ndarray
    valid_inner: np.ndarray
    true_flood: np.ndarray
    true_perm: np.ndarray
    true_bg: np.ndarray
    eligible_perm: np.ndarray
    eligible_perm_60m: np.ndarray
    bands: tuple[tuple[str, np.ndarray, int], ...]
    perm_boundary: _ReferenceBoundary
    flood_boundary: _ReferenceBoundary
    gsd_m: float


def prepare_mechanism_reference(
    label_full: np.ndarray, margin: int = 8, gsd_m: float = 10.0,
) -> MechanismReference:
    if label_full.ndim != 2 or not isinstance(margin, (int, np.integer)) or not 0 <= 2 * margin < min(label_full.shape):
        raise ValueError("Invalid margin or empty label grid")
    if not np.isfinite(gsd_m) or gsd_m <= 0 or not np.isin(label_full, (0, 1, 2, 255)).all():
        raise ValueError("Invalid GSD or label code")
    labels = label_full.copy()
    valid = labels != 255
    if margin:
        valid[:margin, :] = valid[-margin:, :] = False
        valid[:, :margin] = valid[:, -margin:] = False
    true_flood = (label_full == 2) & valid
    true_perm = (label_full == 1) & valid
    true_bg = (label_full == 0) & valid

    # Permanent-water support excludes pixels within 60 m of nodata (tolerant to nominal 10 m float rounding).
    nodata = label_full == 255
    support = valid.copy()
    if nodata.any():
        support &= (distance_transform_edt(~nodata) * gsd_m) > 60.0 + DISTANCE_TOL_M
    perm_full = label_full == 1
    eligible_perm = perm_full & support
    if (~perm_full).any():
        dist_in_perm_m = distance_transform_edt(perm_full) * gsd_m
    else:
        dist_in_perm_m = np.full(label_full.shape, 1e9, dtype=np.float64)
    eligible_perm_60m = eligible_perm & (dist_in_perm_m <= 60.0 + DISTANCE_TOL_M)
    bands = []
    for name, lower, upper in DISTANCE_BANDS_M:
        if lower == 0.0:
            mask = eligible_perm & (dist_in_perm_m <= upper + DISTANCE_TOL_M)
        elif np.isinf(upper):
            mask = eligible_perm & (dist_in_perm_m > lower + DISTANCE_TOL_M)
        else:
            mask = eligible_perm & (dist_in_perm_m > lower + DISTANCE_TOL_M) & (dist_in_perm_m <= upper + DISTANCE_TOL_M)
        bands.append((name, mask, int(mask.sum())))

    valid_inner = binary_erosion(valid, structure=np.ones((3, 3), bool), border_value=0)
    ref = MechanismReference(
        labels=labels, margin=margin, valid=valid,
        valid_inner=valid_inner,
        true_flood=true_flood,
        true_perm=true_perm,
        true_bg=true_bg,
        eligible_perm=eligible_perm,
        eligible_perm_60m=eligible_perm_60m,
        bands=tuple(bands),
        perm_boundary=_prepare_boundary(true_perm, valid_inner, 30.0, gsd_m),
        flood_boundary=_prepare_boundary(true_flood, valid_inner, 30.0, gsd_m),
        gsd_m=gsd_m,
    )
    for arr in (labels, valid, valid_inner, true_flood, true_perm, true_bg, eligible_perm, eligible_perm_60m,
                *(band[1] for band in bands), ref.perm_boundary.mask, ref.perm_boundary.within_tolerance,
                ref.flood_boundary.mask, ref.flood_boundary.within_tolerance):
        if arr is not None:
            arr.setflags(write=False)
    return ref


def compute_mechanism_metrics(
    logits_full: np.ndarray,
    label_full: np.ndarray,
    native_flood_mask: np.ndarray | None = None,
    margin: int | None = None,
    gsd_m: float | None = None,
    pixel_area_km2: float = PIXEL_AREA_KM2_10M,
    *,
    reference: MechanismReference | None = None,
) -> dict[str, Any]:
    """Compute exact metrics, optionally reusing reference data for the same labels, margin, and scale."""
    if logits_full.shape != (3, *label_full.shape) or not np.isfinite(logits_full).all():
        raise ValueError("Expected three finite logit planes on the label grid")
    if not np.isfinite(pixel_area_km2) or pixel_area_km2 <= 0:
        raise ValueError("Invalid pixel area")
    if native_flood_mask is not None:
        if native_flood_mask.shape != label_full.shape or native_flood_mask.dtype != np.bool_:
            raise ValueError("Native flood mask must be boolean on the label grid")
    if reference is None:
        reference = prepare_mechanism_reference(label_full, 8 if margin is None else margin,
                                                10.0 if gsd_m is None else gsd_m)
    elif ((margin is not None and margin != reference.margin)
          or (gsd_m is not None and gsd_m != reference.gsd_m)
          or not np.array_equal(label_full, reference.labels)):
        raise ValueError("Reference labels, margin or GSD mismatch")
    valid = reference.valid
    true_flood = reference.true_flood
    true_perm = reference.true_perm
    pred = logits_full.argmax(axis=0)
    flood_pred = (pred == 2) & valid
    perm_pred = (pred == 1) & valid

    perm_fp_px = int((flood_pred & true_perm).sum())
    bg_fp_px = int((flood_pred & reference.true_bg).sum())
    fp_px = perm_fp_px + bg_fp_px
    fn_px = int((~flood_pred & true_flood).sum())
    tp_px = int((flood_pred & true_flood).sum())
    true_flood_px = int(true_flood.sum())
    pred_flood_px = int(flood_pred.sum())
    valid_px = int(valid.sum())

    band_counts: dict[str, int] = {}
    for name, mask, count in reference.bands:
        band_counts[f"elig_perm_{name}_px"] = count
        band_counts[f"perm_fp_{name}_px"] = int((flood_pred & mask).sum())

    new_perm_fp_px = 0
    new_perm_fp_60m_px = 0
    if native_flood_mask is not None:
        new_fp = (~native_flood_mask) & flood_pred & reference.eligible_perm
        new_perm_fp_px = int(new_fp.sum())
        new_perm_fp_60m_px = int((new_fp & reference.eligible_perm_60m).sum())

    def _iou(pm: np.ndarray, tm: np.ndarray) -> float:
        inter = float((pm & tm).sum())
        union = float((pm | tm).sum())
        return float(inter / union) if union > 0 else float("nan")

    perm_bf1, perm_empty = _score_boundary(perm_pred, reference.valid_inner, reference.perm_boundary, 30.0, reference.gsd_m)
    flood_bf1, flood_empty = _score_boundary(flood_pred, reference.valid_inner, reference.flood_boundary, 30.0, reference.gsd_m)

    return {
        "valid_px": valid_px,
        "true_perm_px": int(true_perm.sum()),
        "true_flood_px": true_flood_px,
        "pred_flood_px": pred_flood_px,
        "tp_flood_px": tp_px,
        "perm_fp_px": perm_fp_px,
        "bg_fp_px": bg_fp_px,
        "fp_px": fp_px,
        "fn_px": fn_px,
        "new_perm_fp_px": new_perm_fp_px,
        "new_perm_fp_60m_px": new_perm_fp_60m_px,
        "eligible_perm_support_px": int(reference.eligible_perm.sum()),
        "eligible_perm_60m_support_px": int(reference.eligible_perm_60m.sum()),
        "Valid_Area_km2": float(valid_px) * pixel_area_km2,
        "True_Flood_km2": float(true_flood_px) * pixel_area_km2,
        "Pred_Flood_km2": float(pred_flood_px) * pixel_area_km2,
        "Perm_FP_km2": float(perm_fp_px) * pixel_area_km2,
        "Bg_FP_km2": float(bg_fp_px) * pixel_area_km2,
        "FP_km2": float(fp_px) * pixel_area_km2,
        "FN_km2": float(fn_px) * pixel_area_km2,
        "Gross_Error_km2": float(fp_px + fn_px) * pixel_area_km2,
        "Net_Abs_Error_km2": abs(float(pred_flood_px - true_flood_px)) * pixel_area_km2,
        "Signed_Bias_km2": float(pred_flood_px - true_flood_px) * pixel_area_km2,
        "PermWater_IoU": _iou(perm_pred, true_perm),
        "Flood_IoU": _iou(flood_pred, true_flood),
        "Perm_Boundary_F1_30m": perm_bf1,
        "Perm_Both_Empty": perm_empty,
        "Flood_Boundary_F1_30m": flood_bf1,
        "Flood_Both_Empty": flood_empty,
        **band_counts,
    }


def aggregate_mechanism_tables(
    tile_dir_df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate (1) opposite directions within tile, (2) snapshots, and (3) components with paired CIs."""
    tile_keys = ["model", "seed", "align_mode", "shift_px", "component_id", "emsr_id", "snapshot_id", "tile_key"]
    num_cols = [c for c in tile_dir_df.columns if c not in tile_keys + ["dir_deg", "utm_crs", "s2_to_s1post_days"]]
    tile_avg_df = tile_dir_df.groupby(tile_keys, as_index=False)[num_cols].mean(numeric_only=True)

    # Physical area integration unit: EMSR x snapshot_id x dir_deg BEFORE averaging across directions
    # so opposite shift directions cannot cancel Net_Abs_Error_km2 prior to taking abs().
    snap_dir_keys = ["model", "seed", "align_mode", "shift_px", "dir_deg", "component_id", "emsr_id", "snapshot_id"]
    sum_cols = [
        "valid_px", "true_perm_px", "true_flood_px", "pred_flood_px",
        "tp_flood_px", "perm_fp_px", "bg_fp_px", "fp_px", "fn_px",
        "new_perm_fp_px", "new_perm_fp_60m_px",
        "eligible_perm_support_px", "eligible_perm_60m_support_px",
        "Valid_Area_km2", "True_Flood_km2", "Pred_Flood_km2",
        "Perm_FP_km2", "Bg_FP_km2", "FP_km2", "FN_km2", "Gross_Error_km2",
    ] + [c for c in tile_dir_df.columns if c.startswith(("elig_perm_", "perm_fp_"))]

    agg_map = {c: "sum" for c in sum_cols if c in tile_dir_df.columns}
    for c in ("PermWater_IoU", "Flood_IoU", "Perm_Boundary_F1_30m", "Flood_Boundary_F1_30m"):
        if c in tile_dir_df.columns:
            agg_map[c] = "mean"

    snap_dir_df = tile_dir_df.groupby(snap_dir_keys, as_index=False).agg(agg_map)
    snap_dir_df["Net_Abs_Error_km2"] = (snap_dir_df["Pred_Flood_km2"] - snap_dir_df["True_Flood_km2"]).abs()
    snap_dir_df["Signed_Bias_km2"] = snap_dir_df["Pred_Flood_km2"] - snap_dir_df["True_Flood_km2"]

    snap_keys = ["model", "seed", "align_mode", "shift_px", "component_id", "emsr_id", "snapshot_id"]
    snap_df = snap_dir_df.drop(columns=["dir_deg"]).groupby(snap_keys, as_index=False).mean(numeric_only=True)

    # Statistical inference unit: average snapshots inside each independent component, then summarize across components
    comp_keys = ["model", "seed", "align_mode", "shift_px", "component_id"]
    comp_per_unit = snap_df.groupby(comp_keys, as_index=False).mean(numeric_only=True)

    summary_rows = []
    rng = np.random.default_rng(seed)
    for (mod, sd, amode, sh), grp in comp_per_unit.groupby(["model", "seed", "align_mode", "shift_px"]):
        row: dict[str, Any] = {
            "model": mod,
            "seed": sd,
            "align_mode": amode,
            "shift_px": float(sh),
            "n_components": int(len(grp)),
        }
        for col in (
            "Perm_FP_km2", "Bg_FP_km2", "FN_km2", "Gross_Error_km2",
            "Net_Abs_Error_km2", "Signed_Bias_km2",
            "PermWater_IoU", "Flood_IoU", "Perm_Boundary_F1_30m", "Flood_Boundary_F1_30m",
        ):
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            row[col] = float(np.mean(vals)) if len(vals) else float("nan")
            if len(vals) > 1:
                boots = [float(np.mean(vals[rng.integers(0, len(vals), size=len(vals))])) for _ in range(n_boot)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                row[f"{col}_CI95_lo"] = float(lo)
                row[f"{col}_CI95_hi"] = float(hi)
            else:
                row[f"{col}_CI95_lo"] = float("nan")
                row[f"{col}_CI95_hi"] = float("nan")
        summary_rows.append(row)

    return tile_avg_df, snap_df, pd.DataFrame(summary_rows)
