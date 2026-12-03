"""Read the hand-labelled Sen1Floods11 transfer split and score total water."""

import csv
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS

from .data import GEOID_S2_EXPECTED, S2_SCALE, SEN1FLOODS11_S2_L1C_INDICES, check_raster_grid

_SUFFIX = re.compile(r"_(S1(?:GRD)?Hand|S2(?:L1C)?Hand|LabelHand)\.tiff?$", re.I)
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*_\d+")
_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)


def _prefix(value: str) -> str:
    basename = value.strip().replace("\\", "/").rsplit("/", 1)[-1]
    key = _SUFFIX.sub("", basename)
    if not _KEY.fullmatch(key):
        raise ValueError(f"Invalid Sen1Floods11 chip name {value!r}")
    return key


def _load_sen1floods11_test_prefixes(root: Path) -> list[str]:
    splits = sorted(p for p in root.rglob("*") if p.is_file()
                    and p.name.lower() in {"flood_test_data.txt", "flood_test_data.csv"})
    if not splits:
        raise FileNotFoundError(f"Missing official test split under {root}")
    result = []
    for split in splits:
        keys = []
        with split.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                if not row or not any(x.strip() for x in row):
                    continue
                key = _prefix(row[0])
                if any(_prefix(x) != key for x in row[1:] if x.strip()):
                    raise ValueError(f"Mismatched split pair in {split}: {row}")
                keys.append(key)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f"Empty split or duplicate chip in {split}")
        if result and set(keys) != set(result):
            raise ValueError(f"Conflicting official split files under {root}")
        if not result:
            result = keys
    return result


def sen1_triplets(root: Path) -> list[tuple[str, Path, Path, Path]]:
    keys = _load_sen1floods11_test_prefixes(root)
    wanted = set(keys)
    index = {}
    for p in root.rglob("*"):
        match = _SUFFIX.search(p.name)
        if not match or not p.is_file():
            continue
        key = p.name[:match.start()]
        if key not in wanted:
            continue
        slot = (key, match[1][:2].upper())
        if slot in index:
            raise ValueError(f"Ambiguous {slot}: {index[slot]} and {p}")
        index[slot] = p
    tiles = []
    for key in keys:
        slots = [(key, layer) for layer in ("S1", "S2", "LA")]
        if any(slot not in index for slot in slots):
            raise FileNotFoundError(f"Incomplete Sen1Floods11 triplet for {key}")
        tiles.append((key, *(index[slot] for slot in slots)))
    return tiles


def _pixel_area_km2_from_dataset(ds) -> float:
    """Pixel area at the tile centre; geographic result uses the WGS84 Jacobian."""
    t = ds.transform
    # Lightweight metadata readers may expose only the two north-up scales.
    det = abs(t.a * t.e - getattr(t, "b", 0.0) * getattr(t, "d", 0.0))
    if ds.crs is None or not np.isfinite(det) or det <= 0:
        raise ValueError(f"Missing CRS or degenerate affine in {ds.name}")
    if ds.crs.is_projected:
        return det * ds.crs.linear_units_factor[1] ** 2 / 1e6
    if ds.crs != CRS.from_epsg(4326):
        raise ValueError(f"Expected WGS84 lon/lat or a projected grid in {ds.name}")
    phi = np.deg2rad((ds.bounds.bottom + ds.bounds.top) / 2)
    return float(det * np.deg2rad(1.0) ** 2 * _A**2 * (1 - _E2) * np.cos(phi)
                 / (1 - _E2 * np.sin(phi) ** 2) ** 2 / 1e6)


def _row_areas_km2(ds) -> np.ndarray:
    centre = _pixel_area_km2_from_dataset(ds)
    if ds.crs.is_projected:
        return np.full(ds.height, centre)
    t = ds.transform
    if t.b != 0 or t.d != 0:
        raise ValueError(f"Geographic row integration requires a north-up grid in {ds.name}")
    edges = t.f + np.arange(ds.height + 1) * t.e
    if not np.isfinite(edges).all() or np.max(np.abs(edges)) > 90:
        raise ValueError(f"Invalid geographic extent in {ds.name}")
    u = np.sin(np.deg2rad(edges))
    e = np.sqrt(_E2)
    integral = (u / (1 - _E2*u*u) + np.arctanh(e*u) / e) * (_A**2 * (1 - _E2) / 2)
    return np.abs(np.diff(integral) * np.deg2rad(t.a)) / 1e6


def _check_bands(ds, indices, expected):
    names = ds.descriptions
    if any(name is not None for name in names):
        selected = [str(names[i - 1]).upper().replace("B0", "B") for i in indices]
        if selected != [name.replace("B0", "B") for name in expected]:
            raise ValueError(f"Band order mismatch in {ds.name}: {selected}")


def read_sen1_tile(key: str, s1_path: Path, s2_path: Path, label_path: Path) -> dict:
    with rasterio.open(s1_path) as s1, rasterio.open(s2_path) as s2, rasterio.open(label_path) as lb:
        if (s1.count, s2.count, lb.count) != (2, 13, 1):
            raise ValueError(f"Expected 2 SAR, 13 optical, 1 label band for {key}")
        for ds in (s1, s2):
            check_raster_grid(ds, lb.shape, lb.crs, lb.transform)
        bands = [i + 1 for i in SEN1FLOODS11_S2_L1C_INDICES]
        _check_bands(s1, (1, 2), ("VV", "VH"))
        _check_bands(s2, bands, GEOID_S2_EXPECTED)
        if not all(np.issubdtype(np.dtype(s2.dtypes[i-1]), np.integer) for i in bands):
            raise ValueError(f"Expected integer L1C DN for {key}")
        if any(not (np.isclose(s2.scales[i-1], 1) or np.isclose(s2.scales[i-1], S2_SCALE))
               or s2.offsets[i-1] != 0 for i in bands):
            raise ValueError(f"Unexpected L1C scale/offset for {key}")
        sar = s1.read(masked=True, out_dtype="float32").filled(np.nan)
        dn = s2.read(bands, masked=True, out_dtype="float32").filled(np.nan)
        if lb.nodata in (0, 1):
            raise ValueError(f"Label nodata collides with a valid class for {key}")
        labels = lb.read(1, masked=True).astype(np.float64).filled(-1)
        area = _row_areas_km2(lb)
    if not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError(f"Unexpected label code for {key}")
    sar_ok = np.isfinite(sar).all(axis=0)
    opt_ok = np.isfinite(dn).all(axis=0) & (dn >= 0).all(axis=0) & (dn > 0).any(axis=0)
    sar = np.where(sar_ok, sar, np.float32(-25.0))
    opt = np.where(opt_ok, dn, np.float32(0.0)) * np.float32(S2_SCALE)
    ndwi = (opt[1] - opt[3]) / (opt[1] + opt[3] + np.float32(1e-5))
    label = np.full(labels.shape, 255, dtype=np.uint8)
    label[(labels == 0) & sar_ok] = 0
    label[(labels == 1) & sar_ok] = 2
    return dict(tile_key=key, emsr_id=key.split("_")[0], row_area_km2=area,
                sar=sar, opt=opt, dem=None, opt_valid=opt_ok[None].astype(np.float32),
                opt_ndwi=ndwi[None], sar_vv_db=sar[:1], label=label)


def water_scores(logits, label, row_area_km2, margin=8):
    if margin < 0 or 2 * margin >= min(label.shape):
        raise ValueError("Margin leaves no scoring footprint")
    if logits.shape != (3, *label.shape) or not np.isfinite(logits).all():
        raise ValueError("Expected finite three-class logits on the label grid")
    cut = slice(margin, -margin or None)
    label = label[cut, cut]
    valid = label != 255
    if not valid.any():
        return None
    pred = (logits[:, cut, cut].argmax(axis=0) != 0) & valid
    truth = label == 2
    union = (pred | truth).sum()
    iou = float((pred & truth).sum() / union) if union else None
    signed = pred.sum(axis=1) - truth.sum(axis=1)
    return iou, float(abs(np.dot(signed, row_area_km2[cut])))
