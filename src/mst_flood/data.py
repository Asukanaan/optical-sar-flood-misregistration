"""GEOID-Flood v1.1 and Sen1Floods11 data loading, common valid mask, and LRU-cached chip dataset."""

from __future__ import annotations

import glob
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

# GEOID-Flood v1.1 12-band S2L2A: ('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12')
GEOID_S2_L2A_INDICES = [1, 2, 3, 7, 10, 11]  # B02, B03, B04, B08, B11, B12
GEOID_S2_EXPECTED = ("B02", "B03", "B04", "B08", "B11", "B12")
S2_SCALE = 1e-4

# Sen1Floods11 13-band S2L1C includes B10 Cirrus at 0-based index 10; B11/B12 sit at 11/12!
SEN1FLOODS11_S2_L1C_INDICES = [1, 2, 3, 7, 11, 12]  # B02, B03, B04, B08, B11, B12


def _find_one(pattern: Path) -> Path:
    matches = sorted(glob.glob(str(pattern)))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern}")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous raster match for {pattern}")
    return Path(matches[0])


def check_raster_grid(ds, shape, crs, transform):
    if ds.shape != shape or ds.crs != crs:
        raise ValueError(f"Grid mismatch in {ds.name}")
    t = ds.transform
    basis = [[transform.a, transform.b], [transform.d, transform.e]]
    delta = np.array([[t.a-transform.a, t.b-transform.b, t.c-transform.c],
                      [t.d-transform.d, t.e-transform.e, t.f-transform.f]])
    w, h = ds.width, ds.height
    corners = [[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]]
    if not np.all(np.abs(np.linalg.solve(basis, delta) @ corners) <= 1e-4):
        raise ValueError(f"Pixel grid mismatch in {ds.name}")


def load_geoid_tile(
    root_dir: Path,
    tree: str,
    tile_key: str,
    use_pre_sar: bool = False,
    use_dem: bool = False,
    require_common_pre: bool = False,
) -> dict[str, Any]:
    """Load one 1024x1024 GEOID-Flood v1.1 tile with identical common valid mask across modalities."""
    aoi = tile_key.rsplit("-", 1)[0]
    tdir = root_dir / tree / aoi

    s1_post_p = _find_one(tdir / "s1rtc" / f"{tile_key}_s1rtc_post_*.tif")
    s1_pre_cands = sorted(glob.glob(str(tdir / "s1rtc" / f"{tile_key}_s1rtc_pre_*.tif")))
    s2_p = _find_one(tdir / "s2l2a" / f"{tile_key}_s2l2a_pre_*.tif")
    lbl_p = _find_one(tdir / "label" / f"{tile_key}_label.tif")
    val_p = _find_one(tdir / "validity" / f"{tile_key}_validity.tif")
    cld_p = _find_one(tdir / "cloudmask" / f"{tile_key}_cloudmask_pre_*.tif")

    with rasterio.open(s1_post_p) as s1post_ds:
        if tuple(s1post_ds.descriptions) != ("VV", "VH") or not s1post_ds.crs or not s1post_ds.crs.is_projected:
            raise ValueError(f"Expected projected VV/VH raster in {s1_post_p}")
        transform = s1post_ds.transform
        grid = (s1post_ds.shape, s1post_ds.crs, transform)
        unit = s1post_ds.crs.linear_units_factor[1]
        col = np.array((transform.a, transform.d)) * unit
        row = np.array((transform.b, transform.e)) * unit
        gsd_m = float(np.linalg.norm(col))
        if not (np.isfinite(gsd_m) and gsd_m > 0 and np.isclose(np.linalg.norm(row), gsd_m)
                and abs(col @ row) <= 1e-6 * gsd_m**2):
            raise ValueError(f"Scalar EDT spacing requires square orthogonal pixels in {s1_post_p}")
        pixel_area_km2 = abs(transform.a * transform.e - transform.b * transform.d) * unit**2 / 1e6
        s1_post = s1post_ds.read(masked=True, out_dtype="float32").filled(np.nan)

    # Always check pre-S1 NaNs so Post-S1 and Pre+Post S1 models share the EXACT same scoring mask
    s1_pre = None
    s1_pre_nan = np.zeros(s1_post.shape[1:], dtype=bool)
    if s1_pre_cands:
        if len(s1_pre_cands) != 1:
            raise ValueError(f"Ambiguous pre-SAR raster for {tile_key}")
        with rasterio.open(s1_pre_cands[0]) as s1pre_ds:
            check_raster_grid(s1pre_ds, *grid)
            if tuple(s1pre_ds.descriptions) != ("VV", "VH"):
                raise ValueError(f"Unexpected pre-SAR order for {tile_key}")
            s1_pre_arr = s1pre_ds.read(masked=True, out_dtype="float32").filled(np.nan)
            s1_pre_nan = ~np.isfinite(s1_pre_arr).all(axis=0)
            if use_pre_sar:
                s1_pre = s1_pre_arr
    elif use_pre_sar or require_common_pre:
        raise FileNotFoundError(f"Missing pre-S1 file for {tile_key}")

    with rasterio.open(s2_p) as s2_ds:
        check_raster_grid(s2_ds, *grid)
        if s2_ds.count != 12:
            raise ValueError(f"Expected 12-band S2L2A, got {s2_ds.count}")
        chosen_names = tuple(s2_ds.descriptions[i] for i in GEOID_S2_L2A_INDICES)
        if chosen_names != GEOID_S2_EXPECTED:
            raise ValueError(f"Band mismatch: {chosen_names}")
        dn = s2_ds.read([i + 1 for i in GEOID_S2_L2A_INDICES], masked=True, out_dtype="float32").filled(np.nan)
        opt_observed = np.isfinite(dn).all(axis=0) & (dn > 0).all(axis=0)
        s2_raw = np.where(opt_observed, dn, np.float32(0)) * S2_SCALE

    dem = None
    dem_nan = np.zeros(s1_post.shape[1:], dtype=bool)
    if use_dem:
        dem_p = _find_one(tdir / "dem" / f"{tile_key}_dem.tif")
        with rasterio.open(dem_p) as dem_ds:
            check_raster_grid(dem_ds, *grid)
            dem_elev = dem_ds.read(1, masked=True, out_dtype="float32").filled(np.nan)
        dem_nan = ~np.isfinite(dem_elev)
        dem_clean = np.where(dem_nan, 0.0, dem_elev)
        gy, gx = np.gradient(dem_clean)
        slope = np.hypot(gx, gy).astype(np.float32)
        dem = np.stack([dem_clean, slope], axis=0).astype(np.float32)

    with rasterio.open(lbl_p) as lbl_ds, rasterio.open(val_p) as val_ds, rasterio.open(cld_p) as cld_ds:
        for ds in (lbl_ds, val_ds, cld_ds):
            check_raster_grid(ds, *grid)
        label = lbl_ds.read(1, masked=True).astype(np.int32).filled(255)
        validity = val_ds.read(1, masked=True).filled(0)
        cloudmask = cld_ds.read(1, masked=True).filled(255)

    sar_nan = (~np.isfinite(s1_post).all(axis=0)) | s1_pre_nan
    s1_post_db = 10.0 * np.log10(np.clip(np.nan_to_num(s1_post, nan=1e-3, posinf=1e-3, neginf=1e-3), 1e-6, 100.0))
    if use_pre_sar and s1_pre is not None:
        s1_pre_db = 10.0 * np.log10(np.clip(np.nan_to_num(s1_pre, nan=1e-3, posinf=1e-3, neginf=1e-3), 1e-6, 100.0))
        sar = np.concatenate([s1_pre_db, s1_post_db], axis=0).astype(np.float32)
    else:
        sar = s1_post_db.astype(np.float32)

    b03_green = s2_raw[1]
    b08_nir = s2_raw[3]
    opt_ndwi = ((b03_green - b08_nir) / (b03_green + b08_nir + 1e-5))[None, :, :].astype(np.float32)
    sar_vv_db = s1_post_db[0:1].astype(np.float32)
    opt_valid = ((cloudmask == 0) & opt_observed).astype(np.float32)[None, :, :]

    invalid = (validity == 0) | sar_nan | dem_nan | (~np.isin(label, (0, 1, 2)))
    label_clean = label.copy()
    label_clean[invalid] = 255

    return {
        "tile_key": tile_key,
        "emsr_id": tile_key.split("-")[0],
        "gsd_m": gsd_m,
        "pixel_area_km2": pixel_area_km2,
        "sar": sar,
        "opt": s2_raw.astype(np.float32),
        "dem": dem,
        "opt_valid": opt_valid,
        "opt_ndwi": opt_ndwi,
        "sar_vv_db": sar_vv_db,
        "label": label_clean.astype(np.uint8),
    }


@dataclass
class ChannelNormalizer:
    """Standardizes SAR, Optical, and optional DEM tensors using training-only pixel statistics."""

    sar_mean: np.ndarray | None = None
    sar_std: np.ndarray | None = None
    opt_mean: np.ndarray | None = None
    opt_std: np.ndarray | None = None
    dem_mean: np.ndarray | None = None
    dem_std: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.sar_mean is not None

    def fit(self, tiles: list[dict[str, Any]]) -> "ChannelNormalizer":
        if not tiles:
            raise ValueError("Cannot fit ChannelNormalizer on an empty tile list.")

        def _fit_group(key: str, use_opt_valid: bool = False) -> tuple[np.ndarray, np.ndarray]:
            n_ch = tiles[0][key].shape[0]
            sum_x = np.zeros(n_ch, dtype=np.float64)
            sum_x2 = np.zeros(n_ch, dtype=np.float64)
            count = 0
            for t in tiles:
                mask = t["label"] != 255
                if use_opt_valid:
                    mask = mask & (t["opt_valid"][0] > 0.5)
                if not mask.any():
                    continue
                vals = t[key][:, mask].astype(np.float64)
                if not np.isfinite(vals).all():
                    raise ValueError(f"Non-finite training values in {key}")
                sum_x += vals.sum(axis=1)
                sum_x2 += (vals ** 2).sum(axis=1)
                count += vals.shape[1]
            if count == 0:
                return np.zeros(n_ch, dtype=np.float32), np.ones(n_ch, dtype=np.float32)
            mean = sum_x / count
            var = np.maximum(sum_x2 / count - mean ** 2, 1e-6)
            return mean.astype(np.float32), np.sqrt(var).astype(np.float32)

        self.sar_mean, self.sar_std = _fit_group("sar", use_opt_valid=False)
        self.opt_mean, self.opt_std = _fit_group("opt", use_opt_valid=True)
        if tiles[0].get("dem") is not None:
            self.dem_mean, self.dem_std = _fit_group("dem", use_opt_valid=False)
        else:
            self.dem_mean, self.dem_std = None, None
        return self

    def transform_arrays(
        self,
        sar: np.ndarray,
        opt: np.ndarray,
        dem: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if not self.is_fitted:
            raise RuntimeError("ChannelNormalizer must be fit on training data before transform.")
        for name, array, mean, std in (("sar", sar, self.sar_mean, self.sar_std),
                                       ("opt", opt, self.opt_mean, self.opt_std),
                                       ("dem", dem, self.dem_mean, self.dem_std)):
            if array is None or (name == "dem" and mean is None and std is None):
                continue
            if (mean is None or std is None or mean.shape != (array.shape[0],) or mean.shape != std.shape
                    or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
                raise ValueError(f"Invalid {name} normalizer for {array.shape[0]} channels")
        sar_n = ((sar - self.sar_mean[:, None, None]) / self.sar_std[:, None, None]).astype(np.float32)
        opt_n = ((opt - self.opt_mean[:, None, None]) / self.opt_std[:, None, None]).astype(np.float32)
        dem_n = None
        if dem is not None and self.dem_mean is not None and self.dem_std is not None:
            dem_n = ((dem - self.dem_mean[:, None, None]) / self.dem_std[:, None, None]).astype(np.float32)
        return sar_n, opt_n, dem_n

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Normalizer is not fitted.")
        return {
            "sar_mean": self.sar_mean.tolist(),
            "sar_std": self.sar_std.tolist(),
            "opt_mean": self.opt_mean.tolist(),
            "opt_std": self.opt_std.tolist(),
            "dem_mean": self.dem_mean.tolist() if self.dem_mean is not None else None,
            "dem_std": self.dem_std.tolist() if self.dem_std is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChannelNormalizer":
        return cls(
            sar_mean=np.array(d["sar_mean"], dtype=np.float32),
            sar_std=np.array(d["sar_std"], dtype=np.float32),
            opt_mean=np.array(d["opt_mean"], dtype=np.float32),
            opt_std=np.array(d["opt_std"], dtype=np.float32),
            dem_mean=np.array(d["dem_mean"], dtype=np.float32) if d.get("dem_mean") is not None else None,
            dem_std=np.array(d["dem_std"], dtype=np.float32) if d.get("dem_std") is not None else None,
        )


def pack_normalized_tile(
    raw: dict[str, Any],
    normalizer: ChannelNormalizer,
    cache_dtype: Any = np.float32,
) -> dict[str, Any]:
    """Normalize raw tile tensors and pack directly into cache_dtype to avoid double RAM usage."""
    dt = np.dtype(cache_dtype)
    sar_n, opt_n, dem_n = normalizer.transform_arrays(raw["sar"], raw["opt"], raw.get("dem"))
    if dt not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("Cache dtype must be float16 or float32")

    def pack(values):
        if not np.isfinite(values).all():
            raise ValueError("Non-finite value before tile cache conversion")
        if dt == np.float16:
            absolute = np.abs(values)
            if (absolute > 65504).any() or ((absolute > 0) & (absolute <= 2.0**-25)).any():
                return np.asarray(values, dtype=np.float32)
        return np.asarray(values, dtype=dt)

    return {
        "sar": pack(sar_n),
        "opt": pack(opt_n),
        "dem": pack(dem_n) if dem_n is not None else None,
        "opt_valid": (raw["opt_valid"] > 0.5).astype(np.uint8),
        "opt_ndwi": pack(raw["opt_ndwi"]),
        "sar_vv_db": pack(raw["sar_vv_db"]),
        "label": raw["label"],
    }


class FloodPatchDataset(Dataset):
    """Extracts 256x256 training chips with bounded LRU tile caching (safe RAM for Colab)."""

    def __init__(
        self,
        tiles: list[dict[str, Any]] | None = None,
        normalizer: ChannelNormalizer | None = None,
        patch_size: int = 256,
        stride: int = 256,
        augment: bool = True,
        seed: int = 42,
        tile_specs: list[tuple[Path, str, str]] | None = None,
        use_pre_sar: bool = False,
        use_dem: bool = False,
        max_cache_tiles: int = 16,
        cache_dtype: Any = np.float32,
        pre_packed_tiles: list[dict[str, Any]] | None = None,
        oversample_flood: bool | None = None,
        return_native_dtype: bool = False,
    ) -> None:
        if normalizer is None or not normalizer.is_fitted:
            raise RuntimeError("ChannelNormalizer must be fitted before building FloodPatchDataset.")
        self.normalizer = normalizer
        self.patch_size = patch_size
        self.augment = augment
        self.return_native_dtype = bool(return_native_dtype)
        use_oversample = augment if oversample_flood is None else bool(oversample_flood)
        self.rng = np.random.default_rng(seed)
        self.tile_specs = tile_specs
        self.use_pre_sar = use_pre_sar
        self.use_dem = use_dem
        self.max_cache_tiles = max(1, int(max_cache_tiles))
        self.cache_dtype = np.dtype(cache_dtype)
        self._lru_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.norm_tiles: list[dict[str, Any]] = []
        self.chips: list[tuple[int, int, int]] = []

        if pre_packed_tiles is not None:
            self.norm_tiles = pre_packed_tiles
            for tidx, t in enumerate(self.norm_tiles):
                self._index_tile(tidx, t["label"], stride, use_oversample)
        elif tiles is not None:
            for tidx, t in enumerate(tiles):
                self.norm_tiles.append(pack_normalized_tile(t, normalizer, cache_dtype=self.cache_dtype))
                self._index_tile(tidx, t["label"], stride, use_oversample)
        elif tile_specs is not None:
            for tidx, (root_dir, tree, tk) in enumerate(tile_specs):
                aoi = tk.rsplit("-", 1)[0]
                lbl_p = _find_one(root_dir / tree / aoi / "label" / f"{tk}_label.tif")
                val_p = _find_one(root_dir / tree / aoi / "validity" / f"{tk}_validity.tif")
                with rasterio.open(lbl_p) as ld, rasterio.open(val_p) as vd:
                    lb = ld.read(1).copy()
                    lb[vd.read(1) == 0] = 255
                self._index_tile(tidx, lb, stride, use_oversample)
        else:
            raise ValueError("Provide either tiles or tile_specs.")

    def _index_tile(self, tidx: int, label: np.ndarray, stride: int, augment: bool) -> None:
        h, w = label.shape
        ps = self.patch_size
        for y0 in range(0, h - ps + 1, stride):
            for x0 in range(0, w - ps + 1, stride):
                lbl_crop = label[y0 : y0 + ps, x0 : x0 + ps]
                if float((lbl_crop != 255).mean()) < 0.25:
                    continue
                has_flood = bool((lbl_crop == 2).sum() >= 64)
                repeats = 3 if (has_flood and augment) else 1
                for _ in range(repeats):
                    self.chips.append((tidx, y0, x0))

    def _get_norm_tile(self, tidx: int) -> dict[str, Any]:
        if self.norm_tiles:
            return self.norm_tiles[tidx]
        if tidx in self._lru_cache:
            self._lru_cache.move_to_end(tidx)
            return self._lru_cache[tidx]
        assert self.tile_specs is not None
        root_dir, tree, tk = self.tile_specs[tidx]
        raw = load_geoid_tile(root_dir, tree, tk, use_pre_sar=self.use_pre_sar, use_dem=self.use_dem)
        t = pack_normalized_tile(raw, self.normalizer, cache_dtype=self.cache_dtype)
        self._lru_cache[tidx] = t
        while len(self._lru_cache) > self.max_cache_tiles:
            self._lru_cache.popitem(last=False)
        return t

    def __len__(self) -> int:
        return len(self.chips)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tidx, y0, x0 = self.chips[idx]
        ps = self.patch_size
        t = self._get_norm_tile(tidx)

        sar = t["sar"][:, y0 : y0 + ps, x0 : x0 + ps]
        opt = t["opt"][:, y0 : y0 + ps, x0 : x0 + ps]
        dem = t["dem"][:, y0 : y0 + ps, x0 : x0 + ps] if t["dem"] is not None else np.zeros((0, ps, ps), dtype=np.float32)
        opt_valid = t["opt_valid"][:, y0 : y0 + ps, x0 : x0 + ps]
        opt_ndwi = t["opt_ndwi"][:, y0 : y0 + ps, x0 : x0 + ps]
        sar_vv_db = t["sar_vv_db"][:, y0 : y0 + ps, x0 : x0 + ps]
        label = t["label"][y0 : y0 + ps, x0 : x0 + ps]

        if self.augment:
            if self.rng.random() < 0.5:
                sar = np.flip(sar, axis=2)
                opt = np.flip(opt, axis=2)
                dem = np.flip(dem, axis=2)
                opt_valid = np.flip(opt_valid, axis=2)
                opt_ndwi = np.flip(opt_ndwi, axis=2)
                sar_vv_db = np.flip(sar_vv_db, axis=2)
                label = np.flip(label, axis=1)
            if self.rng.random() < 0.5:
                sar = np.flip(sar, axis=1)
                opt = np.flip(opt, axis=1)
                dem = np.flip(dem, axis=1)
                opt_valid = np.flip(opt_valid, axis=1)
                opt_ndwi = np.flip(opt_ndwi, axis=1)
                sar_vv_db = np.flip(sar_vv_db, axis=1)
                label = np.flip(label, axis=0)

        if self.return_native_dtype:
            return {
                "sar": torch.from_numpy(np.ascontiguousarray(sar)),
                "opt": torch.from_numpy(np.ascontiguousarray(opt)),
                "dem": torch.from_numpy(np.ascontiguousarray(dem)),
                "opt_valid": torch.from_numpy(np.ascontiguousarray(opt_valid)),
                "opt_ndwi": torch.from_numpy(np.ascontiguousarray(opt_ndwi)),
                "sar_vv_db": torch.from_numpy(np.ascontiguousarray(sar_vv_db)),
                "label": torch.from_numpy(np.ascontiguousarray(label)),
            }

        return {
            "sar": torch.from_numpy(sar.astype(np.float32, copy=True)),
            "opt": torch.from_numpy(opt.astype(np.float32, copy=True)),
            "dem": torch.from_numpy(dem.astype(np.float32, copy=True)),
            "opt_valid": torch.from_numpy(opt_valid.astype(np.float32, copy=True)),
            "opt_ndwi": torch.from_numpy(opt_ndwi.astype(np.float32, copy=True)),
            "sar_vv_db": torch.from_numpy(sar_vv_db.astype(np.float32, copy=True)),
            "label": torch.from_numpy(label.copy()).long(),
        }
