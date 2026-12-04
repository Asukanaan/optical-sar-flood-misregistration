"""Unit tests for spatial/product zero-leakage, common valid masks, Euclidean boundary F1, L1C bands, and LRU cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mst_flood.alignment import PhaseCorrAlign  # noqa: E402
from mst_flood.data import (  # noqa: E402
    ChannelNormalizer,
    FloodPatchDataset,
    SEN1FLOODS11_S2_L1C_INDICES,
    load_geoid_tile,
    pack_normalized_tile,
)
from mst_flood.metrics import aggregate_mechanism_tables, compute_euclidean_boundary_f1  # noqa: E402
from mst_flood.models import DualStreamFloodNet, ResNet34UNet, predict_whole_tile_stitched  # noqa: E402
from mst_flood.shift_sim import (  # noqa: E402
    apply_optical_shift,
    apply_whole_tile_optical_shift,
    get_direction_vectors,
)


def test_clean_manifest_blind_zero_leakage() -> None:
    manifest = json.loads((ROOT / "configs" / "clean_manifest.json").read_text(encoding="utf-8"))
    assert manifest["max_invalid_pixel_frac"] == 0.20

    fb = manifest["full_benchmark"]
    roles = ["train", "dev", "final_test_spatial", "final_test_temporal_2026", "retrospective_pilot"]
    role_emsrs = {r: {t["emsr_id"] for t in fb[r]} for r in roles}
    role_comps = {r: {t["component_id"] for t in fb[r]} for r in roles}
    role_tiles = {r: {t["tile_key"] for t in fb[r]} for r in roles}
    role_boxes = {r: np.array([t["bbox_lonlat"] for t in fb[r]]) for r in roles}

    buf = float(manifest["buffer_deg"])
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            ra, rb = roles[i], roles[j]
            assert role_emsrs[ra].isdisjoint(role_emsrs[rb]), f"EMSR overlap {ra} vs {rb}"
            assert role_comps[ra].isdisjoint(role_comps[rb]), f"Component overlap {ra} vs {rb}"
            assert role_tiles[ra].isdisjoint(role_tiles[rb]), f"Tile overlap {ra} vs {rb}"
            ba, bb = role_boxes[ra], role_boxes[rb]
            ox = (ba[:, 2:3] + buf >= bb[:, 0:1].T - buf) & (ba[:, 0:1] - buf <= bb[:, 2:3].T + buf)
            oy = (ba[:, 3:4] + buf >= bb[:, 1:2].T - buf) & (ba[:, 1:2] - buf <= bb[:, 3:4].T + buf)
            assert not np.any(ox & oy), f"Spatial buffered overlap {ra} vs {rb}"

    exposed = set(manifest["historically_exposed_emsrs"])
    assert role_emsrs["final_test_spatial"].isdisjoint(exposed)
    assert role_emsrs["final_test_temporal_2026"].isdisjoint(exposed)


def test_sen1floods11_l1c_band_indices_and_opposite_dirs() -> None:
    assert SEN1FLOODS11_S2_L1C_INDICES == [1, 2, 3, 7, 11, 12]
    dirs0 = get_direction_vectors(0.0)
    assert len(dirs0) == 1 and dirs0[0] == (0.0, 0.0, 0.0)
    dirs6 = get_direction_vectors(6.0)
    assert len(dirs6) == 4
    # Opposite pairs sum to ~0
    assert abs(dirs6[0][1] + dirs6[1][1]) < 1e-6 and abs(dirs6[0][2] + dirs6[1][2]) < 1e-6
    assert abs(dirs6[2][1] + dirs6[3][1]) < 1e-6 and abs(dirs6[2][2] + dirs6[3][2]) < 1e-6


def test_euclidean_30m_boundary_f1_precision() -> None:
    valid = np.ones((64, 64), dtype=bool)
    t_bin = np.zeros((64, 64), dtype=bool)
    p_bin = np.zeros((64, 64), dtype=bool)
    # Double-empty must return NaN + empty=True
    f1_e, is_e = compute_euclidean_boundary_f1(p_bin, t_bin, valid, tol_m=30.0, gsd_m=10.0)
    assert is_e and np.isnan(f1_e)

    # Two pixels separated diagonally by (3, 3) px = 42.4 m (> 30 m): Euclidean F1 MUST be 0.0!
    t_bin[20:30, 20:30] = True
    # Single corner point comparison via tiny isolated patches:
    t_pt = np.zeros((64, 64), dtype=bool)
    p_pt = np.zeros((64, 64), dtype=bool)
    t_pt[30, 30] = True
    p_pt[33, 33] = True
    f1_diag, is_e2 = compute_euclidean_boundary_f1(p_pt, t_pt, valid, tol_m=30.0, gsd_m=10.0)
    assert not is_e2 and f1_diag == 0.0

    # Separation by (3, 0) px = 30.0 m (<= 30 m): Euclidean F1 MUST be 1.0!
    p_pt2 = np.zeros((64, 64), dtype=bool)
    p_pt2[30, 33] = True
    f1_orth, _ = compute_euclidean_boundary_f1(p_pt2, t_pt, valid, tol_m=30.0, gsd_m=10.0)
    assert f1_orth == 1.0


@pytest.mark.parametrize("dx,dy", [(2.0, -1.5), (-3.5, 2.5), (0.0, 0.0)])
def test_phase_corr_recovers_synthetic_shift(dx: float, dy: float) -> None:
    h, w = 256, 256
    ys, xs = torch.meshgrid(torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij")
    river = torch.exp(-((xs - 0.15 * torch.sin(3.5 * ys) - 0.08 * ys) ** 2) / 0.015)
    tributary = torch.exp(-((ys + 0.2 * torch.cos(2.5 * xs) - 0.1) ** 2) / 0.02)
    sar_cue = (river + 0.8 * tributary).view(1, 1, h, w)
    opt_cue = apply_optical_shift(sar_cue, dx_px=dx, dy_px=dy)

    aligner = PhaseCorrAlign(max_shift=8)
    aligned, dx_hat, dy_hat, conf = aligner(opt_cue, opt_cue, sar_cue)
    assert abs(float(dx_hat.item()) - dx) < 0.35
    assert abs(float(dy_hat.item()) - dy) < 0.35
    assert float(conf.item()) > 0.5
    if abs(dx) + abs(dy) > 0.5:
        mse_before = float(((opt_cue[:, :, 16:-16, 16:-16] - sar_cue[:, :, 16:-16, 16:-16]) ** 2).mean())
        mse_after = float(((aligned[:, :, 16:-16, 16:-16] - sar_cue[:, :, 16:-16, 16:-16]) ** 2).mean())
        assert mse_after < 0.1 * mse_before


def test_common_mask_across_modalities_on_real_devsubset_if_present() -> None:
    gw_dir = ROOT / "data" / "geoid_gateway"
    manifest = json.loads((ROOT / "configs" / "clean_manifest.json").read_text(encoding="utf-8"))
    if not gw_dir.exists():
        pytest.skip("Local development-subset imagery directory absent in minimal test environment")
    tmeta = manifest["gateway"]["dev_tiles"][0]
    t_post = load_geoid_tile(gw_dir, tmeta["tree"], tmeta["tile_key"], use_pre_sar=False)
    t_bitemp = load_geoid_tile(gw_dir, tmeta["tree"], tmeta["tile_key"], use_pre_sar=True)
    assert np.array_equal(t_post["label"] != 255, t_bitemp["label"] != 255)


def test_whole_tile_stitching_and_modes() -> None:
    rng = np.random.default_rng(7)
    tile = {
        "tile_key": "SYNTH-1-1",
        "emsr_id": "SYNTH",
        "sar": rng.normal(-12.0, 3.0, size=(2, 1024, 1024)).astype(np.float32),
        "opt": rng.uniform(0.05, 0.3, size=(6, 1024, 1024)).astype(np.float32),
        "dem": None,
        "opt_valid": np.ones((1, 1024, 1024), dtype=np.float32),
        "opt_ndwi": rng.normal(0.0, 0.2, size=(1, 1024, 1024)).astype(np.float32),
        "sar_vv_db": rng.normal(-12.0, 3.0, size=(1, 1024, 1024)).astype(np.float32),
        "label": np.zeros((1024, 1024), dtype=np.uint8),
    }
    norm = ChannelNormalizer().fit([tile])
    model = DualStreamFloodNet(sar_ch=2, opt_ch=6, dem_ch=0, base_ch=8, enable_align=True)
    logits, meta = predict_whole_tile_stitched(
        model, tile, norm, device=torch.device("cpu"), dx_inject=4.0, dy_inject=-3.0, align_mode="known_inverse"
    )
    assert logits.shape == (3, 1024, 1024)
    assert np.isfinite(logits).all()
    assert meta["applied_dx"] == -4.0 and meta["applied_dy"] == 3.0

    opt_s, ov_s, _ = apply_whole_tile_optical_shift(
        torch.ones(1, 6, 64, 64), torch.ones(1, 1, 64, 64), torch.zeros(1, 1, 64, 64), dx_px=3.0, dy_px=0.0
    )
    assert float(ov_s[0, 0, 32, 0].item()) == 0.0
    assert float(ov_s[0, 0, 32, 10].item()) == 1.0


def test_channel_normalizer_strict_ordering() -> None:
    norm = ChannelNormalizer()
    with pytest.raises(RuntimeError):
        norm.transform_arrays(np.ones((2, 8, 8), dtype=np.float32), np.ones((6, 8, 8), dtype=np.float32))


def test_direction_first_net_abs_error_aggregation() -> None:
    df = pd.DataFrame(
        [
            {
                "model": "M1",
                "seed": 42,
                "align_mode": "force_align_off",
                "shift_px": 6.0,
                "dir_deg": 30.0,
                "component_id": 0,
                "emsr_id": "EMSR_X",
                "snapshot_id": "EMSR_X__S1",
                "tile_key": "T1",
                "True_Flood_km2": 1.00,
                "Pred_Flood_km2": 1.10,
                "Perm_FP_km2": 0.10,
                "Bg_FP_km2": 0.00,
                "FP_km2": 0.10,
                "FN_km2": 0.00,
                "Gross_Error_km2": 0.10,
                "PermWater_IoU": 0.80,
                "Flood_IoU": 0.60,
                "Perm_Boundary_F1_30m": 0.85,
                "Flood_Boundary_F1_30m": 0.65,
            },
            {
                "model": "M1",
                "seed": 42,
                "align_mode": "force_align_off",
                "shift_px": 6.0,
                "dir_deg": 210.0,
                "component_id": 0,
                "emsr_id": "EMSR_X",
                "snapshot_id": "EMSR_X__S1",
                "tile_key": "T1",
                "True_Flood_km2": 1.00,
                "Pred_Flood_km2": 0.90,
                "Perm_FP_km2": 0.00,
                "Bg_FP_km2": 0.00,
                "FP_km2": 0.00,
                "FN_km2": 0.10,
                "Gross_Error_km2": 0.10,
                "PermWater_IoU": 0.80,
                "Flood_IoU": 0.60,
                "Perm_Boundary_F1_30m": 0.85,
                "Flood_Boundary_F1_30m": 0.65,
            },
        ]
    )
    _, snap_df, _ = aggregate_mechanism_tables(df, n_boot=10, seed=42)
    assert len(snap_df) == 1
    assert np.isclose(snap_df["Net_Abs_Error_km2"].iloc[0], 0.10)
    assert np.isclose(snap_df["Signed_Bias_km2"].iloc[0], 0.00)


def test_flood_patch_dataset_float16_cache_returns_float32() -> None:
    rng = np.random.default_rng(11)
    tile = {
        "sar": rng.normal(-12.0, 2.0, size=(2, 256, 256)).astype(np.float32),
        "opt": rng.uniform(0.05, 0.3, size=(6, 256, 256)).astype(np.float32),
        "dem": None,
        "opt_valid": np.ones((1, 256, 256), dtype=np.float32),
        "opt_ndwi": rng.normal(0.0, 0.2, size=(1, 256, 256)).astype(np.float32),
        "sar_vv_db": rng.normal(-12.0, 2.0, size=(1, 256, 256)).astype(np.float32),
        "label": np.zeros((256, 256), dtype=np.uint8),
    }
    norm = ChannelNormalizer().fit([tile])
    ds = FloodPatchDataset(tiles=[tile], normalizer=norm, patch_size=256, stride=256, augment=True, seed=7, cache_dtype=np.float16)
    assert len(ds) == 1
    assert ds.norm_tiles[0]["sar"].dtype == np.float16
    assert ds.norm_tiles[0]["opt_valid"].dtype == np.uint8
    sample = ds[0]
    for k in ("sar", "opt", "opt_valid", "opt_ndwi", "sar_vv_db"):
        assert sample[k].dtype == torch.float32
        assert torch.isfinite(sample[k]).all()
    assert sample["label"].dtype == torch.long


def test_flood_patch_dataset_pre_packed_zero_copy() -> None:
    rng = np.random.default_rng(19)
    tile = {
        "sar": rng.normal(-12.0, 2.0, size=(2, 256, 256)).astype(np.float32),
        "opt": rng.uniform(0.05, 0.3, size=(6, 256, 256)).astype(np.float32),
        "dem": None,
        "opt_valid": np.ones((1, 256, 256), dtype=np.float32),
        "opt_ndwi": rng.normal(0.0, 0.2, size=(1, 256, 256)).astype(np.float32),
        "sar_vv_db": rng.normal(-12.0, 2.0, size=(1, 256, 256)).astype(np.float32),
        "label": np.zeros((256, 256), dtype=np.uint8),
    }
    norm = ChannelNormalizer().fit([tile])
    packed = [pack_normalized_tile(tile, norm, cache_dtype=np.float16)]
    ds_pre = FloodPatchDataset(pre_packed_tiles=packed, normalizer=norm, patch_size=256, stride=256, augment=False, cache_dtype=np.float16)
    assert ds_pre.norm_tiles is packed
    s2 = ds_pre[0]
    assert s2["sar"].dtype == torch.float32 and torch.isfinite(s2["sar"]).all()


def test_resnet34_unet_stride2_output_shape() -> None:
    model = ResNet34UNet(sar_ch=2, opt_ch=6, dem_ch=0, num_classes=3)
    sar = torch.randn(2, 2, 256, 256)
    opt = torch.randn(2, 6, 256, 256)
    ov = torch.ones(2, 1, 256, 256)
    logits, _ = model(sar, None, opt, ov)
    assert logits.shape == (2, 3, 256, 256)
    assert torch.isfinite(logits).all()


def test_flood_patch_dataset_native_dtype_oversample() -> None:
    rng = np.random.default_rng(23)
    lbl = np.zeros((256, 256), dtype=np.uint8)
    lbl[100:120, 100:120] = 2  # 400 flood pixels -> triggers 3x oversample
    tile = {
        "sar": rng.normal(-12.0, 2.0, size=(2, 256, 256)).astype(np.float32),
        "opt": rng.uniform(0.05, 0.3, size=(6, 256, 256)).astype(np.float32),
        "dem": None,
        "opt_valid": np.ones((1, 256, 256), dtype=np.float32),
        "opt_ndwi": rng.normal(0.0, 0.2, size=(1, 256, 256)).astype(np.float32),
        "sar_vv_db": rng.normal(-12.0, 2.0, size=(1, 256, 256)).astype(np.float32),
        "label": lbl,
    }
    norm = ChannelNormalizer().fit([tile])
    packed = [pack_normalized_tile(tile, norm, cache_dtype=np.float16)]
    ds = FloodPatchDataset(
        pre_packed_tiles=packed,
        normalizer=norm,
        patch_size=256,
        stride=256,
        augment=False,
        oversample_flood=True,
        return_native_dtype=True,
        cache_dtype=np.float16,
    )
    assert len(ds) == 3
    s = ds[0]
    assert s["sar"].dtype == torch.float16
    assert s["opt_valid"].dtype == torch.uint8
    assert s["label"].dtype == torch.uint8


def test_sen1floods11_prefix_loader_and_pixel_area(tmp_path: Path) -> None:
    import sys
    from types import SimpleNamespace
    from rasterio.crs import CRS

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from evaluate_benchmark import _load_sen1floods11_test_prefixes, _pixel_area_km2_from_dataset

    # 1) blumenstiel/Sen1Floods11 v1.1 .txt split format
    txt_root = tmp_path / "txt_case"
    (txt_root / "splits").mkdir(parents=True)
    (txt_root / "splits" / "flood_test_data.txt").write_text("Ghana_313799\nSpain_7558720\n", encoding="utf-8")
    assert _load_sen1floods11_test_prefixes(txt_root) == ["Ghana_313799", "Spain_7558720"]

    # 2) legacy .csv split format
    csv_root = tmp_path / "csv_case"
    csv_root.mkdir()
    (csv_root / "flood_test_data.csv").write_text("Ghana_313799_S1Hand.tif,Ghana_313799_LabelHand.tif\n", encoding="utf-8")
    assert _load_sen1floods11_test_prefixes(csv_root) == ["Ghana_313799"]

    # 3) physical pixel area: projected 10m vs EPSG:4326 at equator & 40 deg N
    deg_10m = 10.0 / 111319.49
    ds_utm = SimpleNamespace(crs=CRS.from_epsg(32631), transform=SimpleNamespace(a=10.0, e=-10.0), name="utm")
    assert abs(_pixel_area_km2_from_dataset(ds_utm) - 1e-4) < 1e-9

    ds_eq = SimpleNamespace(
        crs=CRS.from_epsg(4326),
        transform=SimpleNamespace(a=deg_10m, e=-deg_10m),
        bounds=SimpleNamespace(bottom=-0.02, top=0.02),
        name="eq",
    )
    assert abs(_pixel_area_km2_from_dataset(ds_eq) - 1e-4) < 1e-6

    ds_40 = SimpleNamespace(
        crs=CRS.from_epsg(4326),
        transform=SimpleNamespace(a=deg_10m, e=-deg_10m),
        bounds=SimpleNamespace(bottom=39.98, top=40.02),
        name="lat40",
    )
    assert abs(_pixel_area_km2_from_dataset(ds_40) - 1e-4 * np.cos(np.deg2rad(40.0))) < 1e-6
