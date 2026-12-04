"""CPU regression cases for the external transfer path and numerical boundaries."""

import json
import math
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.transform import Affine, from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_colab_account2_stress_transfer as runner
from mst_flood.alignment import PhaseCorrAlign, build_alignment_cues
from mst_flood.data import ChannelNormalizer, pack_normalized_tile
from mst_flood.metrics import compute_mechanism_metrics, prepare_mechanism_reference
from mst_flood.models import predict_whole_tile_stitched
from mst_flood.sen1 import _pixel_area_km2_from_dataset, _row_areas_km2, read_sen1_tile, sen1_triplets, water_scores
from mst_flood.shift_sim import apply_whole_tile_optical_shift

CPU = torch.device("cpu")
L1C = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")


def normalizer():
    return ChannelNormalizer.from_dict(dict(sar_mean=[0]*2, sar_std=[1]*2, opt_mean=[0]*6, opt_std=[1]*6))


def write_tif(path, values, transform, crs="EPSG:4326", nodata=None, names=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=values.shape[1], width=values.shape[2],
                       count=values.shape[0], dtype=values.dtype, crs=crs, transform=transform, nodata=nodata) as ds:
        ds.write(values)
        if names:
            ds.descriptions = names


def chip(root, key, legacy=False, empty=False):
    grid = from_origin(2, 40, 0.00009, 0.00009)
    h = w = 24
    sar = np.full((2, h, w), -12, np.float32)
    sar[1, 9, 9] = np.inf
    opt = np.broadcast_to(np.arange(1, 14, dtype=np.int16)[:, None, None] * 1000, (13, h, w)).copy()
    opt[1, 10, 9] = 0
    lb = np.zeros((1, h, w), np.int16)
    lb[0, 9, 10] = -1
    lb[0, 10, 10:12] = 1
    if empty:
        lb.fill(-1)
    names = ("S1Hand", "S2Hand") if legacy else ("S1GRDHand", "S2L1CHand")
    paths = [root / "data" / layer / f"{key}_{layer}.tif" for layer in (*names, "LabelHand")]
    write_tif(paths[0], sar, grid, nodata=np.nan, names=("VV", "VH"))
    write_tif(paths[1], opt, grid, nodata=0, names=L1C)
    write_tif(paths[2], lb, grid)
    return paths


def test_sen1_triplets_units_masks_and_grid(tmp_path):
    root = tmp_path / "sen1floods11_v1.1"
    split = root / "splits" / "flood_test_data.txt"
    split.parent.mkdir(parents=True)
    split.write_text("Ghana_1\nSpain_2\n", encoding="utf-8-sig")
    paths = chip(root, "Ghana_1")
    chip(root, "Spain_2", legacy=True)
    legacy = root / "legacy" / "flood_test_data.csv"
    legacy.parent.mkdir()
    legacy.write_text('"S1Hand/Spain_2_S1Hand.tif","Spain_2_LabelHand.tif"\nGhana_1,Ghana_1\n')
    triplets = sen1_triplets(root)
    assert {t[0] for t in triplets} == {"Ghana_1", "Spain_2"}
    for triplet in triplets:
        tile = read_sen1_tile(*triplet)
        np.testing.assert_allclose(tile["opt"][:, 0, 0], [.2, .3, .4, .8, 1.2, 1.3])
        assert tile["opt_ndwi"][0, 0, 0] == pytest.approx(-.5 / 1.10001)
        assert tile["sar"][:, 0, 0].tolist() == [-12, -12]
        assert not tile["opt_valid"][0, 10, 9] and np.isfinite(tile["opt"]).all()
        assert tile["label"][9, 9] == tile["label"][9, 10] == 255
        assert tile["label"][10, 10] == 2 and tile["label"][10, 9] == 0
    same_slot = paths[0].with_name("Ghana_1_S1Hand.tif")
    paths[0].rename(same_slot)
    assert len(sen1_triplets(root)) == 2
    paths[0].write_bytes(same_slot.read_bytes())
    with pytest.raises(ValueError, match="Ambiguous"):
        sen1_triplets(root)
    paths[0].unlink()
    legacy.write_text("Ghana_1\n")
    with pytest.raises(ValueError, match="Conflicting"):
        sen1_triplets(root)
    legacy.unlink()
    split.write_text("Ghana_1\nGhana_1\n")
    with pytest.raises(ValueError, match="duplicate"):
        sen1_triplets(root)
    with rasterio.open(paths[1], "r+") as ds:
        t = ds.transform
        ds.transform = Affine(t.a, t.b, t.c + t.a/4, t.d, t.e, t.f)
    with pytest.raises(ValueError, match="grid mismatch"):
        read_sen1_tile("Ghana_1", same_slot, paths[1], paths[2])


def test_ellipsoid_row_area_total_water_and_margin(tmp_path):
    grid = from_origin(10, 60.02, 0.001, 0.001)
    path = tmp_path / "lat.tif"
    write_tif(path, np.zeros((1, 40, 40), np.int16), grid)
    with rasterio.open(path) as ds:
        area = _row_areas_km2(ds)
        centre = _pixel_area_km2_from_dataset(ds)
    # Independent quadrature of M*N*cos(phi) on the WGS84 surface.
    e2 = 0.0066943799901413165
    def jac(lat):
        return 6378137.0**2 * (1-e2) * np.cos(lat) / (1-e2*np.sin(lat)**2)**2
    phi = np.deg2rad(60)
    step = np.deg2rad(0.001)
    assert centre == pytest.approx(jac(phi) * step**2 / 1e6, rel=1e-10)
    nodes, weights = np.polynomial.legendre.leggauss(5)
    mid = np.deg2rad(60.02 - (np.arange(40) + 0.5)*.001)
    expected = (jac(mid[:, None] + nodes*step/2) @ weights) * step**2 / 2e6
    np.testing.assert_allclose(area, expected, rtol=1e-9)
    feet = tmp_path / "feet.tif"
    write_tif(feet, np.zeros((1, 8, 8), np.int16), Affine(10, 2, 0, 3, -10, 1000), crs="EPSG:2263")
    with rasterio.open(feet) as ds:
        assert _pixel_area_km2_from_dataset(ds) == pytest.approx(106*(1200/3937)**2/1e6)
    lb = np.zeros((40, 40), np.uint8)
    logits = np.zeros((3, 40, 40), np.float32)
    lb[10, 20] = lb[20, 20] = 2
    lb[25, 21] = 255
    logits[1, 20, 20] = logits[2, 28, 20] = logits[1, 25, 21] = logits[2, 0, 0] = 1
    iou, err = water_scores(logits, lb, area)
    assert iou == pytest.approx(1/3) and err == pytest.approx(abs(area[28] - area[10]))
    assert water_scores(logits, lb, area, margin=0)[0] == pytest.approx(1/4)
    assert water_scores(logits, np.full_like(lb, 255), area) is None
    assert water_scores(logits*0, lb*0, area) == (None, 0.0)
    with pytest.raises(ValueError, match="Margin"):
        water_scores(logits, lb, area, margin=20)


def test_sen1_only_resume_and_denominators(tmp_path, monkeypatch):
    archive_root = tmp_path / "source" / "sen1floods11_v1.1"
    chip(archive_root, "Ghana_1")
    chip(archive_root, "Ghana_2", empty=True)
    (archive_root / "splits").mkdir()
    (archive_root / "splits/flood_test_data.txt").write_text("Ghana_1\nGhana_2\n")
    archive = tmp_path / "set.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(archive_root, arcname=archive_root.name)
    out = tmp_path / "out"
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True)
    m0, m1, m5 = "M0_PostSAROnly", "M1_Dual_AlignOFF_JitterOFF", "M5_BiTempSAROnly"
    for mod in [m0, m1]:
        torch.save(dict(model=mod, seed=42, state_dict={}), checkpoints / f"{mod}_seed42.pt")
    (out / "normalizer_s2_s1post.json").write_text(json.dumps(normalizer().to_dict()))
    arts = tmp_path / "audited" / "final_test_spatial"
    arts.mkdir(parents=True)
    historical = arts / "mechanism_per_tile_dir.csv"
    historical.write_bytes(b"historical GEOID rows\n")
    def forbidden(*args, **kwargs):
        pytest.fail("Sen1-only entered a GEOID or CUDA path")
    for name in ("load_geoid_tile", "ensure_metadata", "select_metadata_only_tiles", "aggregate_mechanism_tables"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "empty_cache", forbidden)
    digest = runner._file_digest
    monkeypatch.setattr(runner, "_file_digest", lambda p: forbidden() if p.name == "clean_manifest.json" else digest(p))
    monkeypatch.setattr(runner, "build_model", lambda *a, **kw: torch.nn.Identity())
    calls = []
    def predict(model, tile, normalizer, device, dx_inject, dy_inject):
        assert device.type == "cpu"
        calls.append((tile["tile_key"], dx_inject, dy_inject))
        lg = np.zeros((3, *tile["label"].shape), np.float32)
        lg[1, 10, 10] = lg[2, 10, 11] = 1
        return lg, {}
    monkeypatch.setattr(runner, "predict_whole_tile_stitched", predict)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--sen1-only", "--device", "cpu", "--sen1-tar", str(archive),
                                     "--data-dir", str(tmp_path / "data"), "--out-dir", str(out),
                                     "--artifact-root", str(arts.parent), "--eval-split", "final_test_spatial", "--expected-models", m0, m1, m5,
                                     "--expected-seeds", "42"])
    runner.main()
    csv_path = arts / "sen1floods11_total_water_appendix.csv"
    first = csv_path.read_bytes()
    df = pd.read_csv(csv_path)
    assert len(df) == 4 and set(df.shift_px) == {0, 6}
    assert (df[["n_tiles", "n_valid_tiles", "n_iou_tiles"]].to_numpy() == [2, 1, 1]).all()
    assert (df.TotalWater_IoU == 1).all() and (df.TotalWater_Area_MAE_km2 == 0).all()
    assert len(calls) == 6 and {v[0] for v in calls} == {"Ghana_1"}
    runner.main()
    assert len(calls) == 6 and csv_path.read_bytes() == first
    part = next(arts.rglob(f"{m0}_seed42.json"))
    saved = json.loads(part.read_text())
    saved["rows"][1] = saved["rows"][0]
    saved["rows_sha256"] = runner._rows_digest(saved["rows"])
    part.write_text(json.dumps(saved))
    runner.main()
    assert len(calls) == 7 and csv_path.read_bytes() == first
    assert historical.read_bytes() == b"historical GEOID rows\n"


def test_registration_abstains_on_uninformative_members():
    gen = torch.Generator().manual_seed(17)
    texture = torch.randn((1, 1, 48, 57), generator=gen)
    sar = texture.repeat(5, 1, 1, 1)
    opt = torch.cat((torch.zeros_like(texture), torch.full_like(texture, .7),
                     texture, texture * 1e-9, texture))
    valid = torch.ones_like(opt)
    valid[2] = 0
    oc, sc = build_alignment_cues(opt, sar, valid)
    assert torch.count_nonzero(oc[:4]) == 0
    align = PhaseCorrAlign()
    dx, dy, conf = align.estimate_shift(oc, sc)
    for result in (dx, dy, conf):
        assert result[:4].eq(0).all() and result.isfinite().all()
    # One weak member must not disable a textured member of the same FFT batch.
    dx, dy, conf = align.estimate_shift(torch.cat((texture*0, texture)), torch.cat((texture, texture)))
    assert dx[0] == dy[0] == conf[0] == 0
    assert abs(dx[1]) < .01 and abs(dy[1]) < .01 and conf[1] > .7
    for shape in ((1, 1, 1, 1), (1, 1, 3, 16)):
        x = torch.ones(shape)
        assert all(a.eq(0).all() for a in align.estimate_shift(*build_alignment_cues(x, x)))
    valid = torch.ones_like(texture)
    valid[:, :, 15:21] = 0
    corrupted = torch.where(valid.bool(), texture, float("nan"))
    a, _ = build_alignment_cues(corrupted, texture, valid)
    b, _ = build_alignment_cues(torch.where(valid.bool(), texture, 1e4), texture, valid)
    torch.testing.assert_close(a, b)


def test_fractional_shift_matches_four_neighbour_support():
    h, w = 13, 19
    img = torch.arange(h*w, dtype=torch.float32).reshape(1, h, w)
    mask = torch.ones_like(img, dtype=torch.uint8)
    mask[0, 5, 6] = 0
    for dx, dy in ((0.005, 0), (-.25, .75), (2, -1)):
        shifted, observed, ndwi = apply_whole_tile_optical_shift(img, mask, img*.01, dx, dy)
        for y in range(h):
            for x in range(w):
                xx, yy = x-dx, y-dy
                pts = [(j, i) for j in {math.floor(yy), math.ceil(yy)}
                       for i in {math.floor(xx), math.ceil(xx)}]
                good = all(0 <= j < h and 0 <= i < w and mask[0, j, i] for j, i in pts)
                assert bool(observed[0, y, x]) == good
                expected = yy*w + xx if good else 0
                assert float(shifted[0, y, x]) == pytest.approx(expected, abs=5e-5)
                assert float(ndwi[0, y, x]) == pytest.approx(expected*.01, abs=1e-6)
    restored = apply_whole_tile_optical_shift(*apply_whole_tile_optical_shift(img, mask, img, .5, 0), -.5, 0)
    assert not restored[1][0, 5, 6] and not restored[1][0, 0, -1]


class PatchProbe(torch.nn.Module):
    def forward(self, sar, dem, opt, valid, ndwi, vv):
        x = torch.arange(sar.shape[-1], dtype=sar.dtype, device=sar.device)[None, None, None, :]
        return torch.cat((sar[:, :1], x.expand_as(sar[:, :1]), torch.ones_like(vv)), 1), {}


def synthetic_tile(h, w):
    ramp = np.arange(h*w, dtype=np.float32).reshape(1, h, w) / (h*w)
    return dict(sar=np.repeat(ramp, 2, 0), opt=np.repeat(ramp, 6, 0), dem=None,
                opt_valid=np.ones_like(ramp), opt_ndwi=ramp.copy(), sar_vv_db=ramp.copy(),
                label=np.zeros((h, w), np.uint8))


def test_stitch_covers_rectangles_small_tiles_and_512_without_seams():
    norm = normalizer()
    ps = 256
    axis = np.sin(np.pi*np.arange(1, ps+1)/(ps+1))**2
    win = np.maximum(axis[:, None]*axis[None, :], .001)
    for h, w in ((512, 512), (319, 527), (97, 283), (17, 19)):
        tile = synthetic_tile(h, w)
        logits, _ = predict_whole_tile_stitched(PatchProbe(), tile, norm, CPU, batch_size=2)
        def starts(n):
            last = max(n-ps, 0)
            return sorted(set(range(0, last+1, 192)) | {last})
        accum = np.zeros((h, w))
        weight = np.zeros((h, w))
        for y in starts(h):
            for x in starts(w):
                target = np.s_[y:min(y+ps, h), x:min(x+ps, w)]
                local = win[:min(ps, h-y), :min(ps, w-x)]
                accum[target] += local * np.arange(local.shape[1])
                weight[target] += local
        assert logits.shape == (3, h, w) and weight.min() > 0
        np.testing.assert_allclose(logits[0], tile["sar"][0], atol=3e-7)
        np.testing.assert_allclose(logits[1], accum/weight, atol=6e-5)
        np.testing.assert_allclose(logits[2], 1, atol=1e-7)
    for invalid in ({"stride": 257}, {"stride": 0}, {"batch_size": 0}, {"patch_size": 0}):
        with pytest.raises(ValueError):
            predict_whole_tile_stitched(PatchProbe(), tile, norm, CPU, **invalid)


def test_cache_cast_preserves_extremes_and_rejects_invalid_stats():
    tile = synthetic_tile(16, 16)
    tile["sar"][0, 1, 1] = 70000
    tile["opt_ndwi"][0, 0, 0] = 1e-10
    norm = normalizer()
    packed = pack_normalized_tile(tile, norm, cache_dtype=np.float16)
    assert packed["sar"].dtype == packed["opt_ndwi"].dtype == np.float32
    assert packed["sar"][0, 1, 1] == 70000 and packed["opt_ndwi"][0, 0, 0] != 0
    assert packed["opt"].dtype == np.float16 and packed["opt_valid"].dtype == np.uint8
    np.testing.assert_allclose(packed["opt"].astype("f4"), tile["opt"], rtol=2**-11, atol=2**-25)
    norm.opt_std[0] = 0
    with pytest.raises(ValueError, match="normalizer"):
        pack_normalized_tile(tile, norm, np.float16)
    tile["opt"][0, 3, 3] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        pack_normalized_tile(tile, normalizer(), np.float16)


def test_reference_cache_matches_oracle_and_rejects_stale_inputs():
    label = np.zeros((40, 45), dtype=np.uint8)
    label[5:30, 5:25] = 1
    label[31:34, 10:13] = 2
    label[8, 8] = 255
    logits = np.eye(3, dtype=np.float32)[np.minimum(label, 2)].transpose(2, 0, 1).copy()
    logits[:, 20, 20] = [0, 0, 2]
    native = (label == 2)
    ref = prepare_mechanism_reference(label, margin=0, gsd_m=5)
    out = compute_mechanism_metrics(logits, label, native, reference=ref)
    direct = compute_mechanism_metrics(logits, label, native, margin=0, gsd_m=5)
    np.testing.assert_allclose(list(out.values()), list(direct.values()), equal_nan=True)
    assert out["valid_px"] == 40*45-1 and out["tp_flood_px"] == 9 and out["fn_px"] == 0
    assert out["new_perm_fp_px"] == out["perm_fp_px"] == 1
    assert sum(n for _, _, n in ref.bands) == out["eligible_perm_support_px"]
    assert not ref.valid_inner[7, 7] and not ref.valid_inner[0, 0]
    assert not ref.valid.flags.writeable
    for wrong in ({"margin": 1}, {"gsd_m": 10}):
        with pytest.raises(ValueError, match="mismatch"):
            compute_mechanism_metrics(logits, label, reference=ref, **wrong)
    label[1, 1] = 2
    with pytest.raises(ValueError, match="mismatch"):
        compute_mechanism_metrics(logits, label, reference=ref)
    for bad in (-1, 20):
        with pytest.raises(ValueError):
            prepare_mechanism_reference(label, bad)


def test_temporal_2026_pure_date_filter_and_60m_guard_float_rounding():
    manifest = json.loads((ROOT / "configs" / "clean_manifest.json").read_text(encoding="utf-8"))
    raw = manifest["full_benchmark"]["final_test_temporal_2026"]
    filtered = runner._filter_temporal_2026_records(raw)
    selected = runner.select_metadata_only_tiles(filtered, max_per_comp=4)
    assert len(selected) == 16
    assert len({r["component_id"] for r in selected}) == 4
    assert sorted({r["emsr_id"] for r in selected}) == ["EMSR866", "EMSR868", "EMSR870", "EMSR871"]
    assert all(r["tree"] == "geoid-flood-heldout" for r in selected)
    assert all(all(str(d).startswith("2026") for d in r["s1_post_dates"]) for r in selected)

    # Nominal 10 m grid with slight float mantissa > 10.0 must still exclude exact 6-px nodata distance
    lbl = np.ones((32, 32), dtype=np.uint8)
    lbl[16, 16] = 255
    ref = prepare_mechanism_reference(lbl, margin=0, gsd_m=10.000005)
    assert not ref.eligible_perm[16, 22]  # 6 px away -> excluded
    assert ref.eligible_perm[16, 23]      # 7 px away -> included

    # Match the same threshold convention on the actual shoreline and BF1.
    shoreline = np.zeros((48, 48), np.uint8)
    shoreline[:, 8:] = 1
    near = prepare_mechanism_reference(shoreline, margin=0, gsd_m=10.000005)
    assert near.eligible_perm_60m[24, 13] and not near.eligible_perm_60m[24, 14]
    assert dict((name, mask) for name, mask, _ in near.bands)["50_60m"][24, 13]
    from mst_flood.metrics import compute_euclidean_boundary_f1
    a = np.zeros_like(shoreline, dtype=bool)
    b = a.copy()
    a[24, 8] = b[24, 11] = True
    assert compute_euclidean_boundary_f1(a, b, np.ones_like(a), gsd_m=10.000005)[0] == 1
    row = dict(tree="geoid-flood-heldout", component_id=1, s1_post_dates=["20261101"],
               delineation_time_post="2026-11-02")
    with pytest.raises(ValueError, match="temporal component"):
        runner._filter_temporal_2026_records([row, {**row, "component_id": 2,
                                                    "delineation_time_post": "2018-01-01"}])


def test_analyze_sen1_rejects_corrupted_denominators_and_scores(tmp_path):
    import run_v2_final_stats as stats_mod

    src = ROOT / "results" / "full_benchmark" / "paper_artifacts" / "final_test_spatial" / "sen1floods11_total_water_appendix.csv"
    base = pd.read_csv(src)
    good = tmp_path / "good.csv"
    base.to_csv(good, index=False)
    res = stats_mod.analyze_sen1(good)
    assert len(res["summary"]) == 12 and len(res["deltas_6vs0"]) == 6

    probes = []
    # 1. Single NaN IoU with positive n_iou_tiles
    p1 = base.copy()
    p1.loc[0, "TotalWater_IoU"] = np.nan
    probes.append(("nan_iou_pos_denom", p1, "Mismatch"))
    # 2. Finite IoU paired with zero n_iou_tiles
    p2 = base.copy()
    p2.loc[0, "n_iou_tiles"] = 0
    probes.append(("finite_iou_zero_denom", p2, "Mismatch"))
    # 3. NaN IoU paired with zero n_iou_tiles (missing archived seed)
    p3 = base.copy()
    p3.loc[0, "n_iou_tiles"] = 0
    p3.loc[0, "TotalWater_IoU"] = np.nan
    probes.append(("missing_seed_iou", p3, "Missing seed"))
    # 4. Consistently shifted n_tiles / n_valid_tiles (100/95 instead of 90/88)
    p4 = base.copy()
    p4["n_tiles"] = 100
    p4["n_valid_tiles"] = 95
    probes.append(("shifted_counts", p4, "Inconsistent"))
    # 5. Non-integer denominator count
    p5 = base.copy()
    p5["n_iou_tiles"] = p5["n_iou_tiles"].astype(float)
    p5.loc[0, "n_iou_tiles"] = 85.5
    probes.append(("fractional_denom", p5, "Non-integer"))
    # 6. Out-of-range IoU (> 1.0)
    p6 = base.copy()
    p6.loc[0, "TotalWater_IoU"] = 1.05
    probes.append(("iou_gt_1", p6, "outside"))

    for name, frame, pattern in probes:
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index=False)
        with pytest.raises(ValueError, match=pattern):
            stats_mod.analyze_sen1(path)
