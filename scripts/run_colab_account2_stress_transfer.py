"""JARS evaluator: Runs all mechanism modes (incl. M1 same-weight conditions), balanced opposite dirs, & strict Sen1Floods11 appendix."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import rasterio
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_metadata_and_subset import ensure_metadata, fetch_member, select_tile_members  # noqa: E402
from mst_flood.data import ChannelNormalizer, load_geoid_tile  # noqa: E402
from mst_flood.metrics import aggregate_mechanism_tables, compute_mechanism_metrics, prepare_mechanism_reference  # noqa: E402
from mst_flood.models import predict_whole_tile_stitched  # noqa: E402
from mst_flood.sen1 import (  # noqa: E402
    _load_sen1floods11_test_prefixes, _pixel_area_km2_from_dataset, read_sen1_tile,
    sen1_triplets, water_scores,
)
from mst_flood.shift_sim import get_direction_vectors  # noqa: E402
from run_colab_account1_benchmark import (  # noqa: E402
    COLAB_LAYERS,
    MODEL_REGISTRY,
    build_model,
    select_metadata_only_tiles,
)


SAR_ONLY_MODELS = {"M0_PostSAROnly", "M5_BiTempSAROnly"}


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluation_signature(args, normalizers: dict[str, ChannelNormalizer], device: torch.device, *, sen1=False) -> str:
    settings = {
        "scope": "sen1" if sen1 else "geoid",
        "normalizers": {name: value.to_dict() for name, value in normalizers.items()
                        if not sen1 or name == "s2_s1post"},
        "libraries": [np.__version__, pd.__version__, scipy.__version__,
                      rasterio.__version__, rasterio.__gdal_version__],
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
    }
    if not sen1:
        settings.update(split=args.eval_split, shifts=args.shifts, max_tiles_per_comp=args.max_tiles_per_comp)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8"))
    paths = [
        Path(__file__),
        ROOT / "scripts" / "run_colab_account1_benchmark.py",
        *(ROOT / "src" / "mst_flood" / name for name in ("models.py", "alignment.py", "data.py", "shift_sim.py")),
    ]
    if sen1:
        paths.append(ROOT / "src" / "mst_flood" / "sen1.py")
    else:
        paths.extend([ROOT / "configs" / "clean_manifest.json", ROOT / "src" / "mst_flood" / "metrics.py",
                      ROOT / "scripts" / "fetch_metadata_and_subset.py"])
    for path in paths:
        digest.update(_file_digest(path).encode("ascii"))
    return digest.hexdigest()


@contextmanager
def _atomic_text(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", prefix=f"{path.stem}.",
            suffix=".tmp", dir=path.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            yield stream
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _rows_digest(rows) -> str:
    body = json.dumps(rows, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("ascii")).hexdigest()


def _resume_rows(path, checkpoint_hash, fields, expected, required, run_hash):
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["checkpoint_sha256"] != checkpoint_hash or saved["version"] != 2 or saved["run_sha256"] != run_hash:
            return None
        rows = saved["rows"]
        if not isinstance(rows, list) or len(rows) != len(expected) or _rows_digest(rows) != saved["rows_sha256"]:
            return None
        if any(not isinstance(row, dict) or not required.issubset(row) for row in rows):
            return None
        keys = {tuple(row[field] for field in fields) for row in rows}
        if keys != expected:
            return None
        if "n_valid_tiles" in required:
            for row in rows:
                n, v, i = (row[k] for k in ("n_tiles", "n_valid_tiles", "n_iou_tiles"))
                area, iou = row["TotalWater_Area_MAE_km2"], row["TotalWater_IoU"]
                if not (0 <= i <= v <= n and v > 0 and area >= 0):
                    return None
                if not ((i == 0 and iou is None) or (i > 0 and iou is not None and 0 <= iou <= 1)):
                    return None
        # Restore numerical NaNs for pandas reductions, including all-missing metric columns.
        return [{k: (float("nan") if v is None and k != "s2_to_s1post_days" else v)
                 for k, v in row.items()} for row in rows]
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None


def _save_rows(path: Path, checkpoint_hash: str, rows: list[dict], run_hash: str) -> None:
    clean = [{k: (None if isinstance(v, float) and np.isnan(v) else v)
              for k, v in row.items()} for row in rows]
    envelope = {"version": 2, "run_sha256": run_hash, "checkpoint_sha256": checkpoint_hash,
                "rows_sha256": _rows_digest(clean), "rows": clean}
    with _atomic_text(path) as stream:
        json.dump(envelope, stream, allow_nan=False, separators=(",", ":"))


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    with _atomic_text(path) as stream:
        frame.to_csv(stream, index=False)


def _alignment_modes(model_name: str) -> tuple[str, ...]:
    if model_name == "M1_Dual_AlignOFF_JitterOFF":
        return ("force_align_off", "force_align_on", "force_align_on_conf1", "known_inverse")
    return ("model_default",)


def _model_from_record(checkpoint, checkpoint_hash, spec, device):
    content = checkpoint.read_bytes()
    if hashlib.sha256(content).hexdigest() != checkpoint_hash:
        raise ValueError(f"Checkpoint changed during evaluation: {checkpoint}")
    payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    if (payload["model"], payload["seed"]) != (spec["model"], spec["seed"]):
        raise ValueError(f"Model/seed mismatch in {checkpoint}")
    for k in ("norm_key", "use_pre_sar"):
        if k in payload and payload[k] != spec[k]:
            raise ValueError(f"Checkpoint {k} mismatch in {checkpoint}")
    model = build_model(spec["model"], base_ch=int(payload.get("base_ch", 32)))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def evaluate_sen1floods11_appendix(sen1_tar, extract_dir, ckpt_records, normalizer, device, resume_dir, run_hash):
    eligible = [record for record in ckpt_records if not record[2]["use_pre_sar"]]
    if not eligible:
        raise ValueError("Sen1Floods11 requires a post-SAR checkpoint")
    if not extract_dir.exists():
        extract_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=extract_dir.parent, prefix="sen1-extract-") as staging:
            target = Path(staging) / "dataset"
            target.mkdir()
            with tarfile.open(sen1_tar, "r:gz") as tf:
                tf.extractall(target, filter="data")
            try:
                target.rename(extract_dir)
            except OSError:
                if not extract_dir.is_dir():
                    raise

    tiles = sen1_triplets(extract_dir)
    fields = ("dataset", "model", "seed", "shift_px", "n_tiles")
    required = {"TotalWater_IoU", "TotalWater_Area_MAE_km2", "n_valid_tiles", "n_iou_tiles"}
    rows = []
    for checkpoint, checkpoint_hash, spec in eligible:
        mod = spec["model"]
        dataset = "Sen1Floods11_TotalWater"
        shifts = (0.0, 6.0)
        part = resume_dir / checkpoint.with_suffix(".json").name
        expected = {(dataset, mod, spec["seed"], sh, len(tiles)) for sh in shifts}
        saved = _resume_rows(part, checkpoint_hash, fields, expected, required, run_hash)
        if saved is not None:
            rows.extend(saved)
            print(f"[Sen1Floods11] {checkpoint.stem}: resumed", flush=True)
            continue
        model = _model_from_record(checkpoint, checkpoint_hash, spec, device)
        model_shifts = shifts[:1] if mod in SAR_ONLY_MODELS else shifts
        ious = {sh: [] for sh in model_shifts}
        errors = {sh: [] for sh in model_shifts}
        for triplet in tiles:
            td = read_sen1_tile(*triplet)
            label = td["label"]
            if min(label.shape) <= 16:
                raise ValueError(f"Eight-pixel margin leaves no interior in {triplet[0]}")
            if not (label[8:-8, 8:-8] != 255).any():
                continue
            for sh in model_shifts:
                tile_ious, tile_errors = [], []
                for _, dx, dy in get_direction_vectors(sh):
                    logits, _ = predict_whole_tile_stitched(model, td, normalizer, device, dx_inject=dx, dy_inject=dy)
                    iou, error = water_scores(logits, label, td["row_area_km2"])
                    if iou is not None:
                        tile_ious.append(iou)
                    tile_errors.append(error)
                if tile_ious:
                    ious[sh].append(float(np.mean(tile_ious)))
                errors[sh].append(float(np.mean(tile_errors)))
        if not errors[0.0]:
            raise ValueError("No valid SAR/label support on the official test split")
        model_rows = []
        for sh in shifts:
            source = 0.0 if mod in SAR_ONLY_MODELS else sh
            model_rows.append(dict(dataset=dataset, model=mod, seed=spec["seed"], shift_px=sh,
                                   n_tiles=len(tiles), n_valid_tiles=len(errors[source]),
                                   n_iou_tiles=len(ious[source]),
                                   TotalWater_IoU=float(np.mean(ious[source])) if ious[source] else float("nan"),
                                   TotalWater_Area_MAE_km2=float(np.mean(errors[source]))))
        del model
        _save_rows(part, checkpoint_hash, model_rows, run_hash)
        rows.extend(model_rows)
        print(f"[Sen1Floods11] {checkpoint.stem}: saved", flush=True)
    return pd.DataFrame(rows)


def _filter_temporal_2026_records(records: list[dict]) -> list[dict]:
    """Retain strictly 2026 heldout observations (exclude historical pre-2026 events sharing a component)."""
    filtered = [
        r for r in records
        if r.get("tree") == "geoid-flood-heldout"
        and str(r.get("delineation_time_post", ""))[:4] == "2026"
        and bool(r.get("s1_post_dates"))
        and all(str(d).startswith("2026") for d in r["s1_post_dates"])
    ]
    if not filtered or {r["component_id"] for r in records} != {r["component_id"] for r in filtered}:
        raise ValueError("A temporal component has no eligible held-out 2026 observation")
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--eval-split",
        choices=["gateway_dev", "dev", "final_test_spatial", "final_test_temporal_2026"],
        default="gateway_dev",
    )
    parser.add_argument("--expected-models", nargs="+", default=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--expected-seeds", nargs="+", type=int, default=[42, 1042, 2042])
    parser.add_argument("--shifts", nargs="+", type=float, default=[0.0, 3.0, 6.0])
    parser.add_argument("--max-tiles-per-comp", type=int, default=4)
    parser.add_argument("--sen1-tar", type=Path, default=None)
    parser.add_argument("--sen1-only", action="store_true", help="Run only Sen1Floods11 appendix without re-running GEOID split")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--artifact-root", type=Path, help="Output parent for split artifacts; weights stay in --out-dir")
    parser.add_argument("--device", choices=("cpu", "auto"), default="auto")
    args = parser.parse_args()
    if any(len(v) != len(set(v)) for v in (args.expected_models, args.expected_seeds, args.shifts)):
        parser.error("Expected models, seeds and shifts must be unique")
    if not args.sen1_only and (args.max_tiles_per_comp < 1 or not all(np.isfinite(s) and s >= 0 for s in args.shifts)):
        parser.error("GEOID needs a positive tile limit and finite nonnegative shifts")
    if args.sen1_only and args.sen1_tar is None:
        raise ValueError("--sen1-only requires --sen1-tar")
    if args.sen1_tar is not None and not args.sen1_tar.is_file():
        raise FileNotFoundError(f"Requested Sen1Floods11 archive is missing: {args.sen1_tar}")

    art_dir = (args.artifact_root or args.out_dir / "paper_artifacts") / args.eval_split
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")

    # Strict checkpoint & normalizer verification (never accept half-finished globs)
    ckpt_records: list[tuple[Path, str, dict]] = []
    need_norms: set[str] = set()
    for mod in args.expected_models:
        if mod not in MODEL_REGISTRY:
            raise ValueError(f"Unknown expected model {mod}")
        spec = MODEL_REGISTRY[mod]
        if args.sen1_only and spec["use_pre_sar"]:
            continue
        need_norms.add(spec["norm_key"])
        for sd in args.expected_seeds:
            cp = args.out_dir / "checkpoints" / f"{mod}_seed{sd}.pt"
            if not cp.exists():
                raise FileNotFoundError(f"Missing expected checkpoint: {cp}")
            ckpt_records.append((cp, _file_digest(cp), {"model": mod, "seed": sd, **spec}))

    if args.sen1_tar is not None and "s2_s1post" not in need_norms:
        parser.error("Sen1Floods11 needs at least one model with post-event SAR only as its SAR input")
    normalizers: dict[str, ChannelNormalizer] = {}
    for nk in sorted(need_norms):
        np_p = args.out_dir / f"normalizer_{nk}.json"
        if not np_p.exists():
            raise FileNotFoundError(f"Missing required normalizer: {np_p}")
        normalizers[nk] = ChannelNormalizer.from_dict(json.loads(np_p.read_text(encoding="utf-8")))

    if not args.sen1_only:
        signature = _evaluation_signature(args, normalizers, device)
        resume_dir = art_dir / "resume" / signature[:20]
        manifest = json.loads((ROOT / "configs" / "clean_manifest.json").read_text(encoding="utf-8"))
        if args.eval_split == "gateway_dev":
            eval_meta = manifest["gateway"]["dev_tiles"]
        else:
            split_records = manifest["full_benchmark"][args.eval_split]
            if args.eval_split == "final_test_temporal_2026":
                split_records = _filter_temporal_2026_records(split_records)
            eval_meta = select_metadata_only_tiles(split_records, max_per_comp=args.max_tiles_per_comp)

        cases = [(float(shift), *direction) for shift in args.shifts for direction in get_direction_vectors(shift)]
        completed = {}
        for checkpoint, checkpoint_hash, payload in ckpt_records:
            part_path = resume_dir / "geoid" / checkpoint.with_suffix(".json").name
            fields = ("model", "seed", "align_mode", "tile_key", "component_id", "emsr_id",
                      "snapshot_id", "shift_px", "dir_deg")
            expected = {(payload["model"], payload["seed"], mode, t["tile_key"], t["component_id"],
                         t["emsr_id"], t["snapshot_id"], shift, angle)
                        for t in eval_meta for mode in _alignment_modes(payload["model"])
                        for shift, angle, _, _ in cases}
            required = {"valid_px", "fp_px", "fn_px", "Perm_FP_km2", "Bg_FP_km2", "FN_km2",
                        "Gross_Error_km2", "True_Flood_km2", "Pred_Flood_km2",
                        "PermWater_IoU", "Flood_IoU", "Perm_Boundary_F1_30m", "Flood_Boundary_F1_30m",
                        "new_perm_fp_px", "new_perm_fp_60m_px", "inc_err_px"}
            saved = _resume_rows(part_path, checkpoint_hash, fields, expected, required, signature)
            if saved is not None:
                completed[checkpoint] = saved

        print(
            f"[{args.eval_split}] {len(ckpt_records)} weights verified, {len(eval_meta)} tiles, "
            f"device={device}, {len(completed)} model results already saved",
            flush=True,
        )
        if not args.skip_download and len(completed) < len(ckpt_records):
            meta_dir = args.data_dir / "meta"
            ensure_metadata(meta_dir)
            with gzip.open(meta_dir / "shard_index.json.gz", "rt", encoding="utf-8") as f:
                index = json.load(f)
            members = select_tile_members(index, {t["tile_key"] for t in eval_meta}, layers=COLAB_LAYERS)
            print(f"[{args.eval_split}] Preparing {len(members)} tile files", flush=True)
            with httpx.Client(http2=False) as client:
                with ThreadPoolExecutor(max_workers=12) as pool:
                    for fut in as_completed([pool.submit(fetch_member, client, m, args.data_dir) for m in members]):
                        fut.result()

        dir_rows = []
        for index, (checkpoint, checkpoint_hash, payload) in enumerate(ckpt_records, start=1):
            tag = f"[{args.eval_split} {index}/{len(ckpt_records)}] {checkpoint.stem}"
            if checkpoint in completed:
                dir_rows.extend(completed[checkpoint])
                print(f"{tag}: resumed", flush=True)
                continue

            started = time.monotonic()
            print(f"{tag}: evaluating {len(eval_meta)} tiles", flush=True)
            mod = payload["model"]
            sd = int(payload["seed"])
            use_pre = bool(payload.get("use_pre_sar", False))
            nk = payload.get("norm_key", "bitemp" if use_pre else "s2_s1post")
            norm_cur = normalizers[nk]
            model = _model_from_record(checkpoint, checkpoint_hash, payload, device)
            modes = _alignment_modes(mod)
            native_mode = modes[0]
            sar_only = mod in SAR_ONLY_MODELS
            model_rows = []

            for tile_index, tmeta in enumerate(eval_meta, start=1):
                td = load_geoid_tile(args.data_dir, tmeta["tree"], tmeta["tile_key"], use_pre_sar=use_pre, use_dem=False, require_common_pre=True)
                lg0, meta0 = predict_whole_tile_stitched(model, td, norm_cur, device, align_mode=native_mode)
                reference = prepare_mechanism_reference(td["label"], margin=8, gsd_m=td["gsd_m"])
                sar_metrics = None

                for mode in modes:
                    if mode == native_mode:
                        mode_logits, mode_meta = lg0, meta0
                    else:
                        mode_logits, mode_meta = predict_whole_tile_stitched(model, td, norm_cur, device, align_mode=mode)
                    native_flood = mode_logits.argmax(axis=0) == 2
                    for shift, direction, dx_in, dy_in in cases:
                        if sar_only or (dx_in == 0.0 and dy_in == 0.0):
                            logits, alignment = mode_logits, mode_meta
                        else:
                            logits, alignment = predict_whole_tile_stitched(
                                model, td, norm_cur, device, dx_inject=dx_in, dy_inject=dy_in, align_mode=mode,
                            )
                        if sar_metrics is None:
                            metrics = compute_mechanism_metrics(
                                logits, td["label"], native_flood_mask=native_flood,
                                pixel_area_km2=td["pixel_area_km2"], reference=reference,
                            )
                            if sar_only:
                                sar_metrics = metrics
                        else:
                            metrics = sar_metrics

                        model_rows.append({
                            "model": mod,
                            "seed": sd,
                            "align_mode": mode,
                            "shift_px": shift,
                            "dir_deg": direction,
                            "component_id": int(tmeta["component_id"]),
                            "emsr_id": tmeta["emsr_id"],
                            "snapshot_id": tmeta["snapshot_id"],
                            "tile_key": tmeta["tile_key"],
                            "utm_crs": tmeta["utm_crs"],
                            "s2_to_s1post_days": tmeta["s2_to_s1post_days"],
                            "dx_inject": dx_in,
                            "dy_inject": dy_in,
                            "dx_hat": alignment["dx_hat"],
                            "dy_hat": alignment["dy_hat"],
                            "align_conf": alignment["align_conf"],
                            "applied_dx": alignment["applied_dx"],
                            "applied_dy": alignment["applied_dy"],
                            "inc_err_px": float(np.hypot(
                                (alignment["dx_hat"] - meta0["dx_hat"]) - dx_in,
                                (alignment["dy_hat"] - meta0["dy_hat"]) - dy_in,
                            )) if hasattr(model, "aligner") else float("nan"),
                            **metrics,
                        })
                if tile_index % 10 == 0:
                    print(f"{tag}: {tile_index}/{len(eval_meta)} tiles", flush=True)

            model.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            part_path = resume_dir / "geoid" / checkpoint.with_suffix(".json").name
            _save_rows(part_path, checkpoint_hash, model_rows, signature)
            dir_rows.extend(model_rows)
            print(f"{tag}: saved in {time.monotonic() - started:.0f}s", flush=True)

        dir_df = pd.DataFrame(dir_rows)
        tile_avg_df, snap_df, comp_df = aggregate_mechanism_tables(dir_df)
        _write_csv(art_dir / "mechanism_per_tile_dir.csv", dir_df)
        _write_csv(art_dir / "mechanism_per_tile_avg.csv", tile_avg_df)
        _write_csv(art_dir / "mechanism_per_snapshot.csv", snap_df)
        _write_csv(art_dir / "mechanism_component_summary.csv", comp_df)
        print(f"[{args.eval_split}] GEOID CSVs saved", flush=True)

    if args.sen1_tar is not None and "s2_s1post" in normalizers:
        archive_hash = _file_digest(args.sen1_tar)
        signature = _evaluation_signature(args, normalizers, device, sen1=True)
        run_hash = hashlib.sha256((signature + archive_hash).encode("ascii")).hexdigest()
        resume_dir = art_dir / "resume" / "sen1floods11" / run_hash[:20]
        sen1_df = evaluate_sen1floods11_appendix(
            args.sen1_tar, args.data_dir / f"sen1floods11_extracted_{archive_hash[:20]}",
            ckpt_records, normalizers["s2_s1post"], device, resume_dir, run_hash,
        )
        _write_csv(art_dir / "sen1floods11_total_water_appendix.csv", sen1_df)

    print(f"Exported JARS mechanism artifacts -> {art_dir}", flush=True)


if __name__ == "__main__":
    main()
