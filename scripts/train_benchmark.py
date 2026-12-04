"""Multi-seed training for the seven flood segmentation configurations (shared initialization within each 2x2 factorial seed)."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_metadata_and_subset import ensure_metadata, fetch_member, select_tile_members  # noqa: E402
from mst_flood.data import ChannelNormalizer, FloodPatchDataset, load_geoid_tile, pack_normalized_tile  # noqa: E402
from mst_flood.models import DualStreamFloodNet, ResNet34UNet, SAROnlyUNet  # noqa: E402
from mst_flood.shift_sim import apply_whole_tile_optical_shift  # noqa: E402

COLAB_LAYERS = ("s1rtc", "s2l2a", "label", "validity", "cloudmask")

MODEL_REGISTRY = {
    "M0_PostSAROnly": {"use_pre_sar": False, "norm_key": "s2_s1post", "enable_align": False, "use_jitter": False, "family": "post_sar"},
    "M1_Dual_AlignOFF_JitterOFF": {"use_pre_sar": False, "norm_key": "s2_s1post", "enable_align": False, "use_jitter": False, "family": "dual2"},
    "M2_Dual_AlignON_JitterOFF": {"use_pre_sar": False, "norm_key": "s2_s1post", "enable_align": True, "use_jitter": False, "family": "dual2"},
    "M3_Dual_AlignOFF_JitterON": {"use_pre_sar": False, "norm_key": "s2_s1post", "enable_align": False, "use_jitter": True, "family": "dual2"},
    "M4_Dual_AlignON_JitterON": {"use_pre_sar": False, "norm_key": "s2_s1post", "enable_align": True, "use_jitter": True, "family": "dual2"},
    "M5_BiTempSAROnly": {"use_pre_sar": True, "norm_key": "bitemp", "enable_align": False, "use_jitter": False, "family": "bitemp_sar"},
    "M6_ResNet34UNet": {"use_pre_sar": False, "norm_key": "s2_s1post", "enable_align": False, "use_jitter": False, "family": "resnet34"},
}


def build_model(name: str, base_ch: int = 32) -> nn.Module:
    spec = MODEL_REGISTRY[name]
    if name == "M0_PostSAROnly":
        return SAROnlyUNet(sar_ch=2, dem_ch=0, base_ch=base_ch)
    if name == "M5_BiTempSAROnly":
        return SAROnlyUNet(sar_ch=4, dem_ch=0, base_ch=base_ch)
    if spec["family"] == "dual2":
        return DualStreamFloodNet(sar_ch=2, dem_ch=0, base_ch=base_ch, enable_align=spec["enable_align"])
    if name == "M6_ResNet34UNet":
        return ResNet34UNet(sar_ch=2, dem_ch=0)
    raise ValueError(f"Unhandled model {name}")


def select_metadata_only_tiles(records: list[dict], max_per_comp: int = 4) -> list[dict]:
    """Deterministic geographic spread per connected component WITHOUT reading label.tif."""
    df = pd.DataFrame(records)
    df["minx"] = df["bbox_lonlat"].apply(lambda b: b[0])
    chosen = []
    for _, grp in df.groupby("component_id"):
        sub = grp.sort_values(["minx", "invalid_pixel_frac", "tile_key"])
        if len(sub) > max_per_comp:
            picks = np.linspace(0, len(sub) - 1, max_per_comp, dtype=int)
            sub = sub.iloc[picks]
        chosen.extend(sub.drop(columns=["minx"]).to_dict(orient="records"))
    return chosen


def _detect_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 16.0


def _rss_gb() -> float:
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/content/geoid_clean"))
    parser.add_argument("--out-dir", type=Path, default=Path("./results_jars"))
    parser.add_argument("--max-tiles-per-comp", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1042, 2042])
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_REGISTRY.keys()),
    )
    args = parser.parse_args()

    for m in args.models:
        if m not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {m}; expected one of {list(MODEL_REGISTRY)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    manifest = json.loads((ROOT / "configs" / "clean_manifest.json").read_text(encoding="utf-8"))
    train_meta = select_metadata_only_tiles(manifest["full_benchmark"]["train"], max_per_comp=args.max_tiles_per_comp)

    meta_dir = args.data_dir / "meta"
    ensure_metadata(meta_dir)
    with gzip.open(meta_dir / "shard_index.json.gz", "rt", encoding="utf-8") as f:
        index = json.load(f)

    members = select_tile_members(index, {t["tile_key"] for t in train_meta}, layers=COLAB_LAYERS)
    print(f"Downloading {len(train_meta)} train tiles ({len(members)} files)...", flush=True)
    with httpx.Client(http2=False) as client:
        with ThreadPoolExecutor(max_workers=12) as pool:
            for fut in as_completed([pool.submit(fetch_member, client, m, args.data_dir) for m in members]):
                fut.result()

    # Fit & persist both normalizers strictly on train tiles
    need_norms = {MODEL_REGISTRY[m]["norm_key"] for m in args.models}
    normalizers: dict[str, ChannelNormalizer] = {}
    for nk in sorted(need_norms):
        np_path = args.out_dir / f"normalizer_{nk}.json"
        if np_path.exists():
            normalizers[nk] = ChannelNormalizer.from_dict(json.loads(np_path.read_text(encoding="utf-8")))
        else:
            use_pre = nk == "bitemp"
            loaded = [load_geoid_tile(args.data_dir, t["tree"], t["tile_key"], use_pre_sar=use_pre) for t in train_meta]
            norm = ChannelNormalizer().fit(loaded)
            np_path.write_text(json.dumps(norm.to_dict(), indent=2), encoding="utf-8")
            normalizers[nk] = norm
            del loaded
            gc.collect()

    ram_gb = _detect_ram_gb()
    cache_dtype = np.float32 if ram_gb >= 24.0 else np.float16
    num_workers = 2 if (sys.platform != "win32" and ram_gb >= 24.0) else 0
    print(f"System RAM={ram_gb:.1f} GB -> FloodPatchDataset cache_dtype={np.dtype(cache_dtype).name}, num_workers={num_workers}", flush=True)

    # Create deterministic shared initial weights for DualStreamFloodNet (2x2 M1-M4 per seed)
    shared_dual_inits: dict[int, dict[str, torch.Tensor]] = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        shared_dual_inits[seed] = {
            k: v.detach().cpu().clone()
            for k, v in DualStreamFloodNet(sar_ch=2, dem_ch=0, base_ch=args.base_ch, enable_align=False).state_dict().items()
        }

    weights = torch.tensor([0.5, 1.5, 2.5], device=device, dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=weights, ignore_index=255)

    # Group runs by norm_key so all 163 train tiles are loaded+packed into compact cache once per modality set
    norm_order = [nk for nk in ("s2_s1post", "bitemp") if nk in need_norms]
    for nk in norm_order:
        models_for_nk = [m for m in args.models if MODEL_REGISTRY[m]["norm_key"] == nk]
        pending_pairs = [
            (seed, m_name)
            for seed in args.seeds
            for m_name in models_for_nk
            if not (ckpt_dir / f"{m_name}_seed{seed}.pt").exists()
        ]
        if not pending_pairs:
            print(f"All checkpoints for norm_key={nk} already exist; skipping preload.", flush=True)
            continue

        use_pre = nk == "bitemp"
        t_load = time.time()
        print(f"Preloading & packing {len(train_meta)} train tiles (norm_key={nk}, use_pre_sar={use_pre}, dtype={np.dtype(cache_dtype).name})...", flush=True)

        def _load_pack(tmeta: dict) -> dict:
            raw = load_geoid_tile(args.data_dir, tmeta["tree"], tmeta["tile_key"], use_pre_sar=use_pre)
            return pack_normalized_tile(raw, normalizers[nk], cache_dtype=cache_dtype)

        with ThreadPoolExecutor(max_workers=4) as pool:
            packed_tiles = list(pool.map(_load_pack, train_meta))
        gc.collect()
        print(f"Packed {len(packed_tiles)} tiles in {time.time() - t_load:.1f}s (VmRSS={_rss_gb():.2f} GB).", flush=True)

        for seed, m_name in pending_pairs:
            spec = MODEL_REGISTRY[m_name]
            tag = f"{m_name}_seed{seed}"
            out_ckpt = ckpt_dir / f"{tag}.pt"

            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            dl_gen = torch.Generator().manual_seed(seed)

            ds = FloodPatchDataset(
                pre_packed_tiles=packed_tiles,
                normalizer=normalizers[nk],
                patch_size=256,
                stride=256,
                augment=False,
                oversample_flood=True,
                return_native_dtype=True,
                seed=seed,
                use_pre_sar=spec["use_pre_sar"],
                use_dem=False,
                cache_dtype=cache_dtype,
            )
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=True,
                generator=dl_gen,
                num_workers=num_workers,
                persistent_workers=(num_workers > 0),
                pin_memory=(device.type == "cuda"),
                drop_last=True,
            )

            model = build_model(m_name, base_ch=args.base_ch)
            if spec["family"] == "dual2":
                model.load_state_dict(shared_dual_inits[seed])
            model = model.to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
            jit_rng = np.random.default_rng(seed + 777)
            aug_rng = np.random.default_rng(seed + 1337)

            print(
                f"\n=== Training {tag} (chips={len(ds)}, batches={len(loader)}, use_pre_sar={spec['use_pre_sar']}, "
                f"align={spec['enable_align']}, jitter={spec['use_jitter']}) ===",
                flush=True,
            )
            t0 = time.time()
            for ep in range(1, args.epochs + 1):
                model.train()
                ep_loss = 0.0
                nb = 0
                for batch in loader:
                    sar = batch["sar"].to(device, non_blocking=True).float()
                    opt_x = batch["opt"].to(device, non_blocking=True).float()
                    ov = batch["opt_valid"].to(device, non_blocking=True).float()
                    ndwi = batch["opt_ndwi"].to(device, non_blocking=True).float()
                    vv = batch["sar_vv_db"].to(device, non_blocking=True).float()
                    lbl = batch["label"].to(device, non_blocking=True).long()

                    if aug_rng.random() < 0.5:
                        sar, opt_x, ov, ndwi, vv, lbl = (
                            torch.flip(t, dims=[-1]) for t in (sar, opt_x, ov, ndwi, vv, lbl)
                        )
                    if aug_rng.random() < 0.5:
                        sar, opt_x, ov, ndwi, vv, lbl = (
                            torch.flip(t, dims=[-2]) for t in (sar, opt_x, ov, ndwi, vv, lbl)
                        )

                    if spec["use_jitter"] and jit_rng.random() < 0.50:
                        dx_j = float(jit_rng.uniform(-4.0, 4.0))
                        dy_j = float(jit_rng.uniform(-4.0, 4.0))
                        opt_x, ov, ndwi = apply_whole_tile_optical_shift(opt_x, ov, ndwi, dx_j, dy_j)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits, _ = model(sar, None, opt_x, ov, ndwi, vv)
                        probs = torch.softmax(logits, dim=1)
                        valid = lbl != 255
                        dice = 0.0
                        for c in (1, 2):
                            tc = ((lbl == c) & valid).float()
                            pc = probs[:, c] * valid.float()
                            dice = dice + (1.0 - (2.0 * (pc * tc).sum() + 1e-5) / (pc.sum() + tc.sum() + 1e-5))
                        loss = ce(logits, lbl) + 0.25 * dice
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.item())
                    nb += 1
                sched.step()
                if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                    print(f"  [{tag}] ep {ep:02d}/{args.epochs} loss={ep_loss/max(1,nb):.4f} ({time.time()-t0:.1f}s)", flush=True)

            torch.save(
                {
                    "model": m_name,
                    "seed": seed,
                    "base_ch": args.base_ch,
                    "use_pre_sar": spec["use_pre_sar"],
                    "norm_key": spec["norm_key"],
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                out_ckpt,
            )
            model.cpu()
            del loader, ds, model, opt, sched, scaler
            torch.cuda.empty_cache()
            gc.collect()

        del packed_tiles
        gc.collect()

    print(f"Benchmark training finished -> {args.out_dir}")


if __name__ == "__main__":
    main()
