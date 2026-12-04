"""Fetch GEOID-Flood v1.1 catalog metadata and build deterministic preliminary-subset exclusions."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, hf_hub_url
from huggingface_hub.utils import build_hf_headers

REPO = "links-ads/geoid-flood"
REVISION = "v1.1"
SHARD_RE = re.compile(r"^(?P<tree>[^/]+)/shards/(?P<split>[^/]+)/(?P<layer>[^/]+)/[^/]+\.tar$")
PILOT_LAYERS = ("s1rtc", "s2l2a", "dem", "label", "validity", "cloudmask")
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def ensure_metadata(meta_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    meta_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "main_tile_catalog.parquet": "geoid-flood/tile_catalog.parquet",
        "heldout_tile_catalog.parquet": "geoid-flood-heldout/tile_catalog.parquet",
        "shard_index.json.gz": "shard_index.json.gz",
    }
    for local_name, remote_name in targets.items():
        local_path = meta_dir / local_name
        if not local_path.exists():
            hf_hub_download(
                repo_id=REPO,
                filename=remote_name,
                repo_type="dataset",
                revision=REVISION,
                local_dir=str(meta_dir),
            )
            downloaded = meta_dir / remote_name
            if downloaded != local_path and downloaded.exists():
                downloaded.replace(local_path)

    main_df = pd.read_parquet(meta_dir / "main_tile_catalog.parquet")
    held_df = pd.read_parquet(meta_dir / "heldout_tile_catalog.parquet")
    with gzip.open(meta_dir / "shard_index.json.gz", "rt", encoding="utf-8") as f:
        index = json.load(f)
    return main_df, held_df, index


def add_canonical_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["emsr_id"] = df["event_id"].astype(str).str.extract(r"(EMSR\d+)", expand=False)
    df["tile_key"] = (
        df["event_id"].astype(str)
        + "-"
        + df["tile_id"].astype(str)
        + "-"
        + df["bbox_id"].astype(str)
    )
    return df


def build_event_splits(main_df: pd.DataFrame, held_df: pd.DataFrame, seed: int = 42) -> dict:
    main_df = add_canonical_keys(main_df)
    held_df = add_canonical_keys(held_df)

    # Filter eligible events that have clean tiles (invalid_pixel_frac <= 0.25)
    clean_main = main_df[main_df["invalid_pixel_frac"] <= 0.25].copy()
    clean_held = held_df[held_df["invalid_pixel_frac"] <= 0.25].copy()

    # Keep only events with >= 2 clean tiles for robust pilot/benchmark coverage
    event_counts = clean_main.groupby("emsr_id")["tile_key"].count()
    eligible_main_events = sorted(event_counts[event_counts >= 2].index.tolist())

    held_counts = clean_held.groupby("emsr_id")["tile_key"].count()
    eligible_held_events = sorted(held_counts[held_counts >= 2].index.tolist())

    rng = np.random.default_rng(seed)
    perm_main = [eligible_main_events[i] for i in rng.permutation(len(eligible_main_events))]

    # Event-disjoint partition used to reconstruct preliminary-development exclusions
    train_events = sorted(perm_main[:60])
    val_events = sorted(perm_main[60:75])
    cal_events = sorted(perm_main[75:90])
    all_heldout_events = sorted(clean_held["emsr_id"].unique().tolist())

    # Guardrail assertion: zero overlap across all splits
    assert set(train_events).isdisjoint(val_events)
    assert set(train_events).isdisjoint(cal_events)
    assert set(val_events).isdisjoint(cal_events)
    assert (set(train_events) | set(val_events) | set(cal_events)).isdisjoint(all_heldout_events)

    # Small exploratory subset (10 train + 4 calibration + 4 held-out events, 2 tiles each)
    def pick_tiles(df: pd.DataFrame, events: list[str], n_per_event: int = 2) -> list[dict]:
        rows = []
        for eid in events:
            sub = df[df["emsr_id"] == eid].sort_values(
                ["invalid_pixel_frac", "tile_key"], ascending=[True, True]
            )
            chosen = sub.head(n_per_event)
            for _, r in chosen.iterrows():
                rows.append(
                    {
                        "emsr_id": r["emsr_id"],
                        "tile_key": r["tile_key"],
                        "split": str(r["split"]),
                        "invalid_pixel_frac": float(r["invalid_pixel_frac"]),
                        "countries": str(r["countries"]),
                    }
                )
        return rows

    pilot_train_ev = train_events[:10]
    pilot_cal_ev = cal_events[:4]
    pilot_test_ev = eligible_held_events[:4]

    splits = {
        "revision": REVISION,
        "seed": seed,
        "full_benchmark": {
            "train_events": train_events,
            "val_events": val_events,
            "cal_events": cal_events,
            "heldout_test_events": all_heldout_events,
        },
        "pilot": {
            "train_events": pilot_train_ev,
            "cal_events": pilot_cal_ev,
            "heldout_test_events": pilot_test_ev,
            "train_tiles": pick_tiles(clean_main, pilot_train_ev, 2),
            "cal_tiles": pick_tiles(clean_main, pilot_cal_ev, 2),
            "test_tiles": pick_tiles(clean_held, pilot_test_ev, 2),
        },
    }
    return splits


def select_tile_members(
    index: dict,
    tile_keys: set[str],
    layers: tuple[str, ...] = PILOT_LAYERS,
) -> list[dict]:
    selected = []
    found_pairs: set[tuple[str, str]] = set()
    for shard in index["shards"]:
        m = SHARD_RE.match(shard["path"])
        if not m or m["layer"] not in layers:
            continue
        tree = m["tree"]
        layer = m["layer"]
        for rel, (offset, size, sha256) in zip(shard["members"], shard["member_index"], strict=True):
            fname = rel.rsplit("/", 1)[-1]
            # Member filenames start with "{tile_key}_"
            prefix_match = next((tk for tk in tile_keys if fname.startswith(f"{tk}_")), None)
            if prefix_match is not None:
                found_pairs.add((prefix_match, layer))
                selected.append(
                    {
                        "shard": shard["path"],
                        "tree": tree,
                        "layer": layer,
                        "tile_key": prefix_match,
                        "rel": rel,
                        "offset": offset,
                        "size": size,
                        "sha256": sha256,
                    }
                )
    expected = {(tk, ly) for tk in tile_keys for ly in layers}
    missing = expected - found_pairs
    if missing:
        raise RuntimeError(f"Missing {len(missing)} expected tile/layer entries, sample: {sorted(missing)[:5]}")
    return selected


def fetch_member(client: httpx.Client, member: dict, dest_dir: Path) -> str:
    target = dest_dir / member["tree"] / member["rel"]
    if not target.resolve().is_relative_to(dest_dir.resolve()):
        raise ValueError("Shard member outside data directory")
    if target.is_file() and target.stat().st_size == member["size"]:
        with target.open("rb") as stream:
            cached = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                cached.update(block)
        if cached.hexdigest() == member["sha256"]:
            return f"cached:{member['rel']}"

    url = hf_hub_url(REPO, member["shard"], repo_type="dataset", revision=REVISION)
    offset = member["offset"]
    size = member["size"]
    last = offset + size - 1
    headers = {**build_hf_headers(), "Range": f"bytes={offset}-{last}", "Accept-Encoding": "identity"}

    for attempt in range(4):
        try:
            resp = client.get(url, headers=headers, follow_redirects=True, timeout=60.0)
            if resp.status_code in RETRYABLE_STATUS:
                raise RuntimeError(f"HTTP {resp.status_code}")
            if resp.status_code != 206:
                raise ValueError(f"Expected 206, got {resp.status_code} for {member['rel']}")
            data = resp.content
            if len(data) != size:
                raise ValueError(f"Size mismatch {len(data)} != {size}")
            if hashlib.sha256(data).hexdigest() != member["sha256"]:
                raise ValueError(f"SHA256 mismatch for {member['rel']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
                    tmp = Path(stream.name)
                    stream.write(data)
                os.replace(tmp, target)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            return f"ok:{member['rel']}"
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed {member['rel']}: {exc}") from exc
            time.sleep(2 ** attempt)
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()

    meta_dir = args.root / "data" / "geoid_meta"
    pilot_dir = args.root / "data" / "geoid_pilot"
    cfg_path = args.root / "configs" / "geoid_event_splits.json"

    main_df, held_df, index = ensure_metadata(meta_dir)
    splits = build_event_splits(main_df, held_df, seed=42)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"Saved zero-leakage splits -> {cfg_path}")

    pilot = splits["pilot"]
    pilot_tiles = pilot["train_tiles"] + pilot["cal_tiles"] + pilot["test_tiles"]
    tile_keys = {t["tile_key"] for t in pilot_tiles}
    members = select_tile_members(index, tile_keys, PILOT_LAYERS)
    total_mb = sum(m["size"] for m in members) / 1e6
    print(
        f"Pilot selection: {len(tile_keys)} tiles across "
        f"{len(pilot['train_events']) + len(pilot['cal_events']) + len(pilot['heldout_test_events'])} disjoint EMSR events, "
        f"{len(members)} GeoTIFF files, {total_mb:.1f} MB total."
    )
    if args.metadata_only:
        return

    manifest = []
    with httpx.Client(http2=False) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(fetch_member, client, m, pilot_dir): m for m in members}
            done = 0
            for fut in as_completed(futs):
                msg = fut.result()
                done += 1
                if done % 36 == 0 or done == len(futs):
                    print(f"  Progress: {done}/{len(futs)} files ({msg})")
                manifest.append(futs[fut])

    (pilot_dir / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Pilot dataset ready at {pilot_dir}")


if __name__ == "__main__":
    main()
