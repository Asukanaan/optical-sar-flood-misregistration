"""Build a frozen, strictly blind spatial + product graph manifest for GEOID-Flood v1.1 (JARS protocol)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_metadata_and_subset import add_canonical_keys, build_event_splits, ensure_metadata  # noqa: E402

RETROSPECTIVE_2026_EVENTS = {"EMSR857", "EMSR861", "EMSR864", "EMSR865"}
TS_RE = re.compile(r"_(\d{8}T\d{6})_")
DATE_RE = re.compile(r"_(\d{8})T\d{6}_")
MAX_INVALID_FRAC = 0.20
PUBLISHED_LF_SHA256 = "8e77b597e43112576da15f217c4c689ea616ffcf2becb478cabe05c2e6df6ef8"


def parse_wkb_bbox(b: bytes) -> tuple[float, float, float, float]:
    if not isinstance(b, (bytes, bytearray)) or len(b) < 45:
        raise ValueError("Invalid WKB polygon geometry")
    bo = "<" if b[0] == 1 else ">"
    n_pts = struct.unpack(bo + "I", b[9:13])[0]
    pts = struct.unpack(bo + f"{2 * n_pts}d", b[13 : 13 + 16 * n_pts])
    xs, ys = pts[0::2], pts[1::2]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def parse_product_dates(products: object) -> list[datetime]:
    if products is None:
        return []
    out: list[datetime] = []
    for p in list(products):
        m = TS_RE.search(str(p))
        if m:
            try:
                out.append(datetime.strptime(m.group(1), "%Y%m%dT%H%M%S"))
            except ValueError:
                pass
    return out


def extract_s1_post_dates(products: object) -> list[str]:
    if products is None:
        return []
    dates: set[str] = set()
    for p in list(products):
        m = DATE_RE.search(str(p))
        if m:
            dates.add(m.group(1))
    return sorted(dates)


def min_optical_to_sar_days(s2_prods: object, s1post_prods: object) -> float:
    d_s2 = parse_product_dates(s2_prods)
    d_s1 = parse_product_dates(s1post_prods)
    if not d_s2 or not d_s1:
        return float("nan")
    return float(min(abs((t1 - t2).total_seconds()) / 86400.0 for t1 in d_s2 for t2 in d_s1))


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_clean_manifest(root: Path, seed: int = 2026, buffer_deg: float = 0.01) -> dict:
    meta_dir = root / "data" / "geoid_meta"
    main_df, held_df, _ = ensure_metadata(meta_dir)

    # Load preliminary-development activation exclusion list; if absent in a fresh rebuild,
    # derive it deterministically via the same build_event_splits(..., seed=42) helper
    # used by `python scripts/fetch_metadata_and_subset.py --metadata-only`.
    old_pilot_emsrs: set[str] = set()
    old_splits_p = root / "configs" / "geoid_event_splits.json"
    if old_splits_p.exists():
        old_s = json.loads(old_splits_p.read_text(encoding="utf-8"))
    else:
        old_s = build_event_splits(main_df, held_df, seed=42)
    for k in ("train_events", "cal_events", "heldout_test_events"):
        old_pilot_emsrs.update(old_s["pilot"][k])

    main_df = add_canonical_keys(main_df)
    held_df = add_canonical_keys(held_df)

    # Preserve preliminary development and training activations excluded from held-out tests
    dev_seed_emsrs = {
        "EMSR151", "EMSR165", "EMSR166", "EMSR228", "EMSR261", "EMSR265",
        "EMSR292", "EMSR293", "EMSR333", "EMSR411", "EMSR429", "EMSR460",
        "EMSR712", "EMSR728",
    }
    gw_train_seed_emsrs = {
        "EMSR176", "EMSR251", "EMSR267", "EMSR268", "EMSR284", "EMSR314",
        "EMSR319", "EMSR332", "EMSR416", "EMSR470", "EMSR561", "EMSR754",
    }
    all_exposed_emsrs = old_pilot_emsrs | dev_seed_emsrs | gw_train_seed_emsrs

    main_df["tree"] = "geoid-flood"
    held_df["tree"] = "geoid-flood-heldout"
    held_df["cluster_id"] = -1

    common_cols = [
        "tree", "event_id", "emsr_id", "tile_id", "bbox_id", "tile_key",
        "cluster_id", "utm_crs", "delineation_time_post", "is_valid",
        "invalid_pixel_frac", "countries", "geometry",
        "s1_pre_products", "s1_post_products", "s2_pre_products", "split",
    ]
    all_df = pd.concat([main_df[common_cols], held_df[common_cols]], ignore_index=True)

    boxes = np.array([parse_wkb_bbox(g) for g in all_df["geometry"]], dtype=np.float64)
    all_df["minx"], all_df["miny"], all_df["maxx"], all_df["maxy"] = boxes.T
    all_df["s2_to_s1post_days"] = [
        min_optical_to_sar_days(s2p, s1p)
        for s2p, s1p in zip(all_df["s2_pre_products"], all_df["s1_post_products"])
    ]
    all_df["s1_post_dates"] = [extract_s1_post_dates(s1p) for s1p in all_df["s1_post_products"]]
    all_df["snapshot_id"] = [
        f"{eid}__{'_'.join(sdates) if sdates else 'unk'}__{str(dt)[:10]}"
        for eid, sdates, dt in zip(all_df["emsr_id"], all_df["s1_post_dates"], all_df["delineation_time_post"])
    ]

    n = len(all_df)
    uf = UnionFind(n)

    # 1. Union by emsr_id
    by_emsr: dict[str, list[int]] = defaultdict(list)
    for i, eid in enumerate(all_df["emsr_id"]):
        by_emsr[str(eid)].append(i)
    for idxs in by_emsr.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 2. Union by cluster_id (>= 0)
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for i, cid in enumerate(all_df["cluster_id"]):
        if int(cid) >= 0:
            by_cluster[int(cid)].append(i)
    for idxs in by_cluster.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 3. Union by shared Copernicus source product ID
    by_prod: dict[str, list[int]] = defaultdict(list)
    prod_sets: list[set[str]] = []
    for i, (p1, p2, p3) in enumerate(
        zip(all_df["s1_pre_products"], all_df["s1_post_products"], all_df["s2_pre_products"])
    ):
        l1 = list(p1) if p1 is not None else []
        l2 = list(p2) if p2 is not None else []
        l3 = list(p3) if p3 is not None else []
        pset = {str(x) for x in (l1 + l2 + l3)}
        prod_sets.append(pset)
        for pr in pset:
            by_prod[pr].append(i)
    for idxs in by_prod.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # 4. Union by buffered WKB bbox intersection (0.01 deg ~ 1.1 km)
    bminx = boxes[:, 0] - buffer_deg
    bminy = boxes[:, 1] - buffer_deg
    bmaxx = boxes[:, 2] + buffer_deg
    bmaxy = boxes[:, 3] + buffer_deg

    cell_size = 0.25
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i in range(n):
        ix0, ix1 = int(np.floor(bminx[i] / cell_size)), int(np.floor(bmaxx[i] / cell_size))
        iy0, iy1 = int(np.floor(bminy[i] / cell_size)), int(np.floor(bmaxy[i] / cell_size))
        for cx in range(ix0, ix1 + 1):
            for cy in range(iy0, iy1 + 1):
                grid[(cx, cy)].append(i)

    checked_pairs: set[tuple[int, int]] = set()
    for cell_idxs in grid.values():
        if len(cell_idxs) < 2:
            continue
        for a_pos in range(len(cell_idxs)):
            i = cell_idxs[a_pos]
            for b_pos in range(a_pos + 1, len(cell_idxs)):
                j = cell_idxs[b_pos]
                if uf.find(i) == uf.find(j):
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if bmaxx[i] >= bminx[j] and bminx[i] <= bmaxx[j] and bmaxy[i] >= bminy[j] and bminy[i] <= bmaxy[j]:
                    uf.union(i, j)

    all_df["component_id"] = [uf.find(i) for i in range(n)]

    # Unified eligibility rule: is_valid == True AND invalid_pixel_frac <= 0.20
    qual = all_df[(all_df["is_valid"]) & (all_df["invalid_pixel_frac"] <= MAX_INVALID_FRAC)].copy()

    comp_meta: list[dict] = []
    for cid, grp in qual.groupby("component_id"):
        if len(grp) < 2:
            continue
        full_grp = all_df[all_df["component_id"] == cid]
        all_emsrs = set(full_grp["emsr_id"].unique().tolist())
        is_retro_2026 = not all_emsrs.isdisjoint(RETROSPECTIVE_2026_EVENTS)
        is_dev = not all_emsrs.isdisjoint(dev_seed_emsrs)
        is_exposed = not all_emsrs.isdisjoint(all_exposed_emsrs)
        has_2026_heldout = ("geoid-flood-heldout" in set(grp["tree"].unique())) and not is_retro_2026
        comp_meta.append(
            {
                "component_id": int(cid),
                "n_qual_tiles": int(len(grp)),
                "emsr_ids": sorted(grp["emsr_id"].unique().tolist()),
                "is_retro_2026": is_retro_2026,
                "is_dev": is_dev,
                "historically_exposed": is_exposed,
                "has_2026_heldout": has_2026_heldout,
            }
        )

    retro_comps = [c for c in comp_meta if c["is_retro_2026"]]
    dev_comps = [c for c in comp_meta if c["is_dev"] and not c["is_retro_2026"]]
    blind_pool = [c for c in comp_meta if not c["historically_exposed"] and not c["is_retro_2026"] and not c["is_dev"]]
    exposed_non_dev_train = [c for c in comp_meta if c["historically_exposed"] and not c["is_retro_2026"] and not c["is_dev"]]

    temporal_2026_comps = [c for c in blind_pool if c["has_2026_heldout"]]
    blind_main_comps = [c for c in blind_pool if not c["has_2026_heldout"]]

    rng = np.random.default_rng(seed)
    perm_main = [blind_main_comps[i] for i in rng.permutation(len(blind_main_comps))]
    final_spatial_comps = perm_main[:20]
    train_comps = perm_main[20:] + exposed_non_dev_train

    assert len(temporal_2026_comps) == 4, f"Expected 4 untouched 2026 heldout components, got {len(temporal_2026_comps)}"
    assert len(final_spatial_comps) == 20
    assert len(dev_comps) == 8

    comp_to_role: dict[int, str] = {}
    comp_exposed: dict[int, bool] = {}
    for c in comp_meta:
        comp_exposed[c["component_id"]] = bool(c["historically_exposed"])
    for role, clist in [
        ("train", train_comps),
        ("dev", dev_comps),
        ("final_test_spatial", final_spatial_comps),
        ("final_test_temporal_2026", temporal_2026_comps),
        ("retrospective_pilot", retro_comps),
    ]:
        for c in clist:
            comp_to_role[c["component_id"]] = role

    all_df["role"] = all_df["component_id"].map(lambda x: comp_to_role.get(int(x), "unused"))

    # Strict zero-leakage verification across ALL 5 active roles
    active_roles = ["train", "dev", "final_test_spatial", "final_test_temporal_2026", "retrospective_pilot"]
    role_sets = {}
    for role in active_roles:
        sub = all_df[all_df["role"] == role]
        cids = set(int(x) for x in sub["cluster_id"].unique() if int(x) >= 0)
        emsrs = set(sub["emsr_id"].unique().tolist())
        prods: set[str] = set()
        for idx in sub.index:
            prods.update(prod_sets[idx])
        role_sets[role] = {"emsr": emsrs, "cluster": cids, "prods": prods, "idxs": sub.index.to_numpy()}

    for i_r in range(len(active_roles)):
        for j_r in range(i_r + 1, len(active_roles)):
            ra, rb = active_roles[i_r], active_roles[j_r]
            sa, sb = role_sets[ra], role_sets[rb]
            assert sa["emsr"].isdisjoint(sb["emsr"]), f"EMSR overlap {ra} vs {rb}"
            assert sa["cluster"].isdisjoint(sb["cluster"]), f"Cluster overlap {ra} vs {rb}"
            assert sa["prods"].isdisjoint(sb["prods"]), f"Product overlap {ra} vs {rb}"
            ia, ib = sa["idxs"], sb["idxs"]
            if len(ia) and len(ib):
                ox = (bmaxx[ia][:, None] >= bminx[ib][None, :]) & (bminx[ia][:, None] <= bmaxx[ib][None, :])
                oy = (bmaxy[ia][:, None] >= bminy[ib][None, :]) & (bminy[ia][:, None] <= bmaxy[ib][None, :])
                assert not np.any(ox & oy), f"Spatial buffered overlap {ra} vs {rb}"

    # Ensure held-out test splits exclude all activations inspected during preliminary development
    for blind_role in ("final_test_spatial", "final_test_temporal_2026"):
        assert role_sets[blind_role]["emsr"].isdisjoint(all_exposed_emsrs), f"{blind_role} leaked exposed EMSRs!"

    def _tile_rec(r: pd.Series) -> dict:
        return {
            "tile_key": str(r["tile_key"]),
            "emsr_id": str(r["emsr_id"]),
            "snapshot_id": str(r["snapshot_id"]),
            "s1_post_dates": list(r["s1_post_dates"]),
            "delineation_time_post": str(r["delineation_time_post"]),
            "utm_crs": str(r["utm_crs"]),
            "tree": str(r["tree"]),
            "component_id": int(r["component_id"]),
            "historically_exposed": bool(comp_exposed.get(int(r["component_id"]), False)),
            "invalid_pixel_frac": float(r["invalid_pixel_frac"]),
            "s2_to_s1post_days": None if pd.isna(r["s2_to_s1post_days"]) else float(r["s2_to_s1post_days"]),
            "bbox_lonlat": [float(r["minx"]), float(r["miny"]), float(r["maxx"]), float(r["maxy"])],
            "countries": str(r["countries"]),
        }

    # Build small development subset (24 train + 31 dev tiles)
    gw_train_cids = sorted(
        [c["component_id"] for c in train_comps if not set(c["emsr_ids"]).isdisjoint(gw_train_seed_emsrs)]
    )[:12]
    gw_train_tiles = []
    for cid in gw_train_cids:
        sub = qual[qual["component_id"] == cid].sort_values(["invalid_pixel_frac", "tile_key"]).head(2)
        gw_train_tiles.extend([_tile_rec(r) for _, r in sub.iterrows()])

    gw_dev_tiles = []
    for c in sorted(dev_comps, key=lambda x: x["component_id"]):
        sub = qual[qual["component_id"] == c["component_id"]].sort_values(["minx", "miny", "tile_key"])
        if len(sub) > 4:
            picks = np.linspace(0, len(sub) - 1, 4, dtype=int)
            sub = sub.iloc[picks]
        gw_dev_tiles.extend([_tile_rec(r) for _, r in sub.iterrows()])

    manifest = {
        "revision": "v1.1",
        "max_invalid_pixel_frac": MAX_INVALID_FRAC,
        "seed": seed,
        "buffer_deg": buffer_deg,
        "historically_exposed_emsrs": sorted(all_exposed_emsrs),
        "role_summary": {
            r: {
                "n_components": int(all_df[all_df["role"] == r]["component_id"].nunique()),
                "n_emsr_events": int(len(role_sets[r]["emsr"])),
                "n_qual_tiles": int(len(qual[qual["component_id"].isin(all_df[all_df["role"] == r]["component_id"].unique())])),
                "emsr_events": sorted(role_sets[r]["emsr"]),
            }
            for r in active_roles
        },
        "gateway": {
            "train_tiles": gw_train_tiles,
            "dev_tiles": gw_dev_tiles,
        },
        "full_benchmark": {
            role: [_tile_rec(r) for _, r in qual[qual["component_id"].isin(all_df[all_df["role"] == role]["component_id"].unique())].iterrows()]
            for role in active_roles
        },
    }
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=None, help="Optional alternate manifest output path.")
    parser.add_argument("--verify-published", action="store_true", help="Assert exact LF-normalized SHA-256 match against the published manifest.")
    args = parser.parse_args()

    manifest = build_clean_manifest(args.root)
    out_p = args.output if args.output is not None else (args.root / "configs" / "clean_manifest.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Force deterministic LF line endings for cross-platform SHA-256 reproducibility.
    raw_json = json.dumps(manifest, indent=2).replace("\r\n", "\n")
    raw_bytes = raw_json.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if args.verify_published or digest != PUBLISHED_LF_SHA256:
        if digest != PUBLISHED_LF_SHA256:
            raise RuntimeError(
                f"Rebuilt manifest LF SHA-256 ({digest}) does not match published ({PUBLISHED_LF_SHA256}). "
                "Verify GEOID-Flood v1.1 catalogs and run `python scripts/fetch_metadata_and_subset.py --metadata-only` first."
            )
    out_p.write_bytes(raw_bytes)
    sha_p = out_p.with_suffix(".sha256")
    sha_p.write_bytes(f"{digest}  {out_p.name}\n".encode("utf-8"))

    print(f"Saved frozen blind manifest -> {out_p} (LF sha256={digest[:16]}..., verified={digest == PUBLISHED_LF_SHA256})")
    for r, s in manifest["role_summary"].items():
        print(f"  {r:26s}: comps={s['n_components']:3d}, events={s['n_emsr_events']:3d}, qual_tiles={s['n_qual_tiles']:4d}")
    print(f"  Gateway: train={len(manifest['gateway']['train_tiles'])}, dev={len(manifest['gateway']['dev_tiles'])}")


if __name__ == "__main__":
    main()
