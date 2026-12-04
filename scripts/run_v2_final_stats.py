"""Compute complete paired v2 statistical audit and tables for the SPIE JARS manuscript.

Reads only the clean v2 CSV artifacts under:
  results/full_benchmark/paper_artifacts/final_test_spatial/
  results/full_benchmark/paper_artifacts/final_test_temporal_2026/
plus configs/clean_manifest.json and checkpoint parameter counts.

Produces:
  results/full_benchmark/v2_final_stats.json
  results/full_benchmark/v2_final_stats.md
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ART_ROOT = ROOT / "results" / "full_benchmark" / "paper_artifacts"
CKPT_DIR = ROOT / "results" / "full_benchmark" / "checkpoints"
OUT_JSON = ROOT / "results" / "full_benchmark" / "v2_final_stats.json"
OUT_MD = ROOT / "results" / "full_benchmark" / "v2_final_stats.md"

MODELS = [
    "M0_PostSAROnly",
    "M1_Dual_AlignOFF_JitterOFF",
    "M2_Dual_AlignON_JitterOFF",
    "M3_Dual_AlignOFF_JitterON",
    "M4_Dual_AlignON_JitterON",
    "M5_BiTempSAROnly",
    "M6_ResNet34UNet",
]
OFF, ON, CF1, INV = "force_align_off", "force_align_on", "force_align_on_conf1", "known_inverse"
NATIVE = {m: OFF if m == MODELS[1] else "model_default" for m in MODELS}
CON = ["model", "seed", "align_mode", "shift_px"]
CMP, EVT, SID, TID = "component_id", "emsr_id", "snapshot_id", "tile_key"
SK = [CMP, EVT, SID]
TK = SK + [TID]

IO, BF, PB, PI = "Flood_IoU", "Flood_Boundary_F1_30m", "Perm_Boundary_F1_30m", "PermWater_IoU"
FP, BG, FN, G, N, SB = (
    "Perm_FP_km2",
    "Bg_FP_km2",
    "FN_km2",
    "Gross_Error_km2",
    "Net_Abs_Error_km2",
    "Signed_Bias_km2",
)
PRIMARY = [IO, BF, PB, FP, G, N]
SCORES = [PI, IO, PB, BF]
AREAS = [FP, BG, FN, G, N, SB]
METRICS = AREAS + SCORES
U, A, E, H = (
    "new_perm_fp_px",
    "new_perm_fp_60m_px",
    "eligible_perm_support_px",
    "eligible_perm_60m_support_px",
)
SH = [U, A, E, H]
BANDS = ["0_10m", "10_20m", "20_30m", "30_40m", "40_50m", "50_60m", "gt60m"]
REPS, RNGSEED, TOL = 50000, 20261201, 1e-10


@lru_cache(None)
def _draws(n: int) -> np.ndarray:
    return np.random.default_rng(RNGSEED).integers(0, n, size=(REPS, n), dtype=np.int16)


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(arr[_draws(len(arr))].mean(axis=1), [0.025, 0.975])
    return (float(lo), float(hi))


def exact_wilcoxon(delta: np.ndarray) -> tuple[float, float]:
    d = np.round(np.asarray(delta, dtype=float), 12)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return (0.0, 1.0)
    ranks = np.rint(2 * stats.rankdata(np.abs(d))).astype(int)
    nsum = int(ranks.sum())
    ways = np.zeros(nsum + 1, dtype=np.int64)
    ways[0] = 1
    for r in ranks:
        ways[r:] += ways[:-r].copy()
    pos = int(ranks[d > 0].sum())
    small = min(pos, nsum - pos)
    p = min(1.0, float(2 * ways[: small + 1].sum()) / float(2 ** len(d)))
    return (small / 2.0, p)


def holm(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    q = np.empty(len(p), dtype=float)
    q[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return q


def paired_summary(delta: np.ndarray) -> dict[str, Any]:
    a = np.asarray(delta, dtype=float)
    a = a[np.isfinite(a)]
    lo, hi = boot_ci(a)
    w, p = exact_wilcoxon(a)
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)) if len(a) else float("nan"),
        "median": float(np.median(a)) if len(a) else float("nan"),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else float("nan"),
        "ci_lo": lo,
        "ci_hi": hi,
        "W": w,
        "p": p,
        "pos": int((a > TOL).sum()),
        "neg": int((a < -TOL).sum()),
        "zero": int((np.abs(a) <= TOL).sum()),
    }


def short_m(series: pd.Series) -> pd.Series:
    return series.str.split("_").str[0]


def load_split(split: str) -> dict[str, pd.DataFrame]:
    folder = ART_ROOT / split
    return {
        "dir": pd.read_csv(folder / "mechanism_per_tile_dir.csv"),
        "tile": pd.read_csv(folder / "mechanism_per_tile_avg.csv"),
        "snap": pd.read_csv(folder / "mechanism_per_snapshot.csv"),
        "summary": pd.read_csv(folder / "mechanism_component_summary.csv"),
    }


def _max_diff(left: pd.DataFrame, right: pd.DataFrame) -> float:
    if not left.index.is_unique or not right.index.is_unique or not left.index.equals(right.index):
        raise ValueError("Different or duplicate aggregation keys")
    if not left.columns.equals(right.columns):
        raise ValueError("Different metric columns")
    a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    if np.isinf(a).any() or np.isinf(b).any() or not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("Invalid or mismatched metric support")
    keep = np.isfinite(a)
    return float(np.abs(a[keep] - b[keep]).max(initial=0.0))


def verify_reconciliation(raw: dict[str, pd.DataFrame]) -> dict[str, Any]:
    d, t, s, q = raw["dir"], raw["tile"], raw["snap"], raw["summary"]
    checks: dict[str, Any] = {}
    if d.empty or d.duplicated(CON + TK + ["dir_deg"]).any():
        raise ValueError("Empty or duplicate per-direction rows")
    # 1. Tile avg reconciliation
    tilecols = [c for c in t.columns if c not in CON + TK and pd.api.types.is_numeric_dtype(t[c])]
    ta = d.groupby(CON + TK, as_index=False)[tilecols].mean()
    m1 = t.set_index(CON + TK).sort_index()
    m2 = ta.set_index(CON + TK).sort_index()
    max_tile_diff = _max_diff(m1[tilecols], m2[tilecols])
    checks["tile_reconc_max_diff"] = max_tile_diff

    # 2. Snapshot reconciliation
    fields = [c for c in s.columns if c not in CON + SK + [N, SB] and pd.api.types.is_numeric_dtype(s[c])]
    how = {c: ("mean" if c in SCORES else "sum") for c in fields}
    sd = d.groupby(CON + SK + ["dir_deg"], as_index=False).agg(how)
    sd[SB] = sd["Pred_Flood_km2"] - sd["True_Flood_km2"]
    sd[N] = sd[SB].abs()
    sa = sd.drop(columns="dir_deg").groupby(CON + SK, as_index=False).mean()
    s1 = s.set_index(CON + SK).sort_index()
    s2 = sa.set_index(CON + SK).sort_index()
    common_s = [c for c in s.columns if c not in CON + SK and pd.api.types.is_numeric_dtype(s[c])]
    checks["snap_reconc_max_diff"] = _max_diff(s1[common_s], s2[common_s])

    # 3. Component summary reconciliation
    comp = sa.groupby(CON + [CMP], as_index=False)[METRICS].mean()
    cmean = comp.groupby(CON, as_index=False)[METRICS].mean().set_index(CON).sort_index()
    qmean = q.set_index(CON).sort_index()[METRICS]
    checks["summary_reconc_max_diff"] = _max_diff(cmean, qmean)

    # 4. SAR-only invariance
    sar_max = {}
    for m in ["M0_PostSAROnly", "M5_BiTempSAROnly"]:
        sub = d[d["model"] == m]
        base = sub[sub["shift_px"] == 0].set_index(["seed", TID])[METRICS]
        nz = sub[sub["shift_px"] > 0].set_index(["seed", TID])[METRICS]
        b_aligned = base.reindex(nz.index)
        if not base.index.is_unique or not nz.index.isin(base.index).all():
            raise ValueError(f"Missing native SAR rows for {m}")
        sar_max[m] = _max_diff(nz.reset_index(drop=True), b_aligned.reset_index(drop=True))
    checks["sar_invariance_max_diff"] = sar_max

    # 5. M1 0 px same-mode new_perm_fp == 0
    m1_0 = d[(d["model"] == MODELS[1]) & (d["shift_px"] == 0)]
    checks["m1_0px_new_perm_fp_max"] = {
        k: float(v) for k, v in m1_0.groupby("align_mode")[U].max().items()
    }

    # 6. inc_err_px non-null counts for non-align models
    checks["inc_err_nonnull_6px"] = {
        m.split("_")[0]: int(d[(d["model"] == m) & (d["shift_px"] == 6)]["inc_err_px"].notna().sum())
        for m in MODELS
    }
    checks["inf_count"] = int(
        sum(int(np.isinf(df.select_dtypes("number")).sum().sum()) for df in raw.values())
    )
    if (
        max(checks[k] for k in ("tile_reconc_max_diff", "snap_reconc_max_diff", "summary_reconc_max_diff")) > 1e-7
        or max(sar_max.values()) > TOL
        or checks["inf_count"]
        or max(checks["m1_0px_new_perm_fp_max"].values(), default=0) != 0
    ):
        raise ValueError(f"Aggregate or metric invariant failed: {checks}")
    return checks


def analyze_split(split: str) -> dict[str, Any]:
    raw = load_split(split)
    d, t, s, q = raw["dir"], raw["tile"], raw["snap"], raw["summary"]
    for df in (d, t, s, q):
        df["m"] = short_m(df["model"])

    out: dict[str, Any] = {}
    out["checks"] = verify_reconciliation(raw)

    # Footprint metadata
    meta = d[TK + ["utm_crs", "s2_to_s1post_days"]].drop_duplicates()
    s0_m1 = s[(s["m"] == "M1") & (s["align_mode"] == OFF) & (s["shift_px"] == 0) & (s["seed"] == 42)]
    d0_m1 = d[(d["m"] == "M1") & (d["align_mode"] == OFF) & (d["shift_px"] == 0) & (d["seed"] == 42)]
    out["footprint"] = {
        "n_components": int(meta[CMP].nunique()),
        "n_emsrs": int(meta[EVT].nunique()),
        "emsr_ids": sorted(meta[EVT].unique().tolist()),
        "n_snapshots": int(meta[SID].nunique()),
        "n_tiles": int(meta[TID].nunique()),
        "n_utm_crs": int(meta["utm_crs"].nunique()),
        "valid_area_km2": float(s0_m1["Valid_Area_km2"].sum()),
        "valid_px": int(round(s0_m1["valid_px"].sum())),
        "true_flood_km2": float(s0_m1["True_Flood_km2"].sum()),
        "true_perm_px": int(round(s0_m1["true_perm_px"].sum())),
        "eligible_perm_px": int(round(s0_m1[E].sum())),
        "eligible_perm_60m_px": int(round(s0_m1[H].sum())),
        "eligible_perm_60m_share_pct": float(100.0 * s0_m1[H].sum() / s0_m1[E].sum()),
        "days_min": float(meta["s2_to_s1post_days"].min()),
        "days_median": float(meta["s2_to_s1post_days"].median()),
        "days_max": float(meta["s2_to_s1post_days"].max()),
        "days_le30": int((meta["s2_to_s1post_days"] <= 30).sum()),
        "days_30_90": int(((meta["s2_to_s1post_days"] > 30) & (meta["s2_to_s1post_days"] <= 90)).sum()),
        "days_gt90": int((meta["s2_to_s1post_days"] > 90).sum()),
        "snaps_zero_true_flood": int((s0_m1["true_flood_px"] == 0).sum()),
        "snaps_zero_true_perm": int((s0_m1["true_perm_px"] == 0).sum()),
        "tiles_zero_true_flood": int((d0_m1["true_flood_px"] == 0).sum()),
        "tiles_zero_true_perm": int((d0_m1["true_perm_px"] == 0).sum()),
        "m1_seed42_0px_perm_bf1_empty_tiles": int(d0_m1["Perm_Both_Empty"].sum()),
        "m1_seed42_0px_flood_bf1_empty_tiles": int(d0_m1["Flood_Both_Empty"].sum()),
    }

    # Component-level means averaged across 3 seeds
    perseed_comp = s.groupby(["m", "align_mode", "shift_px", "seed", CMP], as_index=False)[METRICS].mean()
    percomp = perseed_comp.groupby(["m", "align_mode", "shift_px", CMP], as_index=False)[METRICS].mean()

    # Table 1: Component means for all (m, align_mode, shift_px)
    comp_table = []
    for (m, am, sh), g in percomp.groupby(["m", "align_mode", "shift_px"]):
        row: dict[str, Any] = {"m": m, "align_mode": am, "shift_px": float(sh), "n_comp": int(len(g))}
        for col in METRICS:
            row[col] = float(g[col].mean())
        comp_table.append(row)
    out["component_means"] = comp_table

    # Table 2: Snapshot sums (averaged over 3 seeds) for all (m, align_mode, shift_px)
    snap_sums = []
    for (m, am, sh), g in s.groupby(["m", "align_mode", "shift_px"]):
        by_seed = g.groupby("seed")[AREAS + SH].sum()
        row = {"m": m, "align_mode": am, "shift_px": float(sh)}
        for col in AREAS + SH:
            row[col] = float(by_seed[col].mean())
        snap_sums.append(row)
    out["snapshot_sums"] = snap_sums

    # Paired contrasts for M1 same-weight interventions
    m1_c = percomp[percomp["m"] == "M1"]
    m1_contrasts = []
    # (a) Shift contrasts within each M1 mode
    for am in [OFF, ON, CF1, INV]:
        sub = m1_c[m1_c["align_mode"] == am]
        base = sub[sub["shift_px"] == 0].set_index(CMP)
        for sh in [3.0, 6.0]:
            cur = sub[sub["shift_px"] == sh].set_index(CMP)
            for col in PRIMARY + [BG, FN, SB, PI]:
                m1_contrasts.append(
                    {
                        "family": "m1_shift",
                        "contrast": f"M1_{am}_{int(sh)}vs0",
                        "metric": col,
                        **paired_summary((cur[col] - base[col]).to_numpy()),
                    }
                )
    # (b) Mode contrasts at fixed shift (0, 3, 6)
    for sh in [0.0, 3.0, 6.0]:
        sub = m1_c[m1_c["shift_px"] == sh].pivot(index=CMP, columns="align_mode", values=PRIMARY + [BG, FN, PI])
        for a_mode, b_mode in [(ON, OFF), (CF1, OFF), (INV, OFF), (CF1, ON), (INV, ON)]:
            for col in PRIMARY + [BG, FN, PI]:
                m1_contrasts.append(
                    {
                        "family": f"m1_mode_sh{int(sh)}",
                        "contrast": f"{a_mode}_minus_{b_mode}",
                        "metric": col,
                        **paired_summary((sub[col][a_mode] - sub[col][b_mode]).to_numpy()),
                    }
                )
    # Apply Holm within primary M1 6px mode comparisons on PRIMARY metrics
    df_mc = pd.DataFrame(m1_contrasts)
    df_mc["q_holm"] = np.nan
    mask_p = (df_mc["family"] == "m1_mode_sh6") & (
        df_mc["contrast"].isin([f"{ON}_minus_{OFF}", f"{CF1}_minus_{ON}", f"{INV}_minus_{OFF}"])
    ) & (df_mc["metric"].isin(PRIMARY))
    df_mc.loc[mask_p, "q_holm"] = holm(df_mc.loc[mask_p, "p"].to_numpy())
    out["m1_contrasts"] = df_mc.to_dict("records")

    # All-model native 6-vs-0 and 3-vs-0 shift effects + 2x2 factorial + M5 contrasts
    nat_c = percomp[percomp["align_mode"].isin([OFF, "model_default"])]
    model_shifts = []
    for m, g in nat_c.groupby("m"):
        base = g[g["shift_px"] == 0].set_index(CMP)
        for sh in [3.0, 6.0]:
            cur = g[g["shift_px"] == sh].set_index(CMP)
            for col in PRIMARY + [BG, FN, SB, PI]:
                model_shifts.append(
                    {
                        "m": m,
                        "shift_px": float(sh),
                        "metric": col,
                        **paired_summary((cur[col] - base[col]).to_numpy()),
                    }
                )
    df_ms = pd.DataFrame(model_shifts)
    df_ms["q_holm"] = np.nan
    m_fus = df_ms["m"].isin(["M1", "M2", "M3", "M4", "M6"]) & df_ms["metric"].isin(PRIMARY)
    df_ms.loc[m_fus, "q_holm"] = holm(df_ms.loc[m_fus, "p"].to_numpy())
    out["model_shift_effects"] = df_ms.to_dict("records")

    # 2x2 factorial (M1..M4) & M5 pairs at shift 0 and 6
    fac_rows = []
    for sh in [0.0, 6.0]:
        piv = nat_c[nat_c["shift_px"] == sh].pivot(index=CMP, columns="m", values=PRIMARY)
        for col in PRIMARY:
            z = piv[col]
            a0, a1 = z["M2"] - z["M1"], z["M4"] - z["M3"]
            j0, j1 = z["M3"] - z["M1"], z["M4"] - z["M2"]
            for name, vals in [
                ("AlignON_main", (a0 + a1) / 2.0),
                ("JitterON_main", (j0 + j1) / 2.0),
                ("Interaction", a1 - a0),
                ("M2_minus_M1", a0),
                ("M3_minus_M1", j0),
                ("M4_minus_M1", z["M4"] - z["M1"]),
                ("M5_minus_M1", z["M5"] - z["M1"]),
                ("M5_minus_M2", z["M5"] - z["M2"]),
                ("M5_minus_M4", z["M5"] - z["M4"]),
                ("M6_minus_M1", z["M6"] - z["M1"]),
            ]:
                fac_rows.append(
                    {"shift_px": float(sh), "contrast": name, "metric": col, **paired_summary(vals.to_numpy())}
                )
    out["factorial_and_model_contrasts"] = fac_rows

    # Shoreline distance bands (Table 3) for M1
    s_m1 = s[s["m"] == "M1"]
    elig_by_band = {
        b: int(round(s_m1[(s_m1["align_mode"] == OFF) & (s_m1["shift_px"] == 0) & (s_m1["seed"] == 42)][f"elig_perm_{b}_px"].sum()))
        for b in BANDS
    }
    band_table = []
    for b in BANDS:
        row = {"band": b, "eligible_px": elig_by_band[b]}
        for label, am, sh in [
            ("NoWarp_0", OFF, 0.0),
            ("NoWarp_3", OFF, 3.0),
            ("NoWarp_6", OFF, 6.0),
            ("EstWarp_0", ON, 0.0),
            ("EstWarp_6", ON, 6.0),
            ("Conf1_6", CF1, 6.0),
            ("KnownInv_6", INV, 6.0),
        ]:
            sub = s_m1[(s_m1["align_mode"] == am) & (s_m1["shift_px"] == sh)]
            fp_px = sub.groupby("seed")[f"perm_fp_{b}_px"].sum().mean()
            row[label + "_rate_pct"] = float(100.0 * fp_px / elig_by_band[b]) if elig_by_band[b] > 0 else float("nan")
            row[label + "_area_km2"] = float(fp_px * 1e-4)
        band_table.append(row)
    out["shoreline_bands_m1"] = band_table

    # Shoreline enrichment across all 5 fusion models + M1 modes (at 3 and 6 px)
    shore_rows = []
    shore_comp_detail = []
    for (m, am, sh), g in s[s["shift_px"] > 0].groupby(["m", "align_mode", "shift_px"]):
        if m in ("M0", "M5"):
            continue
        # Pooled across seeds & snapshots
        tot_new = float(g[U].sum())
        tot_near = float(g[A].sum())
        tot_e = float(g[E].sum())
        tot_h = float(g[H].sum())
        pooled_share = tot_near / tot_new if tot_new > 0 else float("nan")
        pooled_support = tot_h / tot_e if tot_e > 0 else float("nan")
        # Per-seed pooled share
        seed_shares = {}
        for sd_val, gs in g.groupby("seed"):
            seed_shares[int(sd_val)] = float(gs[A].sum() / gs[U].sum()) if gs[U].sum() > 0 else float("nan")
        # Component-level paired excess (share - support)
        uc = g.groupby(["seed", CMP], as_index=False)[SH].sum()
        uc["share"] = np.where(uc[U] > 0, uc[A] / uc[U], np.nan)
        uc["support"] = np.where(uc[E] > 0, uc[H] / uc[E], np.nan)
        uc["excess"] = uc["share"] - uc["support"]
        cc = uc.groupby(CMP, as_index=False)[["share", "support", "excess"]].mean()
        w = cc.dropna(subset=["excess"])
        ps = paired_summary(w["excess"].to_numpy())
        shore_rows.append(
            {
                "m": m,
                "align_mode": am,
                "shift_px": float(sh),
                "pooled_share_pct": 100.0 * pooled_share,
                "pooled_support_pct": 100.0 * pooled_support,
                "enrichment_ratio": pooled_share / pooled_support if pooled_support > 0 else float("nan"),
                "eff_new_px": tot_new / g["seed"].nunique(),
                "eff_new_60m_px": tot_near / g["seed"].nunique(),
                "seed_shares_pct": {k: 100.0 * v for k, v in seed_shares.items()},
                "n_comp_defined": int(len(w)),
                "comp_share_mean_pct": float(100.0 * w["share"].mean()),
                "comp_support_mean_pct": float(100.0 * w["support"].mean()),
                "comp_excess_mean_pp": float(100.0 * ps["mean"]),
                "comp_excess_ci_lo_pp": float(100.0 * ps["ci_lo"]),
                "comp_excess_ci_hi_pp": float(100.0 * ps["ci_hi"]),
                "comp_excess_p": ps["p"],
                "comp_excess_pos": ps["pos"],
                "comp_excess_neg": ps["neg"],
                "neg_components": [int(c) for c in w.loc[w["excess"] < -TOL, CMP].tolist()],
            }
        )
        if m in ("M1", "M6") and am in (OFF, "model_default") and sh == 6.0:
            for _, r in cc.iterrows():
                shore_comp_detail.append(
                    {
                        "m": m,
                        "component_id": int(r[CMP]),
                        "share_pct": float(100.0 * r["share"]) if np.isfinite(r["share"]) else None,
                        "support_pct": float(100.0 * r["support"]) if np.isfinite(r["support"]) else None,
                        "excess_pp": float(100.0 * r["excess"]) if np.isfinite(r["excess"]) else None,
                    }
                )
    df_sh = pd.DataFrame(shore_rows)
    df_sh["q_holm"] = np.nan
    mask_sh = df_sh["align_mode"].isin([OFF, "model_default"])
    df_sh.loc[mask_sh, "q_holm"] = holm(df_sh.loc[mask_sh, "comp_excess_p"].to_numpy())
    out["shoreline_enrichment"] = df_sh.to_dict("records")
    out["shoreline_comp_detail_6px"] = shore_comp_detail

    # Cancellation analysis (snapshot-level & component-level, seed-avg & per-seed)
    cancel_summary = []
    for (m, am), g in s.groupby(["m", "align_mode"]):
        if m in ("M0", "M5"):
            continue
        s0 = g[g["shift_px"] == 0].groupby(SK, as_index=False)[AREAS].mean().set_index(SK)
        s6 = g[g["shift_px"] == 6].groupby(SK, as_index=False)[AREAS].mean().set_index(SK)
        diff = s6 - s0
        tot_g0, tot_g6 = float(s0[G].sum()), float(s6[G].sum())
        tot_n0, tot_n6 = float(s0[N].sum()), float(s6[N].sum())
        dg_tot, dn_tot = tot_g6 - tot_g0, tot_n6 - tot_n0
        mask_pct_snap = 100.0 * (1.0 - dn_tot / dg_tot) if abs(dg_tot) > TOL else float("nan")
        paradox_snaps = diff[(diff[G] > TOL) & (diff[N] < -TOL)]

        # Snapshot-summed masking CI (resampling components with all member snapshots intact)
        comp_sum = diff.groupby(level=CMP)[[G, N]].sum().sort_index()
        sdg_c = comp_sum[G].to_numpy()
        sdn_c = comp_sum[N].to_numpy()
        idx_s = _draws(len(sdg_c))
        b_sdg = sdg_c[idx_s].sum(axis=1)
        b_sdn = sdn_c[idx_s].sum(axis=1)
        valid_sb = np.abs(b_sdg) > TOL
        b_smask = 100.0 * (1.0 - b_sdn[valid_sb] / b_sdg[valid_sb])
        snap_mask_ci_lo, snap_mask_ci_hi = (
            (float(np.quantile(b_smask, 0.025)), float(np.quantile(b_smask, 0.975)))
            if len(b_smask)
            else (float("nan"), float("nan"))
        )

        # Component-level incremental masking + paired bootstrap CI
        c0 = percomp[(percomp["m"] == m) & (percomp["align_mode"] == am) & (percomp["shift_px"] == 0)].set_index(CMP)
        c6 = percomp[(percomp["m"] == m) & (percomp["align_mode"] == am) & (percomp["shift_px"] == 6)].set_index(CMP)
        cdg = (c6[G] - c0[G]).to_numpy()
        cdn = (c6[N] - c0[N]).to_numpy()
        c_gap = cdg - cdn
        c_mask_pct = 100.0 * (1.0 - cdn.mean() / cdg.mean()) if abs(cdg.mean()) > TOL else float("nan")
        idx = _draws(len(cdg))
        boot_dg = cdg[idx].mean(axis=1)
        boot_dn = cdn[idx].mean(axis=1)
        valid_b = np.abs(boot_dg) > TOL
        boot_mask = 100.0 * (1.0 - boot_dn[valid_b] / boot_dg[valid_b])
        mask_ci_lo, mask_ci_hi = (float(np.quantile(boot_mask, 0.025)), float(np.quantile(boot_mask, 0.975))) if len(boot_mask) else (float("nan"), float("nan"))

        # Per-seed counts for M1 No-Warp
        per_seed_info = {}
        if m == "M1" and am == OFF:
            for sd_val in sorted(g["seed"].unique()):
                gs0 = g[(g["seed"] == sd_val) & (g["shift_px"] == 0)].set_index(SK)
                gs6 = g[(g["seed"] == sd_val) & (g["shift_px"] == 6)].set_index(SK)
                d_sd = gs6[AREAS] - gs0[AREAS]
                c_sd = (
                    perseed_comp[(perseed_comp["m"] == m) & (perseed_comp["align_mode"] == am) & (perseed_comp["seed"] == sd_val) & (perseed_comp["shift_px"] == 6)].set_index(CMP)[FP]
                    - perseed_comp[(perseed_comp["m"] == m) & (perseed_comp["align_mode"] == am) & (perseed_comp["seed"] == sd_val) & (perseed_comp["shift_px"] == 0)].set_index(CMP)[FP]
                )
                per_seed_info[int(sd_val)] = {
                    "comp_dPermFP": float(c_sd.mean()),
                    "snap_dPermFP": float(d_sd[FP].sum()),
                    "snap_dGross": float(d_sd[G].sum()),
                    "snap_dNet": float(d_sd[N].sum()),
                    "masked_pct": float(100.0 * (1.0 - d_sd[N].sum() / d_sd[G].sum())) if abs(d_sd[G].sum()) > TOL else float("nan"),
                    "paradox_n": int(((d_sd[G] > TOL) & (d_sd[N] < -TOL)).sum()),
                    "new_fp_60m_px": float(gs6[A].sum()),
                    "new_fp_all_px": float(gs6[U].sum()),
                    "near_share_pct": float(100.0 * gs6[A].sum() / gs6[U].sum()) if gs6[U].sum() > 0 else float("nan"),
                }

        cancel_summary.append(
            {
                "m": m,
                "align_mode": am,
                "snap_g0": tot_g0,
                "snap_g6": tot_g6,
                "snap_n0": tot_n0,
                "snap_n6": tot_n6,
                "snap_g6_over_n6": tot_g6 / tot_n6 if tot_n6 > 0 else float("nan"),
                "snap_dg": dg_tot,
                "snap_dn": dn_tot,
                "snap_masked_pct": mask_pct_snap,
                "snap_masked_ci_lo": snap_mask_ci_lo,
                "snap_masked_ci_hi": snap_mask_ci_hi,
                "comp_masked_pct": c_mask_pct,
                "comp_masked_ci_lo": mask_ci_lo,
                "comp_masked_ci_hi": mask_ci_hi,
                "comp_gap_paired": paired_summary(c_gap),
                "paradox_n": int(len(paradox_snaps)),
                "n_snaps": int(len(diff)),
                "paradox_snapshots": [idx_t[2] for idx_t in paradox_snaps.index.tolist()],
                "perm_fp_up_snaps": int((diff[FP] > TOL).sum()),
                "perm_fp_up_emsrs": int((diff[FP].groupby(level=EVT).sum() > TOL).sum()),
                "per_seed": per_seed_info,
            }
        )
    out["cancellation"] = cancel_summary

    # Alignment diagnostics (M1 Est-Warp, deduplicated across seeds)
    on_d = d[(d["m"] == "M1") & (d["align_mode"] == ON) & (d["seed"] == 42)].copy()
    align_diag = {}
    for sh, g in on_d.groupby("shift_px"):
        w = np.clip((g["align_conf"] - 0.45) / 0.25, 0.0, 1.0)
        app_mag = np.hypot(g["applied_dx"], g["applied_dy"])
        worst = g.loc[g["inc_err_px"].idxmax()]
        align_diag[int(sh)] = {
            "n": int(len(g)),
            "inc_err_median": float(g["inc_err_px"].median()),
            "inc_err_mean": float(g["inc_err_px"].mean()),
            "inc_err_p95": float(g["inc_err_px"].quantile(0.95)),
            "inc_err_max": float(g["inc_err_px"].max()),
            "inc_err_gt1_n": int((g["inc_err_px"] > 1.0).sum()),
            "inc_err_le05_n": int((g["inc_err_px"] <= 0.5).sum()),
            "worst_tile": str(worst[TID]),
            "worst_dir_deg": float(worst["dir_deg"]),
            "applied_mag_median": float(app_mag.median()),
            "applied_mag_max": float(app_mag.max()),
            "full_gate_n": int((w == 1.0).sum()),
            "partial_gate_n": int(((w > 0.0) & (w < 1.0)).sum()),
            "zero_gate_n": int((w == 0.0).sum()),
        }
    out["alignment_diagnostics"] = align_diag

    # M1 conf=1 vs Est-Warp row-level differences
    m1_on = d[(d["m"] == "M1") & (d["align_mode"] == ON)].set_index(["seed", TID, "shift_px", "dir_deg"]).sort_index()
    m1_cf = d[(d["m"] == "M1") & (d["align_mode"] == CF1)].set_index(["seed", TID, "shift_px", "dir_deg"]).sort_index()
    diff_perm = m1_on["perm_fp_px"] != m1_cf["perm_fp_px"]
    diff_6 = diff_perm.xs(6.0, level="shift_px")
    out["conf1_vs_estwarp_diff"] = {
        "total_rows": int(len(diff_perm)),
        "diff_perm_fp_rows": int(diff_perm.sum()),
        "rows_at_6px": int(len(diff_6)),
        "diff_perm_fp_rows_at_6px": int(diff_6.sum()),
    }

    # Per-direction seed-42 M1 No-Warp 6-0 Perm_FP sums
    m1_42 = d[(d["m"] == "M1") & (d["align_mode"] == OFF) & (d["seed"] == 42)]
    b42 = m1_42[m1_42["shift_px"] == 0].set_index(TID)[FP]
    dir_sums = {}
    for deg, g in m1_42[m1_42["shift_px"] == 6].groupby("dir_deg"):
        g_idx = g.set_index(TID)[FP]
        dir_sums[int(deg)] = float((g_idx - b42.reindex(g_idx.index)).sum())
    out["m1_seed42_dir_perm_fp_delta_km2"] = dir_sums

    # Best case study candidates (top canceling snapshots + non-canceling contrast)
    s_m1_off0 = s[(s["m"] == "M1") & (s["align_mode"] == OFF) & (s["shift_px"] == 0)].groupby(SK)[AREAS].mean()
    s_m1_off6 = s[(s["m"] == "M1") & (s["align_mode"] == OFF) & (s["shift_px"] == 6)].groupby(SK)[AREAS].mean()
    s_m1_on6 = s[(s["m"] == "M1") & (s["align_mode"] == ON) & (s["shift_px"] == 6)].groupby(SK)[AREAS].mean()
    case_df = pd.DataFrame(
        {
            "g0": s_m1_off0[G],
            "g6": s_m1_off6[G],
            "gon6": s_m1_on6[G],
            "n0": s_m1_off0[N],
            "n6": s_m1_off6[N],
            "non6": s_m1_on6[N],
            "pfp0": s_m1_off0[FP],
            "pfp6": s_m1_off6[FP],
            "pfpon6": s_m1_on6[FP],
            "fn0": s_m1_off0[FN],
            "fn6": s_m1_off6[FN],
            "dg": s_m1_off6[G] - s_m1_off0[G],
            "dn": s_m1_off6[N] - s_m1_off0[N],
            "dpfp": s_m1_off6[FP] - s_m1_off0[FP],
        }
    ).reset_index()
    out["top_canceling_snapshots"] = (
        case_df[(case_df["dg"] > TOL) & (case_df["dn"] < -TOL)]
        .sort_values("dn")
        .to_dict("records")
    )
    out["top_co_increasing_snapshots"] = (
        case_df[(case_df["dg"] > TOL) & (case_df["dn"] > TOL)]
        .sort_values("dg", ascending=False)
        .head(5)
        .to_dict("records")
    )
    return out


def analyze_sen1(
    csv_path: Path | None = None,
    *,
    expected_n_tiles: int = 90,
    expected_n_valid: int = 88,
) -> dict[str, Any]:
    path = (
        csv_path
        if csv_path is not None
        else (ART_ROOT / "final_test_spatial" / "sen1floods11_total_water_appendix.csv")
    )
    df = pd.read_csv(path)
    expected = {
        (model, seed, shift)
        for model in MODELS
        if not model.startswith("M5_")
        for seed in (42, 1042, 2042)
        for shift in (0.0, 6.0)
    }
    needed = {
        "model",
        "seed",
        "shift_px",
        "n_tiles",
        "n_valid_tiles",
        "n_iou_tiles",
        "TotalWater_IoU",
        "TotalWater_Area_MAE_km2",
    }
    if not needed.issubset(df.columns):
        raise ValueError("Incomplete external appendix or legacy denominator schema")
    keys = set(df[["model", "seed", "shift_px"]].itertuples(index=False, name=None))
    if keys != expected or len(df) != len(expected):
        raise ValueError("Incomplete external appendix or legacy denominator schema")

    # Enforce finite exact integers for denominator columns (reject NaN, inf, bool, fractional)
    for col in ("n_tiles", "n_valid_tiles", "n_iou_tiles"):
        if pd.api.types.is_bool_dtype(df[col]):
            raise ValueError(f"Boolean external denominator in column '{col}'")
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(vals).all() or not np.all(vals == np.floor(vals)):
            raise ValueError(f"Non-integer or non-finite external denominator in column '{col}'")

    nt = pd.to_numeric(df["n_tiles"]).to_numpy(dtype=np.int64)
    nv = pd.to_numeric(df["n_valid_tiles"]).to_numpy(dtype=np.int64)
    ni = pd.to_numeric(df["n_iou_tiles"]).to_numpy(dtype=np.int64)
    if (
        not np.all(nt == expected_n_tiles)
        or not np.all(nv == expected_n_valid)
        or not np.all((nv >= 1) & (nv <= nt))
        or not np.all((ni >= 0) & (ni <= nv))
    ):
        raise ValueError(
            "Inconsistent external scoring denominators "
            f"(expected n_tiles={expected_n_tiles}, n_valid_tiles={expected_n_valid}, "
            "0 <= n_iou_tiles <= n_valid_tiles)"
        )

    for col in ("TotalWater_IoU", "TotalWater_Area_MAE_km2"):
        if pd.api.types.is_bool_dtype(df[col]):
            raise ValueError(f"Boolean external score in column '{col}'")
    iou_vals = pd.to_numeric(df["TotalWater_IoU"], errors="coerce").to_numpy(dtype=float)
    mae_vals = pd.to_numeric(df["TotalWater_Area_MAE_km2"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(mae_vals).all() or np.any(mae_vals < 0.0):
        raise ValueError("Non-finite or negative TotalWater_Area_MAE_km2 for positive valid-tile count")
    if np.any(np.isinf(iou_vals)):
        raise ValueError("Infinite TotalWater_IoU in external appendix")
    iou_finite = np.isfinite(iou_vals)
    if not np.array_equal(iou_finite, ni > 0):
        raise ValueError("Mismatch between finite TotalWater_IoU and positive n_iou_tiles denominator")
    if not np.all((iou_vals[iou_finite] >= 0.0) & (iou_vals[iou_finite] <= 1.0)):
        raise ValueError("TotalWater_IoU outside [0, 1]")
    if not np.all(iou_finite):
        raise ValueError("Missing seed TotalWater_IoU in archived external appendix")
    df = df.copy()
    df["n_tiles"] = nt
    df["n_valid_tiles"] = nv
    df["n_iou_tiles"] = ni
    df["TotalWater_IoU"] = iou_vals
    df["TotalWater_Area_MAE_km2"] = mae_vals
    df["m"] = short_m(df["model"])
    rows = []
    for (m, sh), g in df.groupby(["m", "shift_px"]):
        rows.append(
            {
                "m": m,
                "shift_px": float(sh),
                "n_tiles": int(g["n_tiles"].iloc[0]),
                "n_valid_tiles": int(g["n_valid_tiles"].iloc[0]),
                "n_iou_tiles_mean": float(g["n_iou_tiles"].mean()),
                "n_iou_tiles_min": int(g["n_iou_tiles"].min()),
                "n_iou_tiles_max": int(g["n_iou_tiles"].max()),
                "iou_mean": float(g["TotalWater_IoU"].mean()),
                "iou_sd": float(g["TotalWater_IoU"].std(ddof=1)),
                "mae_mean": float(g["TotalWater_Area_MAE_km2"].mean()),
                "mae_sd": float(g["TotalWater_Area_MAE_km2"].std(ddof=1)),
            }
        )
    deltas = []
    for m, g in df.groupby("m"):
        g0 = g[g["shift_px"] == 0].set_index("seed")
        g6 = g[g["shift_px"] == 6].set_index("seed")
        diou = g6["TotalWater_IoU"] - g0["TotalWater_IoU"]
        dmae = g6["TotalWater_Area_MAE_km2"] - g0["TotalWater_Area_MAE_km2"]
        deltas.append(
            {
                "m": m,
                "dIoU_mean": float(diou.mean()),
                "dIoU_min": float(diou.min()),
                "dIoU_max": float(diou.max()),
                "dMAE_mean": float(dmae.mean()),
                "dMAE_min": float(dmae.min()),
                "dMAE_max": float(dmae.max()),
            }
        )
    return {"summary": rows, "deltas_6vs0": deltas}


def analyze_manifest_and_params() -> dict[str, Any]:
    mpath = ROOT / "configs" / "clean_manifest.json"
    raw_bytes = mpath.read_bytes()
    man = json.loads(raw_bytes.decode("utf-8"))
    roles = {}
    for split, recs in man["full_benchmark"].items():
        df = pd.DataFrame(recs)
        roles[split] = {
            "components": int(df[CMP].nunique()),
            "emsrs": int(df[EVT].nunique()),
            "snapshots": int(df[SID].nunique()),
            "tiles": int(df[TID].nunique()),
        }
    # Check 2026 training tile date
    train_df = pd.DataFrame(man["full_benchmark"]["train"])
    train_2026 = [
        (r["tile_key"], r["s1_post_dates"])
        for _, r in train_df.iterrows()
        if any(str(x).startswith("2026") for x in r["s1_post_dates"])
    ]
    # Exact trainable parameter counts (from seed-42 checkpoints when present, else direct instantiation)
    params = {}
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    from run_colab_account1_benchmark import build_model  # noqa: E402

    for m in MODELS:
        ckpt_p = CKPT_DIR / f"{m}_seed42.pt"
        if ckpt_p.exists():
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            sd = ckpt["state_dict"]
            n_params = sum(
                int(v.numel())
                for k, v in sd.items()
                if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))
            )
            base_ch = int(ckpt.get("base_ch", 32))
        else:
            model = build_model(m, base_ch=32)
            n_params = sum(int(p.numel()) for p in model.parameters())
            base_ch = 32
        params[m.split("_")[0]] = {"model": m, "params": n_params, "base_ch": base_ch}
    return {
        "sha256_file": hashlib.sha256(raw_bytes).hexdigest(),
        "sha256_lf": hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest(),
        "sha256_locked": (ROOT / "configs" / "clean_manifest.sha256").read_text(encoding="utf-8").strip().split()[0],
        "roles": roles,
        "train_2026_tiles": train_2026,
        "model_params": params,
    }


def df_to_md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [header, sep]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("NaN" if not np.isfinite(v) else format(float(v), floatfmt))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_markdown(res: dict[str, Any]) -> str:
    sp = res["spatial"]
    tp = res["temporal_2026"]
    sen = res["sen1floods11"]
    mf = res["manifest"]
    lines = ["# Clean v2 Final Statistical Verification Summary", ""]
    lines.append("## 1. Reconciliation & Audit Invariants")
    for name, blk in [("Spatial (20 comp)", sp), ("Temporal 2026 (4 comp)", tp)]:
        lines.append(f"### {name}")
        lines.append(f"- Checks: `{json.dumps(blk['checks'])}`")
        lines.append(f"- Footprint: `{json.dumps(blk['footprint'])}`")
        ad = blk["alignment_diagnostics"]
        lines.append(f"- Alignment 6px: `{json.dumps(ad.get(6, ad.get('6')))}`")
        lines.append(f"- Alignment 0px: `{json.dumps(ad.get(0, ad.get('0')))}`")
        lines.append(f"- conf=1 vs Est-Warp row diffs: `{json.dumps(blk['conf1_vs_estwarp_diff'])}`")
        lines.append("")

    lines.append("## 2. Spatial M1 Component Means & Snapshot Sums (3-seed mean)")
    cm = pd.DataFrame(sp["component_means"])
    cm_m1 = cm[cm["m"] == "M1"]
    lines.append(df_to_md(cm_m1[["align_mode", "shift_px", FP, G, N, PI, IO, PB, BF]], ".4f"))
    lines.append("")
    ss = pd.DataFrame(sp["snapshot_sums"])
    ss_m1 = ss[ss["m"] == "M1"]
    lines.append(df_to_md(ss_m1[["align_mode", "shift_px", FP, BG, FN, G, N, SB]], ".4f"))
    lines.append("")

    lines.append("## 3. Key Paired Contrasts (Spatial, 20 components, 50,000 bootstrap draws)")
    mc = pd.DataFrame(sp["m1_contrasts"])
    sel = mc[
        ((mc["family"] == "m1_shift") & (mc["contrast"] == "M1_force_align_off_6vs0"))
        | ((mc["family"] == "m1_mode_sh6") & (mc["contrast"].isin([f"{ON}_minus_{OFF}", f"{CF1}_minus_{ON}", f"{INV}_minus_{OFF}"])))
        | ((mc["family"] == "m1_mode_sh0") & (mc["contrast"] == f"{ON}_minus_{OFF}"))
    ]
    lines.append(df_to_md(sel[["contrast", "metric", "mean", "ci_lo", "ci_hi", "pos", "neg", "p", "q_holm"]], ".5f"))
    lines.append("")

    lines.append("## 4. Spatial Shoreline Distance Bands (M1) & All-Model Enrichment")
    lines.append(df_to_md(pd.DataFrame(sp["shoreline_bands_m1"]), ".2f"))
    lines.append("")
    sh = pd.DataFrame(sp["shoreline_enrichment"])
    sh6 = sh[sh["shift_px"] == 6.0]
    lines.append(df_to_md(sh6[["m", "align_mode", "pooled_share_pct", "pooled_support_pct", "enrichment_ratio", "comp_excess_mean_pp", "comp_excess_ci_lo_pp", "comp_excess_ci_hi_pp", "comp_excess_pos", "q_holm", "neg_components"]], ".4f"))
    lines.append("")

    lines.append("## 5. Spatial 7-Model Comparison (Component Means, 0 vs 6 px)")
    cm_nat = cm[cm["align_mode"].isin([OFF, "model_default"]) & cm["shift_px"].isin([0.0, 6.0])]
    lines.append(df_to_md(cm_nat[["m", "shift_px", FP, PB, IO, BF, G, N]], ".4f"))
    lines.append("")
    ms = pd.DataFrame(sp["model_shift_effects"])
    ms6 = ms[(ms["shift_px"] == 6.0) & (ms["metric"].isin([FP, PB, IO, G, N]))]
    lines.append(df_to_md(ms6[["m", "metric", "mean", "ci_lo", "ci_hi", "pos", "neg", "p", "q_holm"]], ".5f"))
    lines.append("")

    lines.append("## 6. Spatial Cancellation & Top Cases")
    cn = pd.DataFrame(sp["cancellation"])
    lines.append(df_to_md(cn[["m", "align_mode", "snap_g0", "snap_g6", "snap_n0", "snap_n6", "snap_g6_over_n6", "snap_masked_pct", "comp_masked_pct", "comp_masked_ci_lo", "comp_masked_ci_hi", "paradox_n", "perm_fp_up_snaps", "perm_fp_up_emsrs"]], ".3f"))
    lines.append("")
    lines.append("M1 No-Warp per-seed:")
    m1_cn = [r for r in sp["cancellation"] if r["m"] == "M1" and r["align_mode"] == OFF][0]
    lines.append(f"`{json.dumps(m1_cn['per_seed'], indent=2)}`")
    lines.append("")
    lines.append("Top canceling snapshots (M1 No-Warp 6-0):")
    lines.append(df_to_md(pd.DataFrame(sp["top_canceling_snapshots"]), ".4f"))
    lines.append("")

    lines.append("## 7. Pure-2026 Temporal Holdout (4 components, 4 EMSRs, 7 snapshots, 16 tiles)")
    tcm = pd.DataFrame(tp["component_means"])
    lines.append(df_to_md(tcm[tcm["shift_px"].isin([0.0, 6.0])][["m", "align_mode", "shift_px", FP, PB, IO, BF, G, N]], ".4f"))
    lines.append("")
    tss = pd.DataFrame(tp["snapshot_sums"])
    lines.append(df_to_md(tss[(tss["m"] == "M1") & (tss["shift_px"].isin([0.0, 6.0]))][["align_mode", "shift_px", FP, BG, FN, G, N, SB]], ".4f"))
    lines.append("")
    tsh = pd.DataFrame(tp["shoreline_enrichment"])
    lines.append(df_to_md(tsh[(tsh["shift_px"] == 6.0) & (tsh["align_mode"].isin([OFF, "model_default"]))][["m", "pooled_share_pct", "pooled_support_pct", "enrichment_ratio", "comp_excess_mean_pp", "comp_excess_pos"]], ".3f"))
    lines.append("")

    lines.append("## 8. External Sen1Floods11 Total-Water Appendix (88 valid tiles, WGS84)")
    lines.append(df_to_md(pd.DataFrame(sen["summary"]), ".4f"))
    lines.append("")
    lines.append(df_to_md(pd.DataFrame(sen["deltas_6vs0"]), ".4f"))
    lines.append("")

    lines.append("## 9. Manifest & Parameters")
    lines.append(f"`{json.dumps(mf, indent=2)}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    res = {
        "spatial": analyze_split("final_test_spatial"),
        "temporal_2026": analyze_split("final_test_temporal_2026"),
        "sen1floods11": analyze_sen1(),
        "manifest": analyze_manifest_and_params(),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = write_markdown(res)
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} B)")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size:,} B)")
    print("\n=== RECONCILIATION CHECKS ===")
    print("Spatial:", res["spatial"]["checks"])
    print("Temporal 2026:", res["temporal_2026"]["checks"])


if __name__ == "__main__":
    main()
