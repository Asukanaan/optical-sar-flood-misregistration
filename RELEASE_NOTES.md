# Evaluation Release Notes

All statistical tests, paired contrasts, Tables 1–2, Supplemental Tables S2–S3, and the quantitative summaries in Figs. 2–4 and Supplemental Fig. S1 reported in the accompanying manuscript are computed from the archived evaluation CSV tables under `results/full_benchmark/paper_artifacts/` (`final_test_spatial/` and `final_test_temporal_2026/`). Supplemental Table S1 pool counts are derived from `configs/clean_manifest.json`, Fig. 1 is a conceptual schematic drawn from code, and reproducing the case-study map (Fig. 5) uses the openly available `EMSR479-2-124` GeoTIFF tile from `GEOID-Flood` v1.1 on Hugging Face together with the seed-42 `M1` checkpoint and normalisation parameters.

## Protocol Summary Reflected in the Archived Release

1. **8-Connected Interior Boundary F1 (`src/mst_flood/metrics.py`)**: Extracts binary contours using 8-connected (`3 x 3`) interior erosion on class masks and the valid interior (`valid_inner`), preventing orthogonal or diagonal missing-data edges from entering 30 m Boundary F1.
2. **Sub-Millimetre Distance Tolerance (`DISTANCE_TOL_M = 1e-4 m`)**: Guards the 60 m missing-data exclusion, 60 m shoreline mask, seven interior distance bands, and 30 m Boundary F1 against floating-point roundoff on nominal 10 m UTM grids.
3. **Optical Resampling and Alignment Support (`src/mst_flood/shift_sim.py`, `src/mst_flood/alignment.py`)**: Uses zero-padded bilinear interpolation requiring every contributing source pixel to lie inside the tile and be optically valid (`mask > 0.5`), enforces 5 x 5 valid optical support for Sobel gradients in `PhaseCorrAlign`, and returns an explicit zero shift with zero confidence for flat or all-cloud inputs.
4. **Common Valid Support and Caching (`src/mst_flood/data.py`)**: Enforces joint pre-event and post-event dual-polarization SAR validity (`require_common_pre=True`) across all `GEOID-Flood` models and guards cached feature tensors against `float16` overflow or underflow.
5. **February-April 2026 Temporal Holdout (`scripts/evaluate_benchmark.py`)**: Restricts `final_test_temporal_2026` to the designated `geoid-flood-heldout` partition with 2026 post-event SAR and delineation dates (`EMSR866`, `EMSR868`, `EMSR870`, `EMSR871`; 16 tiles, 7 acquisition groups).
6. **External `Sen1Floods11` Evaluation (`src/mst_flood/sen1.py`)**: Computes exact row-integrated WGS84 ellipsoidal pixel areas, enforces joint label + finite VV + finite VH support (88 valid chips; 85-86 nonempty-union IoU chips per seed), and records `n_tiles`, `n_valid_tiles`, and `n_iou_tiles`.
7. **Same-Mode Baseline for Newly Induced Commission**: Evaluates newly induced permanent-water false positives (`new_perm_fp_px`) relative to each alignment mode's own `0 px` baseline.

## Manifest Schema Notes

To preserve exact SHA-256 compatibility with the frozen split manifest (`configs/clean_manifest.json`), internal JSON keys (`retrospective_pilot`, `gateway`, `historically_exposed_emsrs`, `role_summary`) and archived CSV filenames (`sen1floods11_total_water_appendix.csv`) are retained unchanged. In `configs/clean_manifest.json`, `role_summary.n_emsr_events` counts unique `EMSR` activations across all component members prior to eligibility filtering, whereas Supplemental Table S1 in the manuscript reports unique `EMSR` activations represented by the eligible tiles in each pool.
